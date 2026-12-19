"""Offline unit tests for local-llm-bench."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import bench  # noqa: E402
import stats  # noqa: E402
import suite  # noqa: E402
import tasks as bt  # noqa: E402
import unsloth_client as uc  # noqa: E402
from reference_solutions import REFS  # noqa: E402


def S(task, passed, total, **kw):
    return {"task": task, "passed": passed, "total": total, **kw}


class TestGraders(unittest.TestCase):
    def test_reference_solutions_pass_every_code_task(self):
        for name, src in REFS.items():
            t = suite.TASK_BY_NAME[name]
            with self.subTest(task=name), tempfile.TemporaryDirectory() as td:
                p, tot, errs = bt.run_unittest_code(src, t.tests, Path(td), t.total)
                self.assertEqual((p, tot), (t.total, t.total), errs)

    def test_buggy_limiter_fails_many_tests(self):
        t = suite.TASK_BY_NAME["limiter_bugfix"]
        with tempfile.TemporaryDirectory() as td:
            p, tot, _ = bt.run_unittest_code(suite.RL_BUGGY, t.tests, Path(td), t.total)
        self.assertLessEqual(p, tot - 4)

    def test_garbage_scores_zero(self):
        for t in suite.TASKS:
            if t.kind != "code":
                continue
            with self.subTest(task=t.name), tempfile.TemporaryDirectory() as td:
                p, tot, _ = bt.run_unittest_code("def broken(:\n", t.tests, Path(td), t.total)
                self.assertEqual((p, tot), (0, t.total))

    def test_subtest_failures_never_produce_negative_passed(self):
        tests = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_many(self):\n"
            "        for i in range(5):\n"
            "            with self.subTest(i=i):\n"
            "                self.fail('boom')\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p, tot, errs = bt.run_unittest_code("pass\n", tests, Path(td), 1)
        self.assertGreaterEqual(p, 0)
        self.assertEqual(tot, 1)
        self.assertTrue(errs)

    def test_registry_names_unique_and_total_matches(self):
        names = [t.name for t in suite.TASKS]
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(names), 8)
        for t in suite.TASKS:
            if t.kind == "code" and t.name in REFS:
                self.assertEqual(t.tests.count("    def test_"), t.total, t.name)

    def test_setup_task3_workspace_and_safe_copytree(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            dst = Path(td) / "ws_grade"
            plan = bt.setup_task3_workspace(ws)
            self.assertTrue(plan.exists())
            bt.safe_copytree(ws, dst)
            for name in ("ledger.py", "report.py", "cli.py", "LOCAL_PLAN.md"):
                self.assertTrue((dst / name).exists())


class TestStats(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertAlmostEqual(stats.pass_at_k(10, 0, 1), 0.0)
        self.assertAlmostEqual(stats.pass_at_k(10, 10, 1), 1.0)
        self.assertAlmostEqual(stats.pass_at_k(10, 5, 1), 0.5)
        self.assertAlmostEqual(stats.pass_at_k(4, 1, 2), 0.5)
        self.assertEqual(stats.pass_at_k(5, 4, 3), 1.0)

    def test_bootstrap_deterministic_and_bounds(self):
        v = [0.0, 0.5, 1.0, 1.0, 0.25]
        a, b = stats.bootstrap_ci(v, B=500), stats.bootstrap_ci(v, B=500)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], sum(v) / len(v))
        self.assertGreaterEqual(a[1], sum(v) / len(v))
        self.assertEqual(stats.bootstrap_ci([0.7]), (0.7, 0.7))

    def test_wilson(self):
        lo, hi = stats.wilson_ci(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(stats.wilson_ci(0, 0), (0.0, 0.0))
        self.assertLessEqual(stats.wilson_ci(10, 10)[1], 1.0)

    def test_summarize_task_weighting_and_speed(self):
        samples = [
            S("a", 1, 1, decode_tps=50.0, wall_s=1, truncated=False),
            S("a", 1, 1, decode_tps=70.0, wall_s=1, truncated=True),
            S("b", 0, 2, decode_tps=60.0, wall_s=1),
        ]
        s = stats.summarize(samples)
        self.assertAlmostEqual(s["score"], 0.5)  # (1.0 + 0.0) / 2, each task weighs equally
        self.assertAlmostEqual(s["solved"], 0.5)  # macro: (1.0 + 0.0) / 2
        self.assertAlmostEqual(s["trunc"], 0.25)  # macro: (0.5 + 0.0) / 2
        self.assertAlmostEqual(s["pass@1"], 0.5)
        self.assertEqual(s["decode_tps"], 60.0)
        self.assertLessEqual(s["ci_lo"], s["score"])
        self.assertGreaterEqual(s["ci_hi"], s["score"])

    def test_hierarchical_bootstrap_ci_nonzero_with_one_sample_per_task(self):
        samples = [S(f"t{i}", i, 10) for i in range(10)]
        s = stats.summarize(samples)
        self.assertGreater(s["ci_hi"] - s["ci_lo"], 0.0)
        self.assertAlmostEqual(s["score"], sum(i / 10 for i in range(10)) / 10)
        self.assertAlmostEqual(s["pass@1"], s["solved"])
        self.assertLessEqual(s["ci_lo"], s["score"])
        self.assertGreaterEqual(s["ci_hi"], s["score"])

    def test_paired_compare_hierarchical_with_repeats(self):
        tasks = [f"t{i}" for i in range(8)]
        a = [S(t, 10, 10) for t in tasks] + [S(t, 10, 10) for t in tasks]
        b = [S(t, 5, 10) for t in tasks] + [S(t, 5, 10) for t in tasks]
        res = stats.paired_compare(a, b)
        self.assertEqual(res["tasks"], 8)
        self.assertAlmostEqual(res["delta"], 0.5)
        self.assertEqual(res["verdict"], "A > B")

    def test_paired_compare_verdicts(self):
        tasks = [f"t{i}" for i in range(8)]
        a = [S(t, 10, 10) for t in tasks]
        b = [S(t, 5, 10) for t in tasks]
        self.assertEqual(stats.paired_compare(a, b)["verdict"], "A > B")
        self.assertEqual(stats.paired_compare(b, a)["verdict"], "B > A")
        noisy_a = [S(t, p, 10) for t, p in zip(tasks, (10, 4, 9, 3, 10, 5, 8, 6))]
        noisy_b = [S(t, p, 10) for t, p in zip(tasks, (9, 5, 10, 2, 9, 6, 9, 5))]
        self.assertEqual(stats.paired_compare(noisy_a, noisy_b)["verdict"], "no significant difference")
        self.assertEqual(stats.paired_compare(a, [S("zzz", 1, 1)])["tasks"], 0)


class TestClientSeed(unittest.TestCase):
    def test_seed_and_timings_passthrough(self):
        captured = {}
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"think"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{"content":"```python\\nx=1\\n```"},"finish_reason":"length"}]}\n',
            (
                b'data: {"choices":[],"usage":{"completion_tokens":10,"prompt_tokens":5},'
                b'"timings":{"predicted_per_second":42.0,"prompt_per_second":300.0}}\n'
            ),
            b"data: [DONE]\n",
        ]

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return iter(sse_lines)

        def fake_urlopen(req, timeout=30):
            captured.update(json.loads(req.data.decode("utf-8")))
            return FakeResp()

        with mock.patch.object(uc.urllib.request, "urlopen", fake_urlopen):
            r = uc.chat_complete("http://x/v1", "k", "m", "hi", seed=7)
        self.assertEqual(captured["seed"], 7)
        self.assertTrue(captured["stream"])
        self.assertEqual(captured["stream_options"], {"include_usage": True})
        self.assertEqual(r["tps"], 42.0)
        self.assertEqual(r["prompt_tps"], 300.0)
        self.assertTrue(r["truncated"])
        self.assertEqual(r["code"], "x=1")
        self.assertEqual(r["reasoning_chars"], 5)


class TestRunAndLeaderboard(unittest.TestCase):
    def _fake_chat(self, calls):
        def fake(base_url, api_key, model_id, prompt, **kw):
            calls.append(kw.get("seed"))
            return {
                "content": "```python\ndef broken(:\n```", "code": "def broken(:", "tokens": 5,
                "prompt_tokens": 1, "wall_s": 0.01, "tps": 50.0, "prompt_tps": 200.0,
                "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
            }
        return fake

    def _run(self, argv, td, calls):
        args = bench.build_parser().parse_args(argv + ["--results-dir", td])
        with mock.patch.object(bench.uc, "get_status", return_value={"model_identifier": "m"}), \
             mock.patch.object(bench.uc, "chat_complete", self._fake_chat(calls)), \
             mock.patch.object(bench, "ROOT_DIR", Path(td)):
            return bench.cmd_run(args, {"base_url": "http://x/v1", "api_key": "k"})

    def test_run_repeats_seeds_and_jsonl_and_leaderboard(self):
        calls: list = []
        with tempfile.TemporaryDirectory() as td:
            rc = self._run(["run", "--tag", "unit", "--repeats", "2", "--tasks", "ttl_cache,semver",
                            "--seed", "100"], td, calls)
            self.assertEqual(rc, 0)
            meta, samples = bench.load_result(Path(td) / "unit.jsonl")
            self.assertEqual(meta["suite_version"], suite.SUITE_VERSION)
            self.assertEqual(len(samples), 4)
            self.assertEqual(sorted(calls), [100, 100, 101, 101])
            md = bench.format_leaderboard(Path(td))
            self.assertIn("| unit |", md)
            self.assertIn("| 4 |", md)

    def test_budget_mode_runs_each_task_once_then_stops(self):
        calls: list = []
        with tempfile.TemporaryDirectory() as td:
            self._run(["run", "--tag", "b", "--budget-min", "0", "--tasks", "ttl_cache,semver"], td, calls)
            _, samples = bench.load_result(Path(td) / "b.jsonl")
            self.assertEqual(sorted(s["task"] for s in samples), ["semver", "ttl_cache"])

    def test_leaderboard_skips_other_suite_versions_and_handles_empty(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIn("No benchmark results", bench.format_leaderboard(Path(td)))
            (Path(td) / "old.jsonl").write_text(
                json.dumps({"type": "meta", "suite_version": 1}) + "\n"
                + json.dumps({"type": "sample", **S("a", 1, 1)}) + "\n",
                encoding="utf-8",
            )
            self.assertIn("No benchmark results", bench.format_leaderboard(Path(td)))

    def test_filter_samples(self):
        s = [S("a", 1, 1, truncated=True), S("a", 1, 1, outcome="infra_timeout"), S("a", 1, 1)]
        self.assertEqual(len(bench.filter_samples(s, exclude_truncated=True)), 2)
        self.assertEqual(len(bench.filter_samples(s, exclude_infra=True)), 2)
        self.assertEqual(len(bench.filter_samples(s, True, True)), 1)
        s2 = s + [S("a", 1, 1, outcome="infra_error")]
        self.assertEqual(len(bench.filter_samples(s2, exclude_infra=True)), 2)

    def test_run_logs_infra_error_and_continues(self):
        def flaky(base_url, api_key, model_id, prompt, **kw):
            if "TTLCache" in prompt:
                raise RuntimeError("HTTP 503: server overloaded")
            return {
                "content": "```python\ndef broken(:\n```", "code": "def broken(:", "tokens": 5,
                "prompt_tokens": 1, "wall_s": 0.01, "tps": 50.0, "prompt_tps": 200.0,
                "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
            }

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "run", "--tag", "infra", "--repeats", "1",
                "--tasks", "ttl_cache,semver", "--results-dir", td,
            ])
            with mock.patch.object(bench.uc, "get_status", return_value={"model_identifier": "m"}), \
                 mock.patch.object(bench.uc, "chat_complete", flaky), \
                 mock.patch.object(bench, "ROOT_DIR", Path(td)):
                rc = bench.cmd_run(args, {"base_url": "http://x/v1", "api_key": "k"})
            self.assertEqual(rc, 0)
            _, samples = bench.load_result(Path(td) / "infra.jsonl")
            self.assertEqual(len(samples), 2)
            by_task = {s["task"]: s for s in samples}
            self.assertEqual(by_task["ttl_cache"]["outcome"], "infra_error")
            self.assertIn("503", by_task["ttl_cache"]["error"])
            self.assertEqual(by_task["semver"]["outcome"], "tests_failed")


class TestTuneAndTuneFile(unittest.TestCase):
    def test_tune_staged_search_kv_spec_draft_and_vram_cap(self):
        loaded_payloads: list[dict] = []
        current_state: dict = {}

        def fake_load(base_url, api_key, payload, timeout=180):
            loaded_payloads.append(payload)
            moe = payload.get("n_cpu_moe", 0)
            kv = payload.get("cache_type_kv", "q4_0")
            spec = payload.get("speculative_type", "none")
            dn = payload.get("spec_draft_n_max")
            if spec == "mtp":
                raise RuntimeError("HTTP 500: mtp alone unsupported")
            # Over-VRAM below moe=4; MTP adds a real head (200 MiB) so draft_n is swept.
            res_mib = 13000 if (moe < 4 or (kv == "f16" and moe <= 4)) else 11800 - moe * 100
            if "mtp" in spec:
                res_mib += 200
            current_state.clear()
            current_state.update({
                "model_identifier": payload["model_path"],
                "gguf_variant": payload["gguf_variant"],
                "resident_mib": res_mib,
                "cache_type_kv": kv,
                "speculative_type": spec,
                "n_cpu_moe": moe,
                "gpu_layers": payload.get("gpu_layers", 99),
            })
            return dict(current_state)

        def fake_chat(base_url, api_key, model_id, prompt, **kw):
            moe = current_state["n_cpu_moe"]
            kv = current_state["cache_type_kv"]
            spec = current_state["speculative_type"]
            last_pl = loaded_payloads[-1]
            dn = last_pl.get("spec_draft_n_max")
            # Peak at moe=4; q8_0 beats q4_0; mtp+ngram with draft_n=4 wins
            base = {2: 40.0, 4: 55.0, 6: 50.0, 8: 45.0}.get(moe, 30.0)
            kv_bonus = {"q4_0": 0.0, "q8_0": 5.0, "f16": -2.0}.get(kv, 0.0)
            spec_bonus = {"none": -5.0, "ngram": 0.0, "mtp+ngram": 12.0}.get(spec, 0.0)
            dn_bonus = {2: -2.0, 3: 0.0, 4: 4.0}.get(dn, 0.0) if spec == "mtp+ngram" else 0.0
            tps = base + kv_bonus + spec_bonus + dn_bonus
            return {
                "content": "```python\npass\n```", "code": "pass", "tokens": 100,
                "prompt_tokens": 20, "wall_s": 2.0, "tps": tps, "prompt_tps": 300.0,
                "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
            }

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "IQ3_XXS", "--tag", "t1",
                "--offload-axis", "moe", "--offload-grid", "0,2,4,6,8",
                "--kv-levels", "q4_0,q8_0,f16", "--spec-modes", "none,ngram,mtp,mtp+ngram",
                "--draft-n", "2,3,4", "--load-modes", "mmap,auto", "--threads", "12",
                "--vram-cap-mib", "12250", "--probes", "2", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: dict(current_state)), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "t1.json").read_text(encoding="utf-8"))
            self.assertEqual(data["best"]["n_cpu_moe"], 4)
            self.assertEqual(data["best"]["kv"], "q8_0")
            self.assertEqual(data["best"]["spec"], "mtp+ngram")
            self.assertEqual(data["best"]["draft_n"], 4)
            self.assertIsNone(data.get("quality_risk"))
            self.assertEqual(data["best_payload"]["cache_type_kv"], "q8_0")
            self.assertEqual(data["best_payload"]["speculative_type"], "mtp+ngram")
            self.assertEqual(data["best_payload"]["spec_draft_n_max"], 4)
            self.assertEqual(data["best_payload"]["n_cpu_moe"], 4)
            statuses = {r["status"] for r in data["rows"]}
            self.assertIn("over_vram", statuses)
            self.assertIn("load_error", statuses)
            self.assertIn("ok", statuses)

    def test_tune_dense_layers_axis(self):
        seen_payloads: list[dict] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            seen_payloads.append(payload)
            gl = payload["gpu_layers"]
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": 13000 if gl > 25 else 10000,
                "gpu_layers": gl,
                "n_cpu_moe": 0,
            }

        def fake_chat(*a, **kw):
            gl = seen_payloads[-1]["gpu_layers"]
            return {
                "content": "```python\npass\n```", "code": "pass", "tokens": 50,
                "prompt_tokens": 10, "wall_s": 1.0, "tps": 60.0 if gl == 25 else 45.0,
                "prompt_tps": 250.0, "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
            }

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/dense", "--quant", "IQ3_S", "--tag", "dense1",
                "--offload-axis", "layers", "--offload-grid", "99,25,20",
                "--kv-levels", "q4_0", "--spec-modes", "none", "--load-modes", "mmap",
                "--threads", "12", "--probes", "1", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {"model_identifier": "org/dense", "resident_mib": 10000}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "dense1.json").read_text(encoding="utf-8"))
            self.assertEqual(data["best"]["gpu_layers"], 25)
            self.assertEqual(data["best"]["n_cpu_moe"], 0)
            self.assertNotIn("spec_draft_n_max", data["best_payload"])

    def test_run_with_tune_file_loads_best_payload(self):
        loaded: list[dict] = []
        with tempfile.TemporaryDirectory() as td:
            tune_path = Path(td) / "demo_tune.json"
            best_payload = {"model_path": "org/m", "gguf_variant": "IQ3_XXS", "cache_type_kv": "q8_0", "n_cpu_moe": 10}
            tune_path.write_text(json.dumps({"best": {"n_cpu_moe": 10, "kv": "q8_0"}, "best_payload": best_payload}), encoding="utf-8")

            def fake_load(base_url, api_key, payload, timeout=180):
                loaded.append(payload)
                return {"model_identifier": "org/m"}

            def fake_chat(*a, **kw):
                return {
                    "content": "```python\ndef broken(:\n```", "code": "def broken(:", "tokens": 5,
                    "prompt_tokens": 1, "wall_s": 0.01, "tps": 50.0, "prompt_tps": 200.0,
                    "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
                }

            args = bench.build_parser().parse_args([
                "run", "--tag", "demo", "--tune-file", str(tune_path),
                "--repeats", "1", "--tasks", "ttl_cache", "--results-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", return_value={"model_identifier": "org/m"}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat), \
                 mock.patch.object(bench, "ROOT_DIR", Path(td)):
                rc = bench.cmd_run(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            self.assertEqual(loaded, [best_payload])
            meta, _ = bench.load_result(Path(td) / "demo.jsonl")
            self.assertEqual(meta["tune_config"], {"n_cpu_moe": 10, "kv": "q8_0"})


class TestLoadPayload(unittest.TestCase):
    def test_yarn_only_injected_when_explicit_and_ctx_exceeds_orig(self):
        p = bench.build_load_payload("org/m", "Q", ctx=32768)
        self.assertNotIn("--rope-scaling", p.get("llama_extra_args", []))

        p = bench.build_load_payload("org/m", "Q", ctx=32768, yarn_orig_ctx=32768)
        self.assertNotIn("--rope-scaling", p.get("llama_extra_args", []))

        p = bench.build_load_payload("org/m", "Q", ctx=65536, yarn_orig_ctx=32768)
        extra = p["llama_extra_args"]
        self.assertIn("--rope-scaling", extra)
        self.assertIn("yarn", extra)
        self.assertEqual(extra[extra.index("--yarn-orig-ctx") + 1], "32768")

    def test_threads_and_threads_batch_flags(self):
        p = bench.build_load_payload("org/m", "Q", threads=8, threads_batch=12)
        extra = p["llama_extra_args"]
        self.assertEqual(extra[extra.index("-t") + 1], "8")
        self.assertEqual(extra[extra.index("-tb") + 1], "12")


class TestTuneGranular(unittest.TestCase):
    @staticmethod
    def _response(decode=50.0, prompt=300.0):
        return {
            "content": "```python\npass\n```", "code": "pass", "tokens": 100,
            "prompt_tokens": 20, "wall_s": 1.0, "tps": decode, "prompt_tps": prompt,
            "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
        }

    def test_find_min_fitting_offload_full_gpu_short_circuit(self):
        calls: list[int] = []

        def ev(v):
            calls.append(v)
            return {"status": "ok"}

        self.assertEqual(bench.find_min_fitting_offload(ev, 1, 40, "moe"), 0)
        self.assertEqual(bench.find_min_fitting_offload(ev, 1, 99, "layers"), 99)
        self.assertEqual(calls, [0, 99])

    def test_find_min_fitting_offload_binary_search_moe_and_layers(self):
        moe_calls: list[int] = []

        def moe_ev(v):
            moe_calls.append(v)
            if v == 0:
                return {"status": "over_vram"}
            return {"status": "ok" if v >= 13 else "over_vram"}

        self.assertEqual(bench.find_min_fitting_offload(moe_ev, 1, 40, "moe"), 13)
        self.assertLessEqual(len(moe_calls), 10)

        layer_calls: list[int] = []

        def layer_ev(v):
            layer_calls.append(v)
            if v == 99:
                return {"status": "over_vram"}
            return {"status": "ok" if v <= 25 else "over_vram"}

        self.assertEqual(bench.find_min_fitting_offload(layer_ev, 1, 99, "layers"), 25)
        self.assertLessEqual(len(layer_calls), 12)

    def test_eval_with_backoff_moe_and_layers(self):
        def moe_eval(stage, cfg):
            return {"status": "ok" if cfg["offload"] >= 5 else "over_vram"}

        cfg = {"offload": 2, "n_cpu_moe": 2, "gpu_layers": 99, "kv": "q8_0", "spec": "none", "draft_n": None, "load_mode": "mmap", "threads": 6}
        row = bench.eval_with_backoff(moe_eval, "kv", cfg, "moe", max_steps=4)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(cfg["offload"], 2)  # input config not mutated

        def layer_eval(stage, cfg):
            return {"status": "ok" if cfg["gpu_layers"] <= 7 else "over_vram"}

        cfg2 = {"offload": 10, "n_cpu_moe": 0, "gpu_layers": 10, "kv": "q8_0", "spec": "none", "draft_n": None, "load_mode": "mmap", "threads": 6}
        row2 = bench.eval_with_backoff(layer_eval, "kv", cfg2, "layers", max_steps=4)
        self.assertEqual(row2["status"], "ok")
        self.assertEqual(cfg2["gpu_layers"], 10)

    def test_binary_search_exact_offload_and_no_probe_on_over_vram(self):
        loaded: list[dict] = []
        chat_moes: list[int] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            loaded.append(payload)
            moe = payload.get("n_cpu_moe", 0)
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": 13000 if moe < 7 else 9000 - (moe - 7) * 50,
                "n_cpu_moe": moe,
            }

        def fake_chat(*a, **kw):
            chat_moes.append(loaded[-1].get("n_cpu_moe", 0))
            return self._response()

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "bs",
                "--offload-axis", "moe", "--kv-levels", "q8_0", "--spec-modes", "none",
                "--load-modes", "mmap", "--threads", "6", "--probes", "2", "--tune-dir", td,
                "--max-refine-passes", "0", "--showdown-probes", "2",
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "bs.json").read_text(encoding="utf-8"))
            self.assertEqual(data["best"]["n_cpu_moe"], 7)
            self.assertTrue(all(m >= 7 for m in chat_moes), chat_moes)
            # 3 fitting probe candidates * (warmup + 2 standard + 1 mid-context)
            self.assertEqual(len(chat_moes), 12)
            self.assertLessEqual(len(loaded), 12)  # logarithmic, not a 1..40 linear scan
            self.assertIn("over_vram", {r["status"] for r in data["rows"]})

    def test_mtp_noop_0mib_skips_draft_sweep(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": 10000,
                "n_cpu_moe": payload.get("n_cpu_moe", 0),
            }

        chat_specs: list[str] = []

        def fake_chat(base_url, api_key, model_id, prompt, **kw):
            chat_specs.append(str(loaded_spec[-1]))
            tps = 60.0 if "mtp" in str(loaded_spec[-1]) else 40.0
            return self._response(decode=tps)

        loaded_spec: list[str] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            loaded_spec.append(payload.get("speculative_type"))
            return fake_load(base_url, api_key, payload, timeout)

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "noop",
                "--offload-axis", "moe", "--offload-grid", "0",
                "--kv-levels", "q8_0", "--spec-modes", "none,mtp+ngram",
                "--load-modes", "mmap", "--threads", "6", "--probes", "1", "--tune-dir", td,
                "--max-refine-passes", "0", "--showdown-probes", "1",
            ])
            with mock.patch.object(bench.uc, "load_model", recording_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "noop.json").read_text(encoding="utf-8"))
            warnings = [r for r in data["rows"] if r.get("warning") == "mtp_no_head_detected"]
            self.assertTrue(warnings)
            self.assertEqual(warnings[0]["mtp_resident_delta_mib"], 0)
            self.assertFalse([r for r in data["rows"] if r["stage"] == "draft_n"])
            self.assertEqual(data["best"]["spec"], "none")
            # Load-only MTP precheck skips the timed probe: only the none candidate runs chat
            # (warmup + 1 probe + mid-context)
            self.assertEqual(len(chat_specs), 3)

    def test_spec_baseline_uses_load_only_when_offload_backed_off(self):
        loaded: list[tuple[int, str]] = []
        chat_calls: list[tuple[int, str]] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            spec = payload.get("speculative_type", "none")
            loaded.append((moe, spec))
            if moe < 4 or ("mtp" in spec and moe < 8):
                res = 13000
            else:
                res = 11000
            return {"model_identifier": payload["model_path"], "resident_mib": res, "n_cpu_moe": moe}

        def fake_chat(base_url, api_key, model_id, prompt, **kw):
            chat_calls.append(loaded[-1])
            return self._response(decode=65.0 if "mtp" in loaded[-1][1] else 50.0)

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "spec_load_only",
                "--offload-axis", "moe", "--offload-grid", "4",
                "--kv-levels", "q8_0", "--spec-modes", "none,mtp+ngram",
                "--load-modes", "mmap", "--threads", "6", "--probes", "1", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "spec_load_only.json").read_text(encoding="utf-8"))
            base_rows = [r for r in data["rows"] if r["stage"] == "spec_baseline"]
            self.assertEqual(len(base_rows), 1)
            self.assertIsNone(base_rows[0]["decode_tps"])
            self.assertNotIn((8, "none"), chat_calls)
            warnings = [r for r in data["rows"] if r.get("warning") == "mtp_no_head_detected"]
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]["mtp_resident_delta_mib"], 0)

    def test_measure_probe_excludes_mid_context_from_decode_tps(self):
        calls: list[tuple[int, str]] = []

        def fake_run_probe(cfg, model_id, max_tokens, temp, reasoning_effort, seed=None, prompt=bench.PROBE_PROMPT, **kw):
            calls.append((max_tokens, prompt))
            if max_tokens == 32:
                return {"tps": 10.0, "prompt_tps": 100.0, "wall_s": 0.5, "tokens": 32}, {"resident_mib": 8000}
            if prompt == bench.MID_CONTEXT_PROMPT:
                return {"tps": 5.0, "prompt_tps": 400.0, "wall_s": 25.0, "tokens": 128}, {"resident_mib": 8100}
            return {"tps": 80.0, "prompt_tps": 200.0, "wall_s": 4.8, "tokens": 384}, {"resident_mib": 8000}

        with mock.patch.object(bench, "_run_probe", side_effect=fake_run_probe):
            res = bench._measure_probe(
                {"base_url": "http://x/v1", "api_key": "k"}, "m",
                probes=2, max_tokens=384, temp=0.2, reasoning_effort=None, seed=1000,
            )
        self.assertEqual(res["decode_tps"], 80.0)
        self.assertEqual(res["wall_s"], 4.8)
        self.assertEqual(res["mid_prompt_tps"], 400.0)
        self.assertEqual(res["short_prompt_tps"], 200.0)
        # turn_s uses the mid-context rate; short-prompt probes no longer dilute it.
        self.assertEqual(res["prompt_tps"], 400.0)
        self.assertEqual(res["tokens"], 384)

    def test_max_offload_allows_large_moe_binary_search(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": 13000 if moe < 52 else 11500,
                "n_cpu_moe": moe,
            }

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "moe52",
                "--vram-cap-mib", "12250",
                "--offload-axis", "moe", "--max-offload", "64",
                "--kv-levels", "q8_0", "--spec-modes", "none",
                "--load-modes", "mmap", "--threads", "6", "--probes", "1", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", fake_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: self._response()):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "moe52.json").read_text(encoding="utf-8"))
            self.assertEqual(data["best"]["n_cpu_moe"], 52)

    def test_eval_with_backoff_steps_mtp_offload_until_fit(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            spec = payload.get("speculative_type", "none")
            if moe < 4:
                res = 13000
            else:
                res = 11800 - moe * 100 + (1200 if "mtp" in spec else 0)
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": res,
                "n_cpu_moe": moe,
                "speculative_type": spec,
            }

        def fake_chat(base_url, api_key, model_id, prompt, **kw):
            spec = last_payload[-1].get("speculative_type", "none")
            return self._response(decode=70.0 if "mtp" in spec else 50.0)

        last_payload: list[dict] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            last_payload.append(payload)
            return fake_load(base_url, api_key, payload, timeout)

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "mtpbo",
                "--vram-cap-mib", "12250",
                "--offload-axis", "moe", "--kv-levels", "q8_0",
                "--spec-modes", "none,mtp+ngram", "--load-modes", "mmap",
                "--threads", "6", "--probes", "1", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", recording_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "mtpbo.json").read_text(encoding="utf-8"))
            spec_rows = [r for r in data["rows"] if r["stage"] == "spec" and r["status"] == "ok"]
            self.assertTrue(any(r["offload"] == 8 for r in spec_rows), spec_rows)
            active = [r for r in spec_rows if r.get("mtp_resident_delta_mib") == 1200]
            self.assertTrue(active, spec_rows)
            self.assertFalse(any(r.get("warning") for r in active))

    def test_thread_decoupling_sweeps_and_uses_tb12(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            return {
                "model_identifier": payload["model_path"],
                "resident_mib": 13000 if moe < 2 else 11000,
                "n_cpu_moe": moe,
            }

        def fake_chat(base_url, api_key, model_id, prompt, **kw):
            extra = last_payload[-1].get("llama_extra_args") or []
            threads = 6
            if "-t" in extra:
                threads = int(extra[extra.index("-t") + 1])
            return self._response(decode={6: 40.0, 7: 50.0, 10: 45.0, 14: 42.0}[threads])

        last_payload: list[dict] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            last_payload.append(payload)
            return fake_load(base_url, api_key, payload, timeout)

        with tempfile.TemporaryDirectory() as td:
            args = bench.build_parser().parse_args([
                "tune", "--model", "org/m", "--quant", "Q", "--tag", "threads",
                "--offload-axis", "moe", "--kv-levels", "q8_0", "--spec-modes", "none",
                "--load-modes", "mmap", "--probes", "1", "--tune-dir", td,
            ])
            with mock.patch.object(bench.uc, "load_model", recording_load), \
                 mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
                 mock.patch.object(bench.uc, "chat_complete", fake_chat), \
                 mock.patch.object(bench.os, "cpu_count", return_value=16):
                rc = bench.cmd_tune(args, {"base_url": "http://x/v1", "api_key": "k"})

            self.assertEqual(rc, 0)
            data = json.loads((Path(td) / "threads.json").read_text(encoding="utf-8"))
            self.assertEqual(data["best"]["threads"], 7)
            self.assertEqual(data["best"]["threads_batch"], 14)
            extra = data["best_payload"]["llama_extra_args"]
            self.assertEqual(extra[extra.index("-t") + 1], "7")
            self.assertEqual(extra[extra.index("-tb") + 1], "14")
            self.assertTrue([r for r in data["rows"] if r["stage"] == "threads"])


class TestEvalTask3(unittest.TestCase):
    def test_parses_metrics_and_handles_grading_timeout(self):
        class FakeProc:
            returncode = 0
            stdout = (
                "Summary: status=completed | 1.0s | 1 turns | prompt=100 tok, comp=50 tok "
                "(50.0 tok/s) | prompt_tps=123.4 | finish_reason=length | truncated=True | edited=none\n"
                "[turn 1] done(status='completed') [completed]\n"
            )
            stderr = ""

        calls: list[list[str]] = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if len(calls) == 1:
                return FakeProc()
            raise subprocess.TimeoutExpired(cmd, 30)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(bt.subprocess, "run", side_effect=fake_run):
                res = bt.eval_task3(
                    "org/m", Path(td) / "ws", Path("run_local.py"),
                    seed=42, top_p=0.9,
                )

        self.assertEqual(res["passed"], 0)
        self.assertEqual(res["total"], bt.TASK3_TOTAL)
        self.assertIn("Grading timed out after 30s", res["errors"])
        self.assertEqual(res["prompt_tps"], 123.4)
        self.assertEqual(res["tokens"], 50)
        self.assertEqual(res["finish_reason"], "length")
        self.assertTrue(res["truncated"])
        self.assertIn("--seed", calls[0])
        self.assertEqual(calls[0][calls[0].index("--seed") + 1], "42")


class TestGraderLoopholes(unittest.TestCase):
    def test_expr_forbidden_ast_import_fails_test_00(self):
        t = suite.TASK_BY_NAME["expr_eval"]
        bad = REFS["expr_eval"] + "\nimport ast\n"
        with tempfile.TemporaryDirectory() as td:
            p, tot, errs = bt.run_unittest_code(bad, t.tests, Path(td), t.total)
        self.assertEqual((p, tot), (t.total - 1, t.total))
        self.assertTrue(any("test_00" in e for e in errs), errs)

    def test_intervalmap_linear_get_fails_scaling_bound(self):
        t = suite.TASK_BY_NAME["intervalmap"]
        naive = (
            "class IntervalMap:\n"
            "    def __init__(self):\n"
            "        self._x = []\n"
            "    def set(self, start, end, value):\n"
            "        if start < end:\n"
            "            self._x.append((start, end, value))\n"
            "    def delete(self, start, end):\n"
            "        self._x = [i for i in self._x if i[1] <= start or i[0] >= end]\n"
            "    def get(self, point, default=None):\n"
            "        found = default\n"
            "        for s, e, v in self._x:\n"
            "            if s <= point < e:\n"
            "                found = v\n"
            "        return found\n"
            "    def items(self):\n"
            "        return sorted(self._x)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p, tot, errs = bt.run_unittest_code(naive, t.tests, Path(td), t.total)
        self.assertLess(p, tot)
        self.assertTrue(any("test_13" in e for e in errs), errs)

    def test_toposort_long_chain_levels_check(self):
        t = suite.TASK_BY_NAME["toposort"]
        with tempfile.TemporaryDirectory() as td:
            p, tot, errs = bt.run_unittest_code(REFS["toposort"], t.tests, Path(td), t.total)
        self.assertEqual((p, tot), (t.total, t.total), errs)

    def test_ledger_test_10_runs_model_tests_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "hidden_grade.py").write_text(bt.TASK3_HIDDEN_TESTS, encoding="utf-8")
            (ws / "ledger.py").write_text("class Ledger:\n    pass\n", encoding="utf-8")
            (ws / "report.py").write_text(
                "def category_expenses(entries):\n    return {}\n\n"
                "def top_expense_categories(entries, limit=3):\n    return []\n",
                encoding="utf-8",
            )
            (ws / "cli.py").write_text(
                "def run_cli(tx_file, fmt='text'):\n    return ''\n", encoding="utf-8"
            )
            (ws / "test_model.py").write_text(
                "import unittest\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            runner = (
                "import sys, unittest\n"
                "sys.path.insert(0, '.')\n"
                "from hidden_grade import HiddenGradingTests as H\n"
                "r = unittest.TestResult()\n"
                "unittest.TestSuite([H('test_10_model_created_own_passing_tests')]).run(r)\n"
                "sys.exit(0 if not (r.failures or r.errors) else 1)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", runner], cwd=ws, capture_output=True, text=True, timeout=60
            )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
