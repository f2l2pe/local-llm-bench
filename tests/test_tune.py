"""Focused unit tests for the Phase 1 tuner improvements."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402
import pipeline  # noqa: E402
from llm_bench import config as cfg_mod  # noqa: E402

CFG = {"base_url": "http://x/v1", "api_key": "k", "backend": "unsloth"}


def _response(decode: float = 50.0, prompt: float | None = 300.0) -> dict:
    return {
        "content": "```python\npass\n```", "code": "pass", "tokens": 100,
        "prompt_tokens": 20, "wall_s": 1.0, "tps": decode, "prompt_tps": prompt,
        "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
    }


def _args(*extra: str) -> tuple[object, str]:
    td = tempfile.mkdtemp()
    argv = [
        "tune", "--model", "org/m", "--quant", "Q", "--tag", "t",
        "--offload-axis", "moe", "--kv-levels", "q8_0", "--spec-modes", "none",
        "--load-modes", "mmap", "--threads", "6", "--probes", "1",
        "--max-refine-passes", "0", "--showdown-probes", "1", "--tune-dir", td,
        *extra,
    ]
    return bench.build_parser().parse_args(argv), td


def _read(td: str, tag: str = "t") -> dict:
    return json.loads((Path(td) / f"{tag}.json").read_text(encoding="utf-8"))


def _run_tune(args, load, chat=None, *, status=None, cpu_count=None):
    def recording_load(base_url, api_key, payload, timeout=180):
        return load(base_url, api_key, payload, timeout)

    patches = [
        mock.patch.object(bench.uc, "load_model", recording_load),
        mock.patch.object(bench.uc, "get_status", status or (lambda *a, **k: {})),
        mock.patch.object(bench.uc, "chat_complete", chat or (lambda *a, **k: _response())),
    ]
    if cpu_count is not None:
        patches.append(mock.patch.object(bench.os, "cpu_count", return_value=cpu_count))
    with patches[0], patches[1], patches[2]:
        if cpu_count is None:
            return bench.cmd_tune(args, CFG)
        with patches[3]:
            return bench.cmd_tune(args, CFG)


class TestOffloadGrid(unittest.TestCase):
    def test_explicit_offload_grid_skips_binary_search(self):
        loads: list[int] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            loads.append(moe)
            return {"model_identifier": "org/m", "resident_mib": 10000, "n_cpu_moe": moe}

        args, td = _args("--offload-grid", "12,8,10")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 0)
        data = _read(td)
        grid_rows = [r for r in data["rows"] if r["stage"] == "offload"]
        self.assertEqual([r["n_cpu_moe"] for r in grid_rows], [8, 10, 12])
        self.assertFalse([r for r in data["rows"] if r["stage"] == "offload_bs"])
        # No offload value outside the provided grid was ever loaded.
        self.assertEqual(sorted(set(loads)), [8, 10, 12])


class TestFullGpuProbeFallback(unittest.TestCase):
    def test_full_gpu_load_ok_but_probe_ooms_falls_back(self):
        state = {"moe": 0}

        def fake_load(base_url, api_key, payload, timeout=180):
            state["moe"] = payload.get("n_cpu_moe", 0)
            return {
                "model_identifier": "org/m",
                "resident_mib": 11000,  # load always fits
                "n_cpu_moe": state["moe"],
            }

        def fake_status(*a, **k):
            # generation on full GPU spikes past the cap
            memo = 13000 if state["moe"] == 0 else 9000
            return {"model_identifier": "org/m", "resident_mib": memo}

        calls: list[dict] = []
        real = bench.find_min_fitting_offload

        def spy(*a, **kw):
            calls.append(dict(kw))
            return real(*a, **kw)

        # No grid: exercise the binary-search path.
        args, td = _args()
        with mock.patch.object(bench, "find_min_fitting_offload", side_effect=spy), \
             mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", fake_status), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 0)
        data = _read(td)
        self.assertEqual(data["best"]["n_cpu_moe"], 1)
        self.assertTrue(any(c.get("check_full") is False for c in calls), calls)


class TestLoadErrorHandling(unittest.TestCase):
    def test_persistent_non_vram_load_error_retries_once_then_raises(self):
        calls: list[tuple[int, bool]] = []

        def ev(val, bypass_cache=False):
            calls.append((val, bypass_cache))
            return {"status": "load_error", "error": "connection reset by peer"}

        with self.assertRaises(RuntimeError):
            bench.find_min_fitting_offload(ev, 1, 64, "moe")
        self.assertEqual(calls, [(0, False), (0, True)])

    def test_transient_error_recovers_on_retry(self):
        calls: list[tuple[int, bool]] = []

        def ev(val, bypass_cache=False):
            calls.append((val, bypass_cache))
            if bypass_cache:
                return {"status": "ok"}
            return {"status": "load_error", "error": "temporary hiccup"}

        self.assertEqual(bench.find_min_fitting_offload(ev, 1, 64, "moe"), 0)
        self.assertEqual(calls, [(0, False), (0, True)])


class TestGenerationPeakVram(unittest.TestCase):
    def test_post_probe_peak_over_cap_marks_over_vram(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            return {"model_identifier": "org/m", "resident_mib": 10000, "n_cpu_moe": 4}

        args, td = _args("--offload-grid", "4", "--vram-cap-mib", "12250")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status",
                               lambda *a, **k: {"model_identifier": "org/m", "resident_mib": 13000}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 1)  # no config survived the cap
        data = _read(td)
        row = [r for r in data["rows"] if r["stage"] == "offload"][-1]
        self.assertEqual(row["status"], "over_vram")
        self.assertIsNone(row["turn_s"])
        self.assertEqual(row["load_resident_mib"], 10000)
        self.assertEqual(row["post_probe_resident_mib"], 13000)
        self.assertEqual(row["resident_mib"], 13000)


class TestDenseThreadSweep(unittest.TestCase):
    def test_dense_layers_partial_offload_runs_thread_sweep(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            return {
                "model_identifier": "org/m",
                "resident_mib": 10000,
                "gpu_layers": payload.get("gpu_layers", 99),
            }

        def fake_chat(*a, **k):
            extra = last_payload[-1].get("llama_extra_args") or []
            th = int(extra[extra.index("-t") + 1]) if "-t" in extra else 6
            return _response(decode=40.0 + th)

        last_payload: list[dict] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            last_payload.append(payload)
            return fake_load(base_url, api_key, payload, timeout)

        td = tempfile.mkdtemp()
        args = bench.build_parser().parse_args([
            "tune", "--model", "org/dense", "--quant", "Q", "--tag", "d",
            "--offload-axis", "layers", "--offload-grid", "30",
            "--kv-levels", "q8_0", "--spec-modes", "none", "--load-modes", "mmap",
            "--probes", "1", "--max-refine-passes", "0", "--showdown-probes", "1",
            "--tune-dir", td,
        ])
        with mock.patch.object(bench.uc, "load_model", recording_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat), \
             mock.patch.object(bench.os, "cpu_count", return_value=16):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 0)
        data = _read(td, "d")
        self.assertTrue([r for r in data["rows"] if r["stage"] == "threads"])
        self.assertLess(data["best"]["gpu_layers"], 99)


class TestMeasureProbeObjective(unittest.TestCase):
    def test_turn_s_uses_mid_context_rate_without_short_dilution(self):
        calls: list[tuple[int, str]] = []

        def fake_run_probe(cfg, model_id, max_tokens, temp, reasoning_effort,
                           seed=None, prompt=bench.PROBE_PROMPT, **kw):
            calls.append((max_tokens, prompt))
            if prompt == bench.MID_CONTEXT_PROMPT:
                return {"tps": 5.0, "prompt_tps": 400.0, "wall_s": 25.0, "tokens": 128}, {}
            if max_tokens <= 96:  # warmup
                return {"tps": 10.0, "prompt_tps": 100.0, "wall_s": 0.5, "tokens": 32}, {}
            return {"tps": 80.0, "prompt_tps": 200.0, "wall_s": 4.8, "tokens": 384}, {}

        with mock.patch.object(bench, "_run_probe", side_effect=fake_run_probe):
            res = bench._measure_probe(
                CFG, "m", probes=2, max_tokens=384, temp=0.2,
                reasoning_effort=None, seed=1000,
            )

        self.assertEqual(res["decode_tps"], 80.0)
        self.assertEqual(res["short_prompt_tps"], 200.0)
        self.assertEqual(res["mid_prompt_tps"], 400.0)
        self.assertEqual(res["prompt_tps"], 400.0)
        expected = round(2048 / 400.0 + 768 / 80.0, 3)
        self.assertEqual(res["turn_s"], expected)
        # Warmup now asks for up to 96 tokens rather than 32.
        self.assertEqual(calls[0][0], 96)


class TestRefinement(unittest.TestCase):
    def test_refinement_reclaims_offload_after_kv_change_and_stops(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            kv = payload.get("cache_type_kv", "q4_0")
            limit = 4 if kv == "q8_0" else 2
            return {
                "model_identifier": "org/m",
                "resident_mib": 10000 if moe >= limit else 13000,
                "n_cpu_moe": moe,
            }

        def fake_chat(*a, **k):
            pl = last_payload[-1]
            moe = pl.get("n_cpu_moe", 0)
            kv = pl.get("cache_type_kv", "q4_0")
            table = {
                (4, "q8_0"): 50.0, (4, "q4_0"): 60.0,
                (3, "q4_0"): 65.0, (2, "q4_0"): 70.0,
            }
            return _response(decode=table.get((moe, kv), 40.0))

        last_payload: list[dict] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            last_payload.append(payload)
            return fake_load(base_url, api_key, payload, timeout)

        td = tempfile.mkdtemp()
        args = bench.build_parser().parse_args([
            "tune", "--model", "org/m", "--quant", "Q", "--tag", "r",
            "--offload-axis", "moe", "--kv-levels", "q8_0,q4_0", "--allow-q4-kv",
            "--spec-modes", "none", "--load-modes", "mmap", "--threads", "6",
            "--probes", "1", "--vram-cap-mib", "12250",
            "--max-refine-passes", "2", "--showdown-probes", "1", "--tune-dir", td,
        ])
        with mock.patch.object(bench.uc, "load_model", recording_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 0)
        data = _read(td, "r")
        self.assertEqual(data["best"]["n_cpu_moe"], 2)
        self.assertEqual(data["best"]["kv"], "q4_0")
        refine = [r for r in data["rows"] if r["stage"] == "refine_offload"]
        self.assertTrue(refine)
        # Refinement halts after a stable pass instead of re-evaluating forever.
        self.assertLessEqual(len(refine), 20)


class TestShowdown(unittest.TestCase):
    def test_showdown_remeasures_top_k_and_picks_lowest_turn(self):
        counts: dict[int, int] = {}

        def fake_load(base_url, api_key, payload, timeout=180):
            return {
                "model_identifier": "org/m",
                "resident_mib": 10000,
                "n_cpu_moe": payload.get("n_cpu_moe", 0),
            }

        def fake_chat(*a, **k):
            moe = loaded[-1]
            counts[moe] = counts.get(moe, 0) + 1
            initial = counts[moe] <= 3  # warmup + 1 probe + mid, then showdown
            if moe == 2:
                return _response(decode=60.0 if initial else 40.0)
            return _response(decode=50.0 if initial else 55.0)

        loaded: list[int] = []

        def recording_load(base_url, api_key, payload, timeout=180):
            loaded.append(payload.get("n_cpu_moe", 0))
            return fake_load(base_url, api_key, payload, timeout)

        args, td = _args("--offload-grid", "2,4", "--showdown-top-k", "2",
                         "--showdown-probes", "3")
        with mock.patch.object(bench.uc, "load_model", recording_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat):
            rc = bench.cmd_tune(args, CFG)

        self.assertEqual(rc, 0)
        data = _read(td)
        showdown = [r for r in data["rows"] if r["stage"] == "showdown"]
        self.assertEqual(len(showdown), 2)
        self.assertEqual(data["best"]["n_cpu_moe"], 4)  # 55 tok/s beats 40 after re-measure
        self.assertEqual(data["best"]["decode_tps"], 55.0)


class TestResume(unittest.TestCase):
    def _make_loads(self):
        loads: list[int] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            loads.append(payload.get("n_cpu_moe", 0))
            return {"model_identifier": "org/m", "resident_mib": 10000,
                    "n_cpu_moe": payload.get("n_cpu_moe", 0)}

        return loads, fake_load

    def test_resume_restores_matching_rows_and_skips_work(self):
        loads, fake_load = self._make_loads()
        args, td = _args("--offload-grid", "8,10")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        self.assertTrue(loads)
        # Seed the resumable checkpoint from the completed tune file.
        out = Path(td) / "t.json"
        (Path(td) / "t.partial.json").write_text(out.read_text(encoding="utf-8"), encoding="utf-8")

        loads.clear()
        args2, _ = _args("--offload-grid", "8,10", "--resume")
        args2.tune_dir = td
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args2, CFG), 0)
        self.assertEqual(loads, [], "resumed rows should not be re-evaluated")

    def test_resume_ignores_rows_when_probe_sig_differs(self):
        loads, fake_load = self._make_loads()
        args, td = _args("--offload-grid", "8")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        out = Path(td) / "t.json"
        data = json.loads(out.read_text(encoding="utf-8"))
        data["probe_sig"]["seed"] = 9999  # incompatible run
        (Path(td) / "t.partial.json").write_text(json.dumps(data), encoding="utf-8")

        loads.clear()
        args2, _ = _args("--offload-grid", "8", "--resume")
        args2.tune_dir = td
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args2, CFG), 0)
        self.assertTrue(loads, "a mismatched checkpoint must not suppress evaluation")


class TestTunerImprovements(unittest.TestCase):
    def test_refine_offload_does_not_skip_intermediate_values(self):
        def load(_u, _k, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            kv = payload.get("cache_type_kv", "q8_0")
            if kv == "q8_0" and moe < 4:
                resident = 13000
            else:
                resident = 10000
            return {"model_identifier": "org/m", "resident_mib": resident, "n_cpu_moe": moe}

        last = {}
        def chat(*_a, **_kw):
            moe = last.get("n_cpu_moe", 0)
            kv = last.get("cache_type_kv", "q8_0")
            rates = {(4, "q8_0"): 50, (4, "q4_0"): 60,
                     (3, "q4_0"): 65, (2, "q4_0"): 80, (1, "q4_0"): 75}
            return _response(rates.get((moe, kv), 40))
        def rec_load(u, k, payload, timeout=180):
            last.update(payload)
            return load(u, k, payload, timeout)
        args, td = _args("--offload-grid", "4", "--kv-levels", "q8_0,q4_0",
                         "--allow-q4-kv", "--max-refine-passes", "1")
        with mock.patch.object(bench.uc, "load_model", rec_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        data = _read(td)
        rows = [r for r in data["rows"] if r["stage"] == "refine_offload"]
        self.assertIn(2, [r["n_cpu_moe"] for r in rows])
        self.assertEqual(data["best"]["n_cpu_moe"], 2)

    def test_layers_full_gpu_skips_98_97_and_no_duplicate_showdown(self):
        args, td = _args("--offload-axis", "layers", "--offload-grid", "99",
                         "--max-refine-passes", "1", "--showdown-top-k", "3",
                         "--showdown-probes", "2", "--probes", "1")
        with mock.patch.object(bench.uc, "load_model", lambda *a, **k: {
                "model_identifier": "org/m", "resident_mib": 10000}), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        rows = _read(td)["rows"]
        self.assertFalse([r for r in rows if r.get("gpu_layers") in (97, 98)])
        showdown = [r for r in rows if r["stage"] == "showdown"]
        self.assertEqual(len({r["gpu_layers"] for r in showdown}), len(showdown))

    def test_refine_spec_skips_dead_mtp_and_showdown_excludes_it(self):
        args, td = _args("--offload-grid", "4", "--spec-modes", "none,mtp",
                         "--max-refine-passes", "1", "--showdown-top-k", "3",
                         "--showdown-probes", "2")
        last = {}
        def load(_u, _k, payload, timeout=180):
            last.update(payload)
            moe = payload.get("n_cpu_moe", 0)
            spec = payload.get("speculative_type", "none")
            return {"model_identifier": "org/m", "resident_mib": 10000,
                    "n_cpu_moe": moe}
        def chat(*_a, **_kw):
            spec = last.get("speculative_type", "none")
            return _response(90 if "mtp" in spec else 50)
        with mock.patch.object(bench.uc, "load_model", load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        data = _read(td)
        self.assertFalse([r for r in data["rows"] if r["stage"] == "refine_spec" and "mtp" in r["spec"]])
        self.assertEqual(data["best"]["spec"], "none")

    def test_refine_spec_runs_draft_n_when_mtp_wins(self):
        args, td = _args("--offload-grid", "4", "--spec-modes", "none,mtp",
                         "--draft-n", "2,3,4", "--max-refine-passes", "1")
        last = {}
        def load(_u, _k, payload, timeout=180):
            last.update(payload)
            moe = payload.get("n_cpu_moe", 0)
            spec = payload.get("speculative_type", "none")
            resident = 10500 + (500 if "mtp" in spec else 0)
            return {"model_identifier": "org/m", "resident_mib": resident, "n_cpu_moe": moe}
        def chat(*_a, **_kw):
            moe = last.get("n_cpu_moe", 0)
            spec = last.get("speculative_type", "none")
            dn = last.get("spec_draft_n_max") or 0
            rate = 55 if moe == 4 else 65
            if "mtp" in spec:
                rate = 45 if moe == 4 else {2: 75, 3: 85, 4: 110}.get(dn, 85)
            return _response(rate)
        with mock.patch.object(bench.uc, "load_model", load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        data = _read(td)
        self.assertTrue([r for r in data["rows"] if r["stage"] == "refine_draft_n"])
        self.assertEqual(data["best"]["spec"], "mtp")
        self.assertEqual(data["best"]["draft_n"], 4)

    def test_refine_threads_sets_threads_batch_when_stage4_skipped(self):
        args, td = _args("--offload-grid", "0", "--max-refine-passes", "1", "--threads", "")
        last = {}
        def load(_u, _k, payload, timeout=180):
            last.update(payload)
            moe = payload.get("n_cpu_moe", 0)
            return {"model_identifier": "org/m", "resident_mib": 10000, "n_cpu_moe": moe}
        def chat(*_a, **_kw):
            moe = last.get("n_cpu_moe", 0)
            return _response(40 if moe == 0 else 50)
        with mock.patch.object(bench.uc, "load_model", load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat), \
             mock.patch.object(bench.os, "cpu_count", return_value=16):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        rows = [r for r in _read(td)["rows"] if r["stage"] == "refine_threads"]
        self.assertTrue([r for r in rows if r.get("threads_batch") == 14])
        self.assertTrue(all(r["threads_batch"] == 14 for r in rows))

    def test_probe_around_extends_on_prefill_cliff(self):
        args, td = _args("--max-offload", "16")
        last = {}
        def load(_u, _k, payload, timeout=180):
            last.update(payload)
            moe = payload.get("n_cpu_moe", 0)
            resident = 13000 if moe < 8 else 10000 - moe * 10
            return {"model_identifier": "org/m", "resident_mib": resident, "n_cpu_moe": moe}
        def chat(*_a, **_kw):
            moe = last.get("n_cpu_moe", 0)
            prompt = {8: 200, 9: 200, 10: 600, 11: 700}.get(moe, 500)
            return _response(50, prompt)
        with mock.patch.object(bench.uc, "load_model", load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        data = _read(td)
        rows = [r for r in data["rows"] if r["stage"] == "offload"]
        self.assertIn(11, [r["n_cpu_moe"] for r in rows])
        self.assertEqual(data["best"]["n_cpu_moe"], 10)

    def test_showdown_prefers_f16_within_1pct(self):
        args, td = _args("--offload-grid", "4", "--kv-levels", "q8_0,f16",
                         "--showdown-top-k", "2", "--showdown-probes", "2")
        last = {}
        counts = {"q8_0": 0, "f16": 0}
        def load(_u, _k, payload, timeout=180):
            last.update(payload)
            return {"model_identifier": "org/m", "resident_mib": 10000,
                    "n_cpu_moe": payload.get("n_cpu_moe", 0)}
        def chat(*_a, **_kw):
            kv = last.get("cache_type_k", last.get("cache_type_kv", "q8_0"))
            counts[kv] = counts.get(kv, 0) + 1
            rate = 50.5 if kv == "q8_0" else 50.0
            return _response(rate)
        with mock.patch.object(bench.uc, "load_model", load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", chat):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        self.assertEqual(_read(td)["best"]["kv"], "f16")

    def test_pipeline_forwards_resume_and_tune_flags(self):
        args = Namespace(
            backend="unsloth", ctx=8192, temp=0.2, seed=1000,
            reasoning_effort=None, offload_grid=None, max_offload=None,
            allow_q4_kv=False, kv_levels=None, spec_modes=None, draft_n=None,
            load_modes=None, threads=None, threads_batch=None, vram_cap_mib=None,
            probes=None, top_p=None, top_k=None, min_p=None, presence_penalty=None,
            resume=True, max_refine_passes=1, showdown_top_k=2, showdown_probes=3,
            long_prefill_probe=True, quality_gate=True,
        )
        captured = {}
        with mock.patch.object(pipeline, "_run", side_effect=lambda cmd, _what: captured.setdefault("cmd", cmd) or 0):
            pipeline.phase1("t", "org/m", "Q", "moe", args)
        cmd = captured["cmd"]
        for flag in ("--resume", "--max-refine-passes", "--showdown-top-k",
                     "--showdown-probes", "--long-prefill-probe", "--quality-gate"):
            self.assertIn(flag, cmd)

    def test_moe_cache_payload_emission_and_omission(self):
        p_on = bench.build_load_payload(
            "org/m", "Q", moe_cache_mib="2048", moe_cache_cpu_share=0.25,
        )
        self.assertIn("--moe-cache-mib", p_on["llama_extra_args"])
        self.assertIn("2048", p_on["llama_extra_args"])
        self.assertIn("--moe-cache-cpu-share", p_on["llama_extra_args"])
        self.assertIn("0.25", p_on["llama_extra_args"])

        for disabled in (None, "off", "0", 0):
            p_off = bench.build_load_payload(
                "org/m", "Q", moe_cache_mib=disabled, moe_cache_cpu_share=0.25,
            )
            extra = p_off.get("llama_extra_args") or []
            self.assertNotIn("--moe-cache-mib", extra)
            self.assertNotIn("--moe-cache-cpu-share", extra)

    def test_tune_stage_4b_moe_cache_backoff_and_selection(self):
        def fake_load(_u, _k, payload, timeout=180):
            moe = payload.get("n_cpu_moe", 0)
            extra = payload.get("llama_extra_args") or []
            has_cache = "--moe-cache-mib" in extra
            # With moe_cache=2048, moe=6 is 11500 (>11450, over_vram), while moe=7 is 11400 (fits).
            res = 10100 + (2000 if has_cache else 0) - (moe * 100)
            return {
                "model_identifier": "org/m",
                "resident_mib": res,
                "n_cpu_moe": moe,
            }

        def fake_chat(*_a, **kw):
            # Cannot easily read payload from chat_complete, so track via closure below.
            return _response(50.0)

        last_payload: dict = {}
        def load_and_record(u, k, payload, timeout=180):
            last_payload.clear()
            last_payload.update(payload)
            return fake_load(u, k, payload, timeout)

        def chat_by_cache(*_a, **_kw):
            extra = last_payload.get("llama_extra_args") or []
            rate = 120.0 if "--moe-cache-mib" in extra else 50.0
            return _response(rate)

        args, td = _args(
            "--offload-grid", "6",
            "--vram-cap-mib", "11450",
            "--moe-cache-mib", "off,2048",
            "--moe-cache-cpu-share", "0.2",
        )
        rc = _run_tune(args, load_and_record, chat_by_cache)
        self.assertEqual(rc, 0)
        data = _read(td)
        mc_rows = [r for r in data["rows"] if r["stage"] == "moe_cache"]
        self.assertTrue(any(r["status"] == "over_vram" and r["n_cpu_moe"] == 6 for r in mc_rows))
        self.assertEqual(data["best"]["moe_cache_mib"], "2048")
        self.assertEqual(data["best"]["n_cpu_moe"], 7)
        self.assertIn("--moe-cache-mib", data["best_payload"]["llama_extra_args"])
        self.assertIn("2048", data["best_payload"]["llama_extra_args"])
        self.assertIn("--moe-cache-cpu-share", data["best_payload"]["llama_extra_args"])

    def test_pipeline_forwards_moe_cache_flags(self):
        args = Namespace(
            backend="unsloth", ctx=8192, temp=0.2, seed=1000,
            reasoning_effort=None, offload_grid=None, max_offload=None,
            allow_q4_kv=False, kv_levels=None, spec_modes=None, draft_n=None,
            load_modes=None, threads=None, threads_batch=None,
            moe_cache_mib="off,auto,2048", moe_cache_cpu_share=0.25,
            vram_cap_mib=None, probes=None, top_p=None, top_k=None, min_p=None,
            presence_penalty=None, resume=False, max_refine_passes=None,
            showdown_top_k=None, showdown_probes=None,
            long_prefill_probe=False, quality_gate=False,
        )
        captured = {}
        with mock.patch.object(pipeline, "_run", side_effect=lambda cmd, _what: captured.setdefault("cmd", cmd) or 0):
            pipeline.phase1("t", "org/m", "Q", "moe", args)
        cmd = captured["cmd"]
        self.assertIn("--moe-cache-mib", cmd)
        self.assertIn("off,auto,2048", cmd)
        self.assertIn("--moe-cache-cpu-share", cmd)
        self.assertIn("0.25", cmd)

    def test_backends_translate_payload_warns_missing_moe_cache(self):
        import backends
        payload = bench.build_load_payload("org/m", "Q", moe_cache_mib="2048")
        flags, warns = backends.translate_payload(payload, caps={"--n-cpu-moe"})
        self.assertNotIn("--moe-cache-mib", flags)
        self.assertNotIn("2048", flags)
        self.assertTrue(any("--moe-cache-mib" in w for w in warns))


class TestPostShowdownAndMargins(unittest.TestCase):
    def test_showdown_family_switch_runs_post_tuning(self):
        last_payload: dict = {}
        mtp_eval_calls = 0

        def fake_load(base_url, api_key, payload, timeout=180):
            last_payload.clear()
            last_payload.update(payload)
            moe = payload.get("n_cpu_moe", 0)
            spec = payload.get("speculative_type", "none")
            if "mtp" in spec:
                res = 12000 if moe < 3 else 11400
            else:
                res = 11200 - moe * 100
            return {
                "model_identifier": "org/m",
                "resident_mib": res,
                "n_cpu_moe": moe,
            }

        def fake_chat(*_a, **kw):
            nonlocal mtp_eval_calls
            spec = last_payload.get("speculative_type", "none")
            extra = last_payload.get("llama_extra_args") or []
            dn = last_payload.get("spec_draft_n_max")
            th = int(extra[extra.index("-t") + 1]) if "-t" in extra else 6
            has_mc = "--moe-cache-mib" in extra
            prompt_tps = 2000.0 if has_mc else 1000.0
            if spec == "ngram":
                return _response(decode=100.0, prompt=1000.0)
            if "mtp" in spec:
                # Only count timed probes (max_tokens > 96 and not mid-context)
                if kw.get("max_tokens", 0) > 128:
                    mtp_eval_calls += 1
                # First timed eval in Stage spec (plus its mid-context/warmup): make it lose to ngram
                if mtp_eval_calls <= 1 and th == 6 and dn == 3 and not has_mc:
                    return _response(decode=90.0, prompt=1000.0)
                if mtp_eval_calls <= 2 and th == 8 and dn == 3 and not has_mc:
                    return _response(decode=91.0, prompt=1000.0)
                base_dec = 115.0
                if dn == 2:
                    base_dec += 5.0
                if th >= 12:
                    base_dec += 10.0
                return _response(decode=base_dec, prompt=prompt_tps)
            return _response(decode=80.0, prompt=1000.0)

        td = tempfile.mkdtemp()
        args = bench.build_parser().parse_args([
            "tune", "--model", "org/m", "--quant", "Q", "--tag", "post",
            "--offload-axis", "moe", "--offload-grid", "0",
            "--kv-levels", "q8_0", "--spec-modes", "none,ngram,mtp",
            "--draft-n", "2,3", "--load-modes", "mmap",
            "--moe-cache-mib", "off,2048", "--vram-cap-mib", "11450",
            "--probes", "1", "--max-refine-passes", "0",
            "--showdown-top-k", "3", "--showdown-probes", "2",
            "--tune-dir", td,
        ])
        rc = _run_tune(args, fake_load, fake_chat, cpu_count=24)
        self.assertEqual(rc, 0)
        data = _read(td, "post")
        stages = {r["stage"] for r in data["rows"]}
        self.assertIn("post_draft_n", stages)
        self.assertIn("post_threads", stages)
        self.assertIn("post_moe_cache", stages)
        self.assertEqual(data["best"]["spec"], "mtp")
        self.assertEqual(data["best"]["n_cpu_moe"], 3)
        self.assertEqual(data["best"]["draft_n"], 2)
        self.assertEqual(data["best"]["moe_cache_mib"], "2048")

    def test_same_axis_sweeps_accept_small_improvement(self):
        last_payload: dict = {}

        def fake_load(base_url, api_key, payload, timeout=180):
            last_payload.clear()
            last_payload.update(payload)
            return {
                "model_identifier": "org/m",
                "resident_mib": 10000,
                "n_cpu_moe": payload.get("n_cpu_moe", 0),
            }

        def fake_chat(*_a, **_kw):
            extra = last_payload.get("llama_extra_args") or []
            th = int(extra[extra.index("-t") + 1]) if "-t" in extra else 6
            has_mc = "--moe-cache-mib" in extra
            # 102 vs 100 is ~1.5% turn_s improvement (< 3% default margin);
            # 103.5 vs 102 is ~1.2% turn_s improvement (< 3% default margin).
            dec = 100.0
            if th == 8:
                dec = 102.0
            if has_mc:
                dec += 1.5
            return _response(decode=dec, prompt=1000.0)

        td = tempfile.mkdtemp()
        args = bench.build_parser().parse_args([
            "tune", "--model", "org/m", "--quant", "Q", "--tag", "margin",
            "--offload-axis", "moe", "--offload-grid", "2",
            "--kv-levels", "q8_0", "--spec-modes", "none",
            "--load-modes", "mmap", "--moe-cache-mib", "off,2048",
            "--vram-cap-mib", "11450", "--probes", "1",
            "--max-refine-passes", "0", "--showdown-probes", "1",
            "--tune-dir", td,
        ])
        rc = _run_tune(args, fake_load, fake_chat, cpu_count=24)
        self.assertEqual(rc, 0)
        data = _read(td, "margin")
        self.assertEqual(data["best"]["threads"], 8)
        self.assertEqual(data["best"]["moe_cache_mib"], "2048")


class TestMinDecodeTpsAndStrata(unittest.TestCase):
    def test_min_decode_tps_rejects_slow_candidates(self):
        args, td = _args("--vram-cap-mib", "13000", "--min-decode-tps", "70")

        def fake_load(base_url, api_key, payload, timeout=180):
            return {"model_identifier": "org/m", "resident_mib": 10000}

        rc = _run_tune(args, fake_load, lambda *a, **k: _response(decode=65.0))
        self.assertEqual(rc, 1)
        data = _read(td)
        self.assertIsNone(data["best"])
        self.assertEqual(data["probe_sig"]["min_decode_tps"], 70.0)
        for row in data["rows"]:
            if row.get("decode_tps") is not None:
                self.assertEqual(row["status"], "below_min_tps")
                self.assertIsNone(row.get("turn_s"))
                self.assertEqual(row["warning"], "decode_tps<70.0")

    def test_min_decode_tps_selects_fast_candidate(self):
        args, td = _args("--vram-cap-mib", "13000", "--min-decode-tps", "70",
                         "--offload-grid", "0,4")
        state: dict = {"last_moe": None}

        def fake_load(base_url, api_key, payload, timeout=180):
            state["last_moe"] = payload.get("n_cpu_moe", 0)
            return {"model_identifier": "org/m", "resident_mib": 10000}

        def fake_chat(*a, **k):
            if state["last_moe"] == 0:
                return _response(decode=82.0)
            return _response(decode=55.0)

        rc = _run_tune(args, fake_load, fake_chat)
        self.assertEqual(rc, 0)
        data = _read(td)
        self.assertEqual(data["best"]["n_cpu_moe"], 0)
        self.assertGreaterEqual(data["best"]["decode_tps"], 70.0)

    def test_strata_tune_skips_llamacpp_stages_and_sweeps_spec_cost(self):
        args, td = _args("--vram-cap-mib", "13000", "--min-decode-tps", "70",
                         "--kv-levels", "q8_0,f16", "--spec-modes", "none,mtp,ngram",
                         "--draft-n", "2,3")
        last_payload: dict = {}

        def fake_load(base_url, api_key, payload, timeout=180):
            last_payload.clear()
            last_payload.update(payload)
            return {"model_identifier": "org/m", "resident_mib": 11800}

        def fake_chat(*a, **k):
            spec = last_payload.get("spec", last_payload.get("speculative_type"))
            if spec == "none":
                return _response(decode=75.0)
            if spec == "mtp" and last_payload.get("spec_cost"):
                return _response(decode=92.0)
            return _response(decode=88.0)

        cfg = {"base_url": "http://x/v1", "api_key": "strata", "backend": "strata"}
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat):
            rc = bench.cmd_tune(args, cfg)

        self.assertEqual(rc, 0)
        data = _read(td)
        for row in data["rows"]:
            self.assertNotIn(row.get("stage"), ("offload_bs", "load_mode", "moe_cache"))
        self.assertEqual(data["best"]["spec"], "mtp")
        self.assertEqual(data["best_payload"]["vram_reserve_mib"], 1280)
        self.assertIs(data["best_payload"]["spec_cost"], True)

    def test_strata_kv_only_level_sets_base_kv_for_fit_and_spec(self):
        args, td = _args("--vram-cap-mib", "13000", "--kv-levels", "k8v4",
                         "--spec-modes", "none,mtp", "--draft-n", "3")
        payloads: list[dict] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            payloads.append(dict(payload))
            return {"model_identifier": "org/m", "resident_mib": 11500}

        def fake_chat(*a, **k):
            return _response(decode=90.0)

        cfg = {"base_url": "http://x/v1", "api_key": "strata", "backend": "strata"}
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat):
            rc = bench.cmd_tune(args, cfg)

        self.assertEqual(rc, 0)
        data = _read(td)
        stages = {r["stage"] for r in data["rows"]}
        self.assertIn("strata_fit", stages)
        self.assertIn("spec", stages)
        self.assertTrue(payloads)
        self.assertTrue(all(p.get("cache_type_kv") == "k8v4" for p in payloads), payloads)
        self.assertEqual(data["best"]["kv"], "k8v4")

    def test_min_decode_tps_rescued_by_mtp_stage(self):
        args, td = _args("--vram-cap-mib", "13000", "--min-decode-tps", "70",
                         "--kv-levels", "q8_0", "--spec-modes", "none,mtp", "--draft-n", "3")
        last_payload: dict = {}

        def fake_load(base_url, api_key, payload, timeout=180):
            last_payload.clear()
            last_payload.update(payload)
            return {"model_identifier": "org/m", "resident_mib": 11500}

        def fake_chat(*a, **k):
            spec = last_payload.get("speculative_type")
            return _response(decode=95.0 if spec == "mtp" else 58.0)

        cfg = {"base_url": "http://x/v1", "api_key": "strata", "backend": "strata"}
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat):
            rc = bench.cmd_tune(args, cfg)

        self.assertEqual(rc, 0)
        data = _read(td)
        self.assertEqual(data["best"]["spec"], "mtp")
        self.assertGreaterEqual(data["best"]["decode_tps"], 70.0)

    def test_pipeline_phase1_forwards_min_decode_tps_and_strata_profile(self):
        ns = Namespace(
            backend="strata", ctx=32768, temp=0.2, seed=1000, reasoning_effort=None,
            offload_grid=None, max_offload=None, allow_q4_kv=False, resume=False,
            long_prefill_probe=False, quality_gate=False, kv_levels=None,
            spec_modes=None, draft_n=None, load_modes=None, threads=None,
            threads_batch=None, moe_cache_mib=None, moe_cache_cpu_share=None,
            vram_cap_mib=13000, min_decode_tps=70.0, strata_profile="p.json",
            probes=None, top_p=None, top_k=None, min_p=None, presence_penalty=None,
            max_refine_passes=None, showdown_top_k=None, showdown_probes=None,
        )
        captured = {}
        with mock.patch.object(pipeline, "_run", side_effect=lambda cmd, _what: captured.setdefault("cmd", cmd) or 0):
            pipeline.phase1("t", "org/m", "Q", "moe", ns)
        cmd = captured["cmd"]
        self.assertIn("--min-decode-tps", cmd)
        self.assertEqual(cmd[cmd.index("--min-decode-tps") + 1], "70.0")
        self.assertIn("--strata-profile", cmd)
        self.assertEqual(cmd[cmd.index("--strata-profile") + 1], "p.json")


class TestAuditRegressions(unittest.TestCase):
    def test_safe_error_handles_empty_and_multiline_messages(self):
        self.assertEqual(bench._safe_error(ValueError("")), "ValueError")
        self.assertEqual(bench._safe_error(RuntimeError("first line\nsecond")), "first line")

    def test_load_and_probe_errors_are_isolated(self):
        args, td = _args("--offload-grid", "0")

        def empty_load(*a, **k):
            raise RuntimeError("")

        rc = _run_tune(args, empty_load)
        self.assertEqual(rc, 1)
        row = _read(td)["rows"][0]
        self.assertEqual(row["status"], "load_error")
        self.assertEqual(row["error"], "RuntimeError")

        args2, td2 = _args("--offload-grid", "0")

        def bad_chat(*a, **k):
            raise RuntimeError("probe exploded")

        rc2 = _run_tune(
            args2,
            lambda *a, **k: {"model_identifier": "org/m", "resident_mib": 10000},
            bad_chat,
        )
        self.assertEqual(rc2, 1)
        row2 = _read(td2)["rows"][0]
        self.assertEqual(row2["status"], "probe_error")
        self.assertEqual(row2["error"], "probe exploded")

    def test_load_error_and_probe_error_rows_are_not_restored_as_cache(self):
        args, td = _args("--offload-grid", "0")
        out = Path(td) / "t.json"
        with mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            with mock.patch.object(bench.uc, "load_model", lambda *a, **k: {
                    "model_identifier": "org/m", "resident_mib": 10000}):
                self.assertEqual(bench.cmd_tune(args, CFG), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            # Inject a stale transient row carrying the same candidate key.
            stale = dict(data["rows"][0])
            stale.update({"stage": "offload", "status": "load_error", "error": "transient",
                          "decode_tps": None, "turn_s": None})
            data["rows"] = [stale]
            (Path(td) / "t.partial.json").write_text(json.dumps(data), encoding="utf-8")
            loads: list[dict] = []

            def rec_load(base_url, api_key, payload, timeout=180):
                loads.append(payload)
                return {"model_identifier": "org/m", "resident_mib": 10000}

            with mock.patch.object(bench.uc, "load_model", rec_load):
                args2, _ = _args("--offload-grid", "0", "--resume")
                args2.tune_dir = td
                self.assertEqual(bench.cmd_tune(args2, CFG), 0)
            self.assertTrue(loads, "stale load_error rows must not suppress evaluation")

    def test_resume_rejects_model_mismatch(self):
        args, td = _args("--offload-grid", "0")
        with mock.patch.object(bench.uc, "load_model", lambda *a, **k: {
                "model_identifier": "org/m", "resident_mib": 10000}), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args, CFG), 0)
        out = Path(td) / "t.json"
        data = json.loads(out.read_text(encoding="utf-8"))
        data["model"] = "org/other"
        (Path(td) / "t.partial.json").write_text(json.dumps(data), encoding="utf-8")
        loads: list[dict] = []
        with mock.patch.object(bench.uc, "load_model", lambda *a, **k: (
                loads.append(a[2]) or {"model_identifier": "org/m", "resident_mib": 10000})), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            args2, _ = _args("--offload-grid", "0", "--resume")
            args2.tune_dir = td
            self.assertEqual(bench.cmd_tune(args2, CFG), 0)
        self.assertTrue(loads)

    def test_cli_empty_and_invalid_lists_return_2(self):
        for extra in (
            ["--spec-modes", ""],
            ["--draft-n", ""],
            ["--draft-n", "a,3"],
            ["--load-modes", " "],
            ["--kv-levels", " "],
            ["--offload-grid", "x,1"],
            ["--threads", "x"],
        ):
            args, _ = _args(*extra)
            with mock.patch.object(bench.uc, "load_model") as load_mock:
                self.assertEqual(bench.cmd_tune(args, CFG), 2, extra)
                load_mock.assert_not_called()

    def test_min_decode_tps_rechecks_near_threshold(self):
        args, td = _args("--offload-grid", "0", "--min-decode-tps", "70")
        calls = 0

        def fake_chat(*a, **k):
            nonlocal calls
            calls += 1
            return _response(decode=65.0)

        rc = _run_tune(
            args,
            lambda *a, **k: {"model_identifier": "org/m", "resident_mib": 10000},
            fake_chat,
        )
        self.assertEqual(rc, 1)
        row = _read(td)["rows"][0]
        self.assertEqual(row["status"], "below_min_tps")
        self.assertEqual(row.get("recheck_probes"), 3)
        self.assertEqual(calls, 8)

    def test_fail_no_fitting_ignores_over_vram_decode_for_fastest(self):
        args, td = _args("--offload-grid", "0", "--vram-cap-mib", "12250",
                         "--min-decode-tps", "70")

        def fake_load(*a, **k):
            return {"model_identifier": "org/m", "resident_mib": 10000}

        def fake_chat(*a, **k):
            return _response(decode=200.0)

        out = io.StringIO()
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status",
                               lambda *a, **k: {"model_identifier": "org/m", "resident_mib": 13000}), \
             mock.patch.object(bench.uc, "chat_complete", fake_chat), \
             contextlib.redirect_stdout(out):
            rc = bench.cmd_tune(args, CFG)
        self.assertEqual(rc, 1)
        row = _read(td)["rows"][0]
        self.assertEqual(row["status"], "over_vram")
        self.assertEqual(row["decode_tps"], 200.0)
        self.assertIn("fastest observed: None", out.getvalue())

    def test_unknown_vram_sets_warning(self):
        args, td = _args("--offload-grid", "0")
        rc = _run_tune(
            args,
            lambda *a, **k: {},
            lambda *a, **k: _response(),
        )
        self.assertEqual(rc, 0)
        row = _read(td)["rows"][0]
        self.assertEqual(row["warning"], "vram_unknown")

    def test_strata_default_headroom_and_override(self):
        cfg = {"base_url": "http://x/v1", "api_key": "strata", "backend": "strata"}

        def fake_load(*a, **k):
            return {"model_identifier": "org/m", "resident_mib": 9980}

        args, td = _args("--vram-cap-mib", "10000", "--kv-levels", "q8_0",
                         "--offload-axis", "moe")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args, cfg), 1)
        data = _read(td)
        self.assertEqual(data["vram_headroom_mib"], 64)
        self.assertEqual(data["effective_vram_cap_mib"], 9936)
        self.assertTrue(all(r["status"] == "over_vram" for r in data["rows"]))

        args2, td2 = _args("--vram-cap-mib", "10000", "--vram-headroom-mib", "0",
                           "--kv-levels", "q8_0", "--offload-axis", "moe")
        with mock.patch.object(bench.uc, "load_model", fake_load), \
             mock.patch.object(bench.uc, "get_status", lambda *a, **k: {}), \
             mock.patch.object(bench.uc, "chat_complete", lambda *a, **k: _response()):
            self.assertEqual(bench.cmd_tune(args2, cfg), 0)
        self.assertEqual(_read(td2)["effective_vram_cap_mib"], 10000)

    def test_fast_mode_and_margins_recorded(self):
        args, td = _args("--offload-grid", "0", "--fast",
                         "--q4-turn-margin", "0.11", "--f16-turn-margin", "0.0",
                         "--showdown-q4-win-margin", "0.08",
                         "--showdown-f16-tolerance", "0.02")
        rc = _run_tune(
            args,
            lambda *a, **k: {"model_identifier": "org/m", "resident_mib": 10000},
            lambda *a, **k: _response(),
        )
        self.assertEqual(rc, 0)
        data = _read(td)
        self.assertTrue(data["fast"])
        self.assertEqual(data["probe_sig"]["run_probes"], 1)
        self.assertEqual(data["probe_sig"]["run_refine_passes"], 0)
        self.assertEqual(data["tuning_margins"]["q4_turn_margin"], 0.11)
        self.assertEqual(data["tuning_margins"]["f16_turn_margin"], 0.0)
        self.assertEqual(data["tuning_margins"]["showdown_q4_win_margin"], 0.08)
        self.assertEqual(data["tuning_margins"]["showdown_f16_tolerance"], 0.02)

    def test_attach_mode_refused_for_tune_sweep_and_probe_load(self):
        self.assertEqual(
            bench._refuse_unmanaged({"backend": "llamacpp", "llamacpp": {"manage": False}}, "tune"), 2
        )
        self.assertEqual(
            bench._refuse_unmanaged({"backend": "strata", "strata": {"manage": False}}, "sweep"), 2
        )
        self.assertIsNone(
            bench._refuse_unmanaged({"backend": "llamacpp", "llamacpp": {"manage": True}}, "tune")
        )
        args = bench.build_parser().parse_args(["probe", "--model", "org/m", "--quant", "Q"])
        with mock.patch.object(bench.uc, "load_model") as load_mock:
            rc = bench.cmd_probe(args, {"backend": "openai", "base_url": "x", "api_key": "k"})
        self.assertEqual(rc, 2)
        load_mock.assert_not_called()
        for backend in ("llamacpp", "strata"):
            cfg = {"backend": backend, backend: {"manage": False}}
            with mock.patch.object(bench.uc, "load_model") as load_mock:
                self.assertEqual(bench.cmd_probe(args, cfg), 2)
                load_mock.assert_not_called()

    def test_pipeline_main_returns_nonzero_when_phase1_fails(self):
        with tempfile.TemporaryDirectory() as td:
            roster_path = Path(td) / "models.json"
            roster_path.write_text(json.dumps({
                "vram_cap_mib": 12250,
                "models": [{"tag": "m1", "repo": "o/r", "quant": "Q", "offload": "moe"}],
            }), encoding="utf-8")
            with mock.patch.object(
                pipeline.sys, "argv",
                ["pipeline.py", "--backend", "openai", "--models", str(roster_path), "--phase", "1"],
            ), mock.patch.object(pipeline, "phase1", return_value=1), \
               contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(), 1)

    def test_env_fingerprint_rocm_and_backend_version(self):
        def fake_check_output(cmd, **kw):
            joined = " ".join(cmd).lower()
            if "nvidia-smi" in joined:
                raise OSError("missing")
            if "showproductname" in joined:
                if "--json" in joined:
                    return json.dumps({"card0": {"Card series": "AMD Radeon RX 9070 XT"}})
                return "Card series: AMD Radeon RX 9070 XT"
            if "showdriverversion" in joined:
                return "Driver Version: 6.4.0"
            if "llama" in joined:
                return "llama.cpp version 1234"
            raise OSError("unexpected")

        with mock.patch.object(cfg_mod.subprocess, "check_output", side_effect=fake_check_output), \
             mock.patch.object(cfg_mod.backends, "resolve_strata_cmd", return_value="strata"), \
             mock.patch.object(cfg_mod, "_capture_version", return_value="llama.cpp version 1234"):
            env = bench._collect_env_fingerprint({
                "backend": "llamacpp", "llamacpp": {"bin": "/bin/llama-server"},
            })
        self.assertEqual(env["gpu_name"], "AMD Radeon RX 9070 XT")
        self.assertEqual(env["driver_version"], "6.4.0")
        self.assertEqual(env["backend_version"], "llama.cpp version 1234")

    def test_quality_gate_forces_q8_baseline_and_reloads_candidate(self):
        loads: list[dict] = []

        def fake_load(base_url, api_key, payload, timeout=180):
            loads.append(dict(payload))
            return {"model_identifier": "org/m", "resident_mib": 10000}

        args, td = _args("--offload-grid", "0", "--kv-levels", "q4_0",
                         "--allow-q4-kv", "--quality-gate")
        rc = _run_tune(args, fake_load, lambda *a, **k: _response())
        self.assertEqual(rc, 0)
        self.assertEqual([p.get("cache_type_kv") for p in loads], ["q4_0", "q8_0", "q4_0"])
        self.assertEqual(_read(td)["best"]["status"], "ok")

    def test_quality_gate_fails_closed_when_baseline_load_fails(self):
        def fake_load(base_url, api_key, payload, timeout=180):
            if payload.get("cache_type_kv") == "q8_0":
                raise RuntimeError("baseline unavailable")
            return {"model_identifier": "org/m", "resident_mib": 10000}

        args, td = _args("--offload-grid", "0", "--kv-levels", "q4_0",
                         "--allow-q4-kv", "--quality-gate")
        rc = _run_tune(args, fake_load, lambda *a, **k: _response())
        self.assertEqual(rc, 1)
        data = _read(td)
        self.assertIsNone(data["best"])
        self.assertEqual(data["rows"][0]["status"], "quality_failed")
        self.assertEqual(data["rows"][0]["warning"], "quality_gate_missing_baseline")

    def test_quality_gate_fails_closed_when_baseline_code_fails(self):
        row = {"status": "ok", "turn_s": 1.0, "warning": ""}
        bench._quality_gate_decide(row, {"kv": "q4_0"},
                                   {"code_ok": False, "code_text": "bad"},
                                   {"code_ok": True, "code_text": "good"}, None)
        self.assertEqual(row["status"], "quality_failed")
        self.assertEqual(row["warning"], "quality_gate_baseline_failed")

    def test_quality_gate_missing_baseline_fails_closed(self):
        row = {"status": "ok", "turn_s": 1.0, "warning": ""}
        bench._quality_gate_decide(row, {"kv": "q4_0"}, None, {"code_ok": True}, None)
        self.assertEqual(row["status"], "quality_failed")
        self.assertEqual(row["warning"], "quality_gate_missing_baseline")

    def test_sandbox_rejects_unsafe_probe_code(self):
        self.assertTrue(bench._probe_code_is_safe("assert 1 + 1 == 2"))
        self.assertTrue(bench._probe_code_is_safe("from typing import List\nassert List[int]"))
        self.assertFalse(bench._probe_code_is_safe("import os\nos.system('x')"))
        self.assertFalse(bench._probe_code_is_safe("from os import system"))
        self.assertFalse(bench._probe_code_is_safe("open('secret')"))
        self.assertFalse(bench._probe_code_is_safe("().__class__"))
        self.assertFalse(bench._run_code_sandboxed("import os"))

    def test_translate_drops_unsupported_moe_cache_share_flag(self):
        import backends
        payload = bench.build_load_payload("org/m", "Q", moe_cache_mib="2048",
                                           moe_cache_cpu_share=0.25)
        flags, warns = backends.translate_payload(payload, caps={"--n-cpu-moe"})
        self.assertNotIn("--moe-cache-mib", flags)
        self.assertNotIn("--moe-cache-cpu-share", flags)
        self.assertNotIn("2048", flags)
        self.assertNotIn("0.25", flags)
        self.assertTrue(any("--moe-cache-mib" in w for w in warns))


if __name__ == "__main__":
    unittest.main()
