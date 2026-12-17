"""Tests for the stdlib judge (judge.py) and its bench.py integration.

No network and no real llama-server: urllib.request.urlopen and
subprocess.Popen are mocked.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402
import judge  # noqa: E402

GPU_VARS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES")


def _judge_cfg(**over) -> dict:
    base = {
        "mode": "remote", "base_url": "http://judge.test/v1", "api_key": "",
        "model": "m", "bin": "", "port": 0, "ctx": 0, "threads": 0,
        "timeout": 5, "load_timeout": 0,
    }
    base.update(over)
    return base


def _chat_resp(content: str) -> mock.MagicMock:
    body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    resp = mock.MagicMock()
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _http_error(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(body.encode()))


class TestResolveConfig(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in [
            "JUDGE_MODE", "JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL", "JUDGE_BIN",
            "JUDGE_PORT", "JUDGE_CTX", "JUDGE_THREADS", "JUDGE_TIMEOUT", "JUDGE_LOAD_TIMEOUT",
            "LLAMA_SERVER_BIN"]}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_unconfigured_returns_none(self):
        self.assertIsNone(judge.resolve_judge_config({}))

    def test_kwargs_beat_env_beat_cfg(self):
        os.environ["JUDGE_MODEL"] = "env-model"
        cfg = {"judge": {"base_url": "http://cfg/v1", "model": "cfg-model", "mode": "remote"}}
        out = judge.resolve_judge_config(cfg, model="kw-model")
        self.assertEqual(out["model"], "kw-model")
        self.assertEqual(out["base_url"], "http://cfg/v1")
        out2 = judge.resolve_judge_config(cfg)
        self.assertEqual(out2["model"], "env-model")

    def test_remote_strips_trailing_slash_and_auto_mode(self):
        out = judge.resolve_judge_config({"judge": {"base_url": "http://x/v1/", "model": "m"}})
        self.assertEqual(out["mode"], "remote")
        self.assertEqual(out["base_url"], "http://x/v1")

    def test_llamacpp_defaults_and_bin_fallback(self):
        out = judge.resolve_judge_config({"judge": {"mode": "llamacpp"}})
        self.assertEqual(out["mode"], "llamacpp")
        self.assertEqual(out["port"], 8099)
        self.assertEqual(out["base_url"], "http://127.0.0.1:8099/v1")
        self.assertEqual(out["bin"], "llama-server")
        self.assertEqual(out["model"], judge.DEFAULT_LLAMACPP_MODEL)

        os.environ["LLAMA_SERVER_BIN"] = "/env/llama"
        self.assertEqual(judge.resolve_judge_config({"judge": {"mode": "llamacpp"}})["bin"], "/env/llama")
        os.environ.pop("LLAMA_SERVER_BIN")
        out3 = judge.resolve_judge_config({"judge": {"mode": "llamacpp"}, "llamacpp": {"bin": "/cfg/llama"}})
        self.assertEqual(out3["bin"], "/cfg/llama")

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            judge.resolve_judge_config({"judge": {"mode": "bogus", "base_url": "x", "model": "m"}})


class TestCpuLlamaServer(unittest.TestCase):
    def _cfg(self, model="Qwen/Q:Q4_K_M"):
        return judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": model}})

    def test_args_are_cpu_only_and_use_hf_for_repo_spec(self):
        srv = judge.CpuLlamaJudgeServer(self._cfg())
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset()):
            args = srv._build_args()
        self.assertIn("-ngl", args)
        self.assertEqual(args[args.index("-ngl") + 1], "0")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "8099")
        self.assertEqual(args[args.index("-hf") + 1], "Qwen/Q:Q4_K_M")
        self.assertNotIn("-m", args)
        self.assertNotIn("--device", args)

    def test_local_file_uses_m_flag(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            path = f.name
        try:
            srv = judge.CpuLlamaJudgeServer(self._cfg(model=path))
            with mock.patch.object(judge, "_supported_flags", return_value=frozenset()):
                args = srv._build_args()
            self.assertEqual(args[args.index("-m") + 1], path)
            self.assertNotIn("-hf", args)
        finally:
            os.unlink(path)

    def test_device_flag_appended_only_when_supported(self):
        srv = judge.CpuLlamaJudgeServer(self._cfg())
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset({"--device"})):
            args = srv._build_args()
        self.assertEqual(args[args.index("--device") + 1], "none")

    def test_start_sets_gpu_env_to_empty_and_polls_health_then_stops(self):
        srv = judge.CpuLlamaJudgeServer(self._cfg())
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        health_ok = mock.MagicMock()
        health_ok.status = 200
        health_ok.__enter__.return_value = health_ok
        health_ok.__exit__.return_value = False
        captured = {}

        def fake_popen(args, **kw):
            captured["env"] = kw["env"]
            return proc

        with mock.patch.object(judge.subprocess, "Popen", side_effect=fake_popen), \
             mock.patch.object(judge, "_supported_flags", return_value=frozenset()), \
             mock.patch.object(judge.urllib.request, "urlopen", return_value=health_ok) as uo, \
             mock.patch.object(judge.time, "sleep"):
            srv.start()
            for var in GPU_VARS:
                self.assertEqual(captured["env"][var], "")
            self.assertTrue(uo.call_args[0][0].endswith("/health"))
            srv.stop()
        proc.terminate.assert_called_once()

    def test_stop_kills_when_terminate_times_out(self):
        srv = judge.CpuLlamaJudgeServer(self._cfg())
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.wait.side_effect = [judge.subprocess.TimeoutExpired("x", 10), 0]
        srv.proc = proc
        srv.stop()
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()


class TestRepetitionAndJson(unittest.TestCase):
    def test_detects_repeated_substring(self):
        text = "The answer is: " + ("ABCDEFGHIJKLMNOPQRSTUVWX" * 6)
        self.assertTrue(judge.has_repetition_loop(text))

    def test_detects_repeated_line(self):
        text = "\n".join(["this line repeats many times over"] * 6)
        self.assertTrue(judge.has_repetition_loop(text))

    def test_ignores_normal_code_and_markdown(self):
        text = (
            "# Plan\n\n- Add `merge_intervals` in utils.py\n- Write tests in test_utils.py\n"
            "def f(x):\n    return x + 1\n\nassert f(1) == 2\n"
        )
        self.assertFalse(judge.has_repetition_loop(text))

    def test_extract_json_raw_fenced_and_prose(self):
        self.assertEqual(judge._extract_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(judge._extract_json_object('```json\n{"a": 2}\n```'), {"a": 2})
        self.assertEqual(judge._extract_json_object('Sure! {"a": 3} hope it helps'), {"a": 3})
        with self.assertRaises(ValueError):
            judge._extract_json_object("no json here")

    def test_judge_json_retries_without_response_format_on_400(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode())
            calls.append("response_format" in body)
            if "response_format" in body:
                raise _http_error(400, "unsupported response_format")
            return _chat_resp('{"ok": true}')

        with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen):
            out = judge._judge_json(_judge_cfg(), "sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls, [True, False])

    def test_judge_json_error_never_leaks_api_key(self):
        cfg = _judge_cfg(api_key="SECRET-KEY-123")
        with mock.patch.object(judge.urllib.request, "urlopen",
                               side_effect=_http_error(500, "server exploded")):
            with self.assertRaises(RuntimeError) as ctx:
                judge._judge_json(cfg, "s", "u")
        self.assertNotIn("SECRET-KEY-123", str(ctx.exception))
        self.assertIn("500", str(ctx.exception))


class TestPublicScoring(unittest.TestCase):
    def _score(self, raw: dict, plan: str = "plan text"):
        with mock.patch.object(judge, "_judge_json", return_value=raw):
            return judge.score_plan(plan, "task", judge_cfg=_judge_cfg())

    def test_score_sums_criteria_and_clamps_confidence(self):
        out = self._score({
            "specificity": 1, "completeness": 1, "ordering": 0,
            "verification": 1, "formatting": 1, "confidence": 1.7, "reason": " ok ",
        })
        self.assertEqual(out["score"], 4)
        self.assertEqual(out["confidence"], 1.0)
        self.assertEqual(out["reason"], "ok")

    def test_formatting_forced_zero_on_repetition(self):
        loop = "\n".join(["repeat this exact plan line here"] * 8)
        out = self._score({
            "specificity": 1, "completeness": 1, "ordering": 1,
            "verification": 1, "formatting": 1, "confidence": 0.9,
        }, plan=loop)
        self.assertEqual(out["criteria"]["formatting"], 0)
        self.assertEqual(out["score"], 4)

    def test_rejects_non_binary_criterion(self):
        with self.assertRaises(ValueError):
            self._score({"specificity": 2, "completeness": 1, "ordering": 1,
                         "verification": 1, "formatting": 1, "confidence": 0.5})

    def test_check_degradation_validates_verdict(self):
        with mock.patch.object(judge, "_judge_json",
                               return_value={"verdict": "degraded", "confidence": 0.85, "reason": "r"}):
            out = judge.check_degradation("p", "b", "c", judge_cfg=_judge_cfg())
        self.assertEqual(out["verdict"], "degraded")
        with mock.patch.object(judge, "_judge_json",
                               return_value={"verdict": "terrible", "confidence": 0.5}):
            with self.assertRaises(ValueError):
                judge.check_degradation("p", "b", "c", judge_cfg=_judge_cfg())


class TestReviewTag(unittest.TestCase):
    def test_review_writes_reviews_json_and_reads_back(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            results = root / "results"
            reviews = root / "reviews"
            results.mkdir()
            plan = root / "PLAN.md"
            plan.write_text("# plan\n- step", encoding="utf-8")
            meta = {"type": "meta", "tag": "t1"}
            sample = {"type": "sample", "task": "unknown_task", "seed": 1000, "plan_path": str(plan)}
            (results / "t1.jsonl").write_text(
                json.dumps(meta) + "\n" + json.dumps(sample) + "\n", encoding="utf-8")

            with mock.patch.object(judge, "score_plan", return_value={
                "score": 4, "confidence": 0.5, "criteria": {}, "reason": "",
            }), mock.patch.object(judge, "stop_managed_judge") as stop:
                out = bench.review_tag("t1", results, reviews, _judge_cfg())

            self.assertEqual(out["plan_quality"], 4.0)
            self.assertTrue(out["needs_human_review"])
            self.assertEqual(out["min_confidence"], 0.5)
            stop.assert_called_once()
            loaded = bench.load_reviews(reviews)
            self.assertEqual(loaded["t1"], 4.0)

    def test_review_raises_when_no_plan_files(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td) / "results"
            results.mkdir()
            (results / "t2.jsonl").write_text(
                json.dumps({"type": "meta", "tag": "t2"}) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                bench.review_tag("t2", results, Path(td) / "reviews", _judge_cfg())


class TestTuneQualityGate(unittest.TestCase):
    """Gate 1 always; Gate 2 only when a judge is configured."""

    def _run(self, judge_cfg, q4_judge: dict | None, *, q8_reasoning: str = "reasoning ok",
             q4_reasoning: str = "reasoning ok", q4_code_ok: bool = True):
        probes = {
            "q8_0": {"code_ok": True, "code_text": "base", "reasoning_text": q8_reasoning,
                     "reasoning_loop": False},
            "q4_0": {"code_ok": q4_code_ok, "code_text": "cand", "reasoning_text": q4_reasoning,
                     "reasoning_loop": False},
        }
        with mock.patch.object(bench.judge, "check_degradation",
                               side_effect=q4_judge or []) as jp:
            row = {"status": "ok", "turn_s": 1.0, "warning": ""}
            bench._quality_gate_decide(row, {"kv": "q4_0"}, probes["q8_0"], probes["q4_0"], judge_cfg)
        return row, jp

    def test_gate1_only_without_judge(self):
        row, _ = self._run(None, None, q4_code_ok=False)
        self.assertEqual(row["status"], "quality_failed")
        self.assertEqual(row["warning"], "quality_gate_code_failed")

    def test_gate2_equivalent_passes(self):
        row, _ = self._run(_judge_cfg(),
                           [{"verdict": "equivalent", "confidence": 0.9, "reason": ""}] * 2)
        self.assertEqual(row["status"], "ok")
        self.assertIn("quality_judge", row)

    def test_gate2_degraded_high_confidence_demotes(self):
        row, _ = self._run(_judge_cfg(),
                           [{"verdict": "degraded", "confidence": 0.85, "reason": ""}] * 2)
        self.assertEqual(row["status"], "quality_failed")
        self.assertEqual(row["warning"], "quality_gate_degraded")

    def test_gate2_degraded_low_confidence_does_not_demote(self):
        row, _ = self._run(_judge_cfg(),
                           [{"verdict": "degraded", "confidence": 0.5, "reason": ""}] * 2)
        self.assertEqual(row["status"], "ok")

    def test_reasoning_judge_skipped_when_baseline_empty(self):
        row, jp = self._run(_judge_cfg(),
                            [{"verdict": "equivalent", "confidence": 0.9, "reason": ""}],
                            q8_reasoning="")
        self.assertEqual(jp.call_count, 1)
        self.assertNotIn("reasoning", row["quality_judge"])

    def test_judge_error_does_not_crash(self):
        with mock.patch.object(bench.judge, "check_degradation",
                               side_effect=RuntimeError("boom")):
            row = {"status": "ok", "turn_s": 1.0, "warning": ""}
            q8 = {"code_ok": True, "code_text": "b", "reasoning_text": "", "reasoning_loop": False}
            q4 = {"code_ok": True, "code_text": "c", "reasoning_text": "", "reasoning_loop": False}
            bench._quality_gate_decide(row, {"kv": "q4_0"}, q8, q4, _judge_cfg())
        self.assertEqual(row["status"], "quality_failed")
        self.assertIsNone(row["turn_s"])
        self.assertEqual(row["warning"], "quality_judge_error:RuntimeError")

    def test_cmd_tune_stops_managed_judge_in_finally(self):
        args = Namespace(quality_gate=False)
        with mock.patch.object(bench, "_cmd_tune_impl", side_effect=RuntimeError("x")), \
             mock.patch.object(bench.judge, "stop_managed_judge") as stop:
            with self.assertRaises(RuntimeError):
                bench.cmd_tune(args, {})
        stop.assert_called_once()


class TestLifecycleAndRegressions(unittest.TestCase):
    def _srv(self, **over):
        cfg = judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": "Q/M:Q4",
                                                    "load_timeout": 3, **over}})
        return judge.CpuLlamaJudgeServer(cfg)

    def test_early_process_exit_closes_log_and_resets_proc(self):
        srv = self._srv()
        proc = mock.MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        srv.proc = proc
        srv._log_fh = mock.MagicMock()
        log = srv._log_fh
        with mock.patch.object(judge.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                srv._wait_ready()
        self.assertIn("exited with code 1", str(ctx.exception))
        log.close.assert_called_once()
        self.assertIsNone(srv.proc)
        self.assertIsNone(srv._log_fh)

    def test_failed_popen_closes_log_and_reraises(self):
        srv = self._srv()
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset()), \
             mock.patch.object(judge.subprocess, "Popen", side_effect=FileNotFoundError("no bin")), \
             mock.patch.object(judge.time, "sleep"):
            with self.assertRaises(FileNotFoundError):
                srv.start()
        self.assertIsNone(srv._log_fh)
        self.assertIsNone(srv.proc)

    def test_no_mmproj_included_when_supported(self):
        srv = self._srv()
        with mock.patch.object(judge, "_supported_flags",
                               return_value=frozenset({"--no-mmproj"})):
            args = srv._build_args()
        self.assertIn("--no-mmproj", args)
        self.assertNotIn("--device", args)

    def test_no_mmproj_omitted_when_unsupported(self):
        srv = self._srv()
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset()):
            args = srv._build_args()
        self.assertNotIn("--no-mmproj", args)

    def test_reasoning_off_included_only_when_supported(self):
        srv = self._srv()
        with mock.patch.object(judge, "_supported_flags",
                               return_value=frozenset({"--reasoning"})):
            args = srv._build_args()
        idx = args.index("--reasoning")
        self.assertEqual(args[idx + 1], "off")
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset()):
            self.assertNotIn("--reasoning", srv._build_args())

    def test_supported_flags_does_not_confuse_reasoning_prefix(self):
        judge._FLAG_CACHE.pop("fake-llama-prefix", None)
        out = mock.MagicMock(stdout="--device x --reasoning-format auto", stderr="")
        with mock.patch.object(judge.subprocess, "run", return_value=out):
            found = judge._supported_flags("fake-llama-prefix")
        self.assertEqual(found, frozenset({"--device"}))

    def test_supported_flags_runs_help_once(self):
        judge._FLAG_CACHE.pop("fake-llama", None)
        out = mock.MagicMock(stdout="--device x --no-mmproj", stderr="")
        with mock.patch.object(judge.subprocess, "run", return_value=out) as run:
            first = judge._supported_flags("fake-llama")
            second = judge._supported_flags("fake-llama")
        self.assertEqual(first, frozenset({"--device", "--no-mmproj"}))
        self.assertEqual(first, second)
        run.assert_called_once()

    def test_repetition_honors_custom_min_repeats(self):
        # 3 back-to-back repeats of a 24+ char unit: loops at min_repeats=3, not at default 5.
        unit = "abcdefghijklmnopqrstuvwxyz"
        text = "intro " + unit * 3 + " end"
        self.assertFalse(judge.has_repetition_loop(text))
        self.assertTrue(judge.has_repetition_loop(text, min_repeats=3))

    def test_repetition_honors_custom_min_len(self):
        text = "short" * 6  # 5-char unit: not a loop at default min_len=24
        self.assertFalse(judge.has_repetition_loop(text))
        self.assertTrue(judge.has_repetition_loop(text, min_len=5, min_repeats=5))

    def test_judge_json_retries_400_without_response_format_in_body(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode())
            calls.append("response_format" in body)
            if "response_format" in body:
                # Error body deliberately does NOT mention response_format.
                raise _http_error(400, "bad request")
            return _chat_resp('{"ok": true}')

        with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen):
            out = judge._judge_json(_judge_cfg(), "sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls, [True, False])

    def test_judge_json_retries_422_without_response_format_in_body(self):
        calls = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode())
            calls.append("response_format" in body)
            if "response_format" in body:
                raise _http_error(422, "unprocessable")
            return _chat_resp('{"ok": true}')

        with mock.patch.object(judge.urllib.request, "urlopen", side_effect=fake_urlopen):
            out = judge._judge_json(_judge_cfg(), "sys", "user")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls, [True, False])

    def test_load_config_preserves_judge(self):
        import unsloth_client as uc
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            p.write_text(json.dumps({
                "backend": "unsloth",
                "judge": {"mode": "llamacpp", "model": "/tmp/j.gguf", "port": 8099},
            }), encoding="utf-8")
            cfg = uc.load_config(p)
        resolved = judge.resolve_judge_config(cfg)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["mode"], "llamacpp")
        self.assertEqual(resolved["model"], "/tmp/j.gguf")
        self.assertEqual(resolved["port"], 8099)

    def test_gpu_judge_server_preserves_gpu_env_and_omits_device_none(self):
        srv = self._srv(gpu_layers=99)
        with mock.patch.object(judge, "_supported_flags", return_value=frozenset({"--device", "--reasoning"})):
            args = srv._build_args()
        idx = args.index("-ngl")
        self.assertEqual(args[idx + 1], "99")
        self.assertNotIn("--device", args)

        seen_env = {}

        def fake_popen(_args, **kwargs):
            seen_env.update(kwargs.get("env") or {})
            raise FileNotFoundError("stop")

        with mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "0"}, clear=False), \
             mock.patch.object(judge, "_supported_flags", return_value=frozenset()), \
             mock.patch.object(judge.subprocess, "Popen", side_effect=fake_popen):
            with self.assertRaises(FileNotFoundError):
                srv.start()
        self.assertEqual(seen_env.get("ROCR_VISIBLE_DEVICES"), "0")

    def test_resolve_review_judge_uses_unsloth_when_reachable(self):
        cfg = {"backend": "unsloth", "base_url": "http://127.0.0.1:8888/v1", "api_key": "k"}
        jcfg = judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": "org/j:Q4_K_M"}})
        with mock.patch.object(bench.uc, "get_status", return_value={"model_id": None, "gpu_layers": 0}), \
             mock.patch.object(bench.uc, "load_model", return_value={"model_id": "loaded-judge"}) as lm:
            out = bench._resolve_review_judge_cfg(cfg, jcfg)
        self.assertEqual(out["mode"], "remote")
        self.assertEqual(out["base_url"], "http://127.0.0.1:8888/v1")
        self.assertEqual(out["model"], "loaded-judge")
        payload = lm.call_args[0][2]
        self.assertEqual(payload["gpu_layers"], 99)
        self.assertIn("--reasoning", payload.get("llama_extra_args", []))

    def test_resolve_review_judge_reuses_already_loaded_unsloth_gpu_model(self):
        cfg = {"backend": "unsloth", "base_url": "http://127.0.0.1:8888/v1", "api_key": "k"}
        jcfg = judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": "/tmp/gemma-4.gguf"}})
        with mock.patch.object(bench.uc, "get_status", return_value={"model_id": "/tmp/gemma-4.gguf", "gpu_layers": 99}), \
             mock.patch.object(bench.uc, "load_model") as lm:
            out = bench._resolve_review_judge_cfg(cfg, jcfg)
        lm.assert_not_called()
        self.assertEqual(out["mode"], "remote")
        self.assertEqual(out["model"], "/tmp/gemma-4.gguf")

    def test_resolve_review_judge_falls_back_to_gpu_server_then_cpu(self):
        cfg = {"backend": "unsloth", "base_url": "http://127.0.0.1:8888/v1", "api_key": "k"}
        jcfg = judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": "org/j:Q4_K_M"}})
        with mock.patch.object(bench.uc, "get_status", side_effect=RuntimeError("down")), \
             mock.patch.object(bench.judge, "ensure_judge_ready", return_value=None):
            out = bench._resolve_review_judge_cfg(cfg, jcfg)
        self.assertEqual(out["mode"], "llamacpp")
        self.assertEqual(out["gpu_layers"], 99)

        with mock.patch.object(bench.uc, "get_status", side_effect=RuntimeError("down")), \
             mock.patch.object(bench.judge, "ensure_judge_ready", side_effect=RuntimeError("oom")), \
             mock.patch.object(bench.judge, "stop_managed_judge") as stop:
            out = bench._resolve_review_judge_cfg(cfg, jcfg)
        stop.assert_called_once()
        self.assertEqual(out["gpu_layers"], 0)

    def test_resolve_review_judge_respects_explicit_llamacpp_mode(self):
        cfg = {"backend": "unsloth", "base_url": "http://127.0.0.1:8888/v1", "api_key": "k"}
        jcfg = judge.resolve_judge_config({"judge": {"mode": "llamacpp", "model": "org/j:Q4_K_M"}})
        out = bench._resolve_review_judge_cfg(cfg, jcfg, explicit_mode="llamacpp")
        self.assertEqual(out["mode"], "llamacpp")
        self.assertEqual(out["gpu_layers"], 0)


if __name__ == "__main__":
    unittest.main()
