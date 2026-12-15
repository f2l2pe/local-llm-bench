"""Tests for the unmanaged `openai` backend against a local OpenAI-compatible stub (no external network)."""

import argparse
import contextlib
import http.server
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import backends
import bench
import pipeline
import unsloth_client as uc


class _Stub(http.server.BaseHTTPRequestHandler):
    chats: list = []  # request bodies of POST /chat/completions
    gets: list = []  # headers of GET /models
    paths: list = []  # raw paths of GET requests
    models_payload: dict | None = None
    sse_raw: bytes | None = None

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _Stub.gets.append(dict(self.headers))
        _Stub.paths.append(self.path)
        if self.path.endswith("/models"):
            payload = _Stub.models_payload if _Stub.models_payload is not None else {"data": [{"id": "stub-model"}, {"id": "other"}]}
            self._send(json.dumps(payload).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        _Stub.chats.append(json.loads(self.rfile.read(length) or b"{}"))
        if _Stub.sse_raw is not None:
            self._send(_Stub.sse_raw, "text/event-stream")
            return
        events = [
            {"choices": [{"delta": {"content": "```python\nprint(1)\n```"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            # usage only, no llama.cpp "timings" object -> exercises the client-side tps fallback
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 7}},
        ]
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        self._send(body.encode(), "text/event-stream")


class OpenAIStubTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Stub.chats.clear()
        _Stub.gets.clear()
        _Stub.paths.clear()
        _Stub.models_payload = None
        _Stub.sse_raw = None

    def tearDown(self):
        uc.set_backend(None)


class TestOpenAIBackend(OpenAIStubTestCase):
    def test_status_parses_models_with_no_vram_fields(self):
        uc.set_backend(backends.OpenAIBackend(self.base, api_key="sk-test"))
        meta = uc.extract_status_meta(uc.get_status("", ""))
        self.assertEqual(meta["model_id"], "stub-model")
        self.assertIsNone(meta["resident_mib"])
        self.assertIsNone(meta["gguf_variant"])
        self.assertEqual(_Stub.gets[-1].get("Authorization"), "Bearer sk-test")

    def test_status_skips_auth_header_when_key_is_none(self):
        for key in ("none", "NONE"):
            uc.set_backend(backends.OpenAIBackend(self.base, api_key=key))
            uc.get_status("", "")
            self.assertNotIn("Authorization", _Stub.gets[-1])

    def test_configured_model_overrides_autodetect(self):
        uc.set_backend(backends.OpenAIBackend(self.base, model="other"))
        self.assertEqual(uc.extract_status_meta(uc.get_status("", ""))["model_id"], "other")

    def test_unreachable_server_reports_no_model(self):
        uc.set_backend(backends.OpenAIBackend("http://127.0.0.1:1/v1"))
        status = uc.get_status("", "")
        self.assertEqual(status["status"], "unreachable")
        self.assertIsNone(uc.extract_status_meta(status)["model_id"])

    def test_chat_falls_back_to_client_side_tps_without_timings(self):
        uc.set_backend(backends.OpenAIBackend(self.base))
        values = iter([100.0, 102.0])  # 2.0 s wall time, deterministic
        with mock.patch.object(uc.time, "time", side_effect=lambda: next(values, 102.0)):
            res = uc.chat_complete(self.base, "none", "stub-model", "hi")
        self.assertEqual(res["tokens"], 7)
        self.assertEqual(res["wall_s"], 2.0)
        self.assertEqual(res["tps"], round(7 / 2.0, 1))
        self.assertIsNone(res["prompt_tps"])
        self.assertIn("print(1)", res["code"])

    def test_chat_omits_llamacpp_only_keys_by_default(self):
        uc.set_backend(backends.OpenAIBackend(self.base))
        uc.chat_complete(self.base, "none", "stub-model", "hi", top_k=20, min_p=0.0,
                         reasoning_effort="low", presence_penalty=0.0)
        body = _Stub.chats[-1]
        for key in ("top_k", "min_p", "reasoning_effort"):
            self.assertNotIn(key, body)
        self.assertEqual(body["presence_penalty"], 0.0)

    def test_chat_sends_llamacpp_keys_when_opted_in(self):
        uc.set_backend(backends.OpenAIBackend(self.base, extra_sampling=True))
        uc.chat_complete(self.base, "none", "stub-model", "hi", top_k=20, min_p=0.0, reasoning_effort="low")
        body = _Stub.chats[-1]
        self.assertEqual((body["top_k"], body["min_p"], body["reasoning_effort"]), (20, 0.0, "low"))

    def test_load_model_is_refused_and_never_spawns_a_process(self):
        uc.set_backend(backends.OpenAIBackend(self.base))
        with mock.patch("subprocess.Popen") as popen, mock.patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "unmanaged"):
                uc.load_model(self.base, "none", {"model_path": "org/repo"})
            be = uc._BACKEND
            be.start()
            be.stop()
            be.restart()  # lifecycle hooks are no-ops
        popen.assert_not_called()
        run.assert_not_called()

    def test_base_url_normalized_to_single_v1(self):
        be = backends.OpenAIBackend("http://127.0.0.1:9999")
        self.assertEqual(be.base_url, "http://127.0.0.1:9999/v1")
        self.assertEqual(backends.OpenAIBackend(self.base + "/").base_url, self.base)  # no /v1/v1
        uc.set_backend(be := backends.OpenAIBackend(self.base))
        uc.get_status("", "")
        self.assertEqual(_Stub.paths[-1], "/v1/models")

    def test_configure_reads_section_and_env_overrides(self):
        cfg = {"openai": {"base_url": "http://from-config:1/v1", "api_key": "none", "model": None},
               "llamacpp": {"port": 9123}, "base_url": "http://unsloth:8888/v1", "api_key": "unsloth-key"}
        env = {"OPENAI_BASE_URL": self.base + "/", "OPENAI_MODEL": "env-model"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(backends.configure(cfg, "openai"), "openai")
            self.assertEqual(cfg["backend"], "openai")
            self.assertEqual(cfg["base_url"], self.base)
            self.assertEqual(cfg["openai"]["model"], "env-model")
            self.assertEqual(uc._BACKEND.model, "env-model")
            self.assertIsNone(backends.active())  # nothing launched; no llama.cpp process hook
        self.assertEqual(cfg["llamacpp"]["port"], 9123)  # other backends' settings untouched

    def test_load_config_preserves_openai_section(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.json"
            path.write_text(json.dumps({"openai": {"base_url": "http://h:9/v1", "model": "m"}}), encoding="utf-8")
            cfg = uc.load_config(path)
        self.assertEqual(cfg["openai"]["base_url"], "http://h:9/v1")
        self.assertEqual(cfg["openai"]["model"], "m")


class TestCommandGuards(OpenAIStubTestCase):
    def test_tune_returns_nonzero_immediately_for_openai(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = bench.cmd_tune(argparse.Namespace(), {"backend": "openai"})
        self.assertEqual(rc, 2)
        self.assertIn("openai backend is unmanaged; skip Phase 1", out.getvalue())

    def test_sweep_returns_nonzero_immediately_for_openai(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.cmd_sweep(argparse.Namespace(), {"backend": "openai"}), 2)

    def test_run_rejects_tune_file_and_preset_for_openai(self):
        for bad in (argparse.Namespace(tune_file="tune/x.json", preset=None),
                    argparse.Namespace(tune_file=None, preset="p")):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(bench.cmd_run(bad, {"backend": "openai"}), 2)
            self.assertIn("unmanaged", err.getvalue())

    def test_run_writes_openai_backend_to_meta_without_tune_file(self):
        with tempfile.TemporaryDirectory() as td:
            argv = ["run", "--tag", "smoke", "--tasks", "semver", "--repeats", "1", "--results-dir", td]
            args = bench.build_parser().parse_args(argv)
            cfg = {"backend": "openai", "base_url": self.base, "api_key": "none"}
            fake = {
                "content": "```python\ndef f():\n    return 1\n```", "code": "def f():\n    return 1", "tokens": 5,
                "prompt_tokens": 1, "wall_s": 0.01, "tps": 50.0, "prompt_tps": 200.0,
                "reasoning_chars": 0, "finish_reason": "stop", "truncated": False,
            }
            with mock.patch.object(bench.uc, "get_status", return_value={"model_identifier": "stub-model", "backend": "openai"}), \
                 mock.patch.object(bench.uc, "chat_complete", return_value=fake), \
                 mock.patch.object(bench, "ROOT_DIR", Path(td)):
                self.assertEqual(bench.cmd_run(args, cfg), 0)
            meta, sample = (json.loads(l) for l in (Path(td) / "smoke.jsonl").read_text(encoding="utf-8").splitlines()[:2])
        self.assertEqual(meta["backend"], "openai")
        self.assertEqual(meta["model_id"], "stub-model")
        self.assertEqual(sample["seed"], args.seed)  # seed = --seed + i preserved

    def _compare(self, backend_a, backend_b):
        with tempfile.TemporaryDirectory() as td:
            for tag, be in (("a", backend_a), ("b", backend_b)):
                rec = {"type": "meta", "tag": tag}
                if be is not None:
                    rec["backend"] = be
                Path(td, f"{tag}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            args = argparse.Namespace(results_dir=td, tag_a="a", tag_b="b",
                                      exclude_truncated=False, exclude_infra=False)
            out = io.StringIO()
            with mock.patch.object(bench.stats, "paired_compare",
                                   return_value={"tasks": 1, "delta": 0.0, "lo": -0.1, "hi": 0.1, "verdict": "tie"}), \
                 mock.patch.object(bench.stats, "summarize", return_value={"score": 0.5, "n": 1}), \
                 contextlib.redirect_stdout(out):
                self.assertEqual(bench.cmd_compare(args, {}), 0)
        return out.getvalue()

    def test_compare_warns_across_backends(self):
        out = self._compare("llamacpp", "openai")
        self.assertIn("Warning: comparing results from different backends: a=llamacpp vs b=openai", out)
        self.assertIn("Paired delta", out)  # comparison is not blocked

    def test_compare_no_warning_for_same_or_legacy_backend(self):
        self.assertNotIn("Warning: comparing", self._compare("openai", "openai"))
        self.assertNotIn("Warning: comparing", self._compare(None, "unsloth"))  # files predating the field

    def test_empty_models_list_reports_no_models_and_raises_on_probe_or_run(self):
        _Stub.models_payload = {"data": []}
        uc.set_backend(backends.OpenAIBackend(self.base))
        st = uc.get_status("", "")
        self.assertEqual(st["status"], "no_models")
        meta = uc.extract_status_meta(st)
        self.assertIsNone(meta["model_id"])

        cfg = {"backend": "openai", "base_url": self.base, "api_key": "none"}
        probe_args = bench.build_parser().parse_args(["probe"])
        with self.assertRaisesRegex(RuntimeError, "No active model loaded"):
            bench.cmd_probe(probe_args, cfg)

        with tempfile.TemporaryDirectory() as td:
            run_args = bench.build_parser().parse_args(
                ["run", "--tag", "empty", "--tasks", "semver", "--repeats", "1", "--results-dir", td]
            )
            with self.assertRaisesRegex(RuntimeError, "No model loaded"):
                bench.cmd_run(run_args, cfg)

    def test_sse_streaming_without_space_after_colon_and_usage_chunk(self):
        _Stub.sse_raw = (
            b'data:{"choices":[{"delta":{"reasoning_content":"step 1"},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"```python\\nx = 42\\n```"},"finish_reason":"stop"}]}\n\n'
            b'data:{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8}}\n\n'
            b'data:[DONE]\n\n'
        )
        uc.set_backend(backends.OpenAIBackend(self.base))
        values = iter([200.0, 200.5])
        with mock.patch.object(uc.time, "time", side_effect=lambda: next(values, 200.5)):
            res = uc.chat_complete(self.base, "none", "stub-model", "hi")
        self.assertEqual(res["code"], "x = 42")
        self.assertEqual(res["reasoning_chars"], len("step 1"))
        self.assertEqual(res["tokens"], 8)
        self.assertEqual(res["prompt_tokens"], 12)
        self.assertEqual(res["tps"], 16.0)
        self.assertFalse(res["truncated"])

    def test_pipeline_openai_refuses_multi_tag_and_runs_single_tag(self):
        with tempfile.TemporaryDirectory() as td:
            roster_path = Path(td) / "models.json"
            roster_path.write_text(
                json.dumps({
                    "vram_cap_mib": 12250,
                    "models": [
                        {"tag": "m1", "repo": "o/r1", "quant": "Q4_K_M", "offload": "moe", "role": 1, "priority": True},
                        {"tag": "m2", "repo": "o/r2", "quant": "Q4_K_M", "offload": "moe", "role": 1, "priority": False},
                    ],
                }),
                encoding="utf-8",
            )
            with mock.patch.object(pipeline.sys, "argv", ["pipeline.py", "--backend", "openai", "--models", str(roster_path)]):
                with self.assertRaises(SystemExit) as cm:
                    pipeline.main()
                self.assertIn("openai backend runs one loaded model at a time", str(cm.exception))

            ran_cmds: list[list[str]] = []
            with mock.patch.object(
                pipeline.sys,
                "argv",
                ["pipeline.py", "--backend", "openai", "--models", str(roster_path), "--only", "m1", "--no-leaderboard"],
            ), mock.patch.object(pipeline, "_run", side_effect=lambda cmd, what: (ran_cmds.append(cmd), 0)[1]), \
               contextlib.redirect_stdout(io.StringIO()):
                pipeline.main()
            self.assertEqual(len(ran_cmds), 1)
            self.assertIn("run", ran_cmds[0])
            self.assertIn("m1", ran_cmds[0])
            self.assertNotIn("--tune-file", ran_cmds[0])


if __name__ == "__main__":
    unittest.main()
