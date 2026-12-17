"""Unit tests for Strata backend discovery, payload translation, and lifecycle."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import backends
import unsloth_client as uc


class TestStrataDiscovery(unittest.TestCase):
    def test_resolve_precedence(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            active_json = Path(tmp) / "active.json"
            with open(active_json, "w", encoding="utf-8") as fh:
                json.dump({"directory": "env-test"}, fh)
            bin_dir = os.path.join(tmp, "env-test", "share", "strata", "terminal", "current", "bin")
            os.makedirs(bin_dir, exist_ok=True)
            with open(os.path.join(bin_dir, "strata.cmd"), "w", encoding="utf-8") as fh:
                fh.write("@echo off\r\n")

            env = dict(os.environ)
            env.pop("STRATA_BIN", None)
            with mock.patch.dict(os.environ, env, clear=True):
                resolved = backends.resolve_strata_cmd(None, active_json)
                self.assertTrue(resolved.endswith("strata.cmd"))
                self.assertEqual(backends.resolve_strata_cmd("/custom/strata", active_json), "/custom/strata")

            env["STRATA_BIN"] = "/env/strata"
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(backends.resolve_strata_cmd(None, active_json), "/env/strata")

    def test_discover_profile_matches_quant(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "iq2s.json").write_text(
                json.dumps({"args": ["--native", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S.gguf"]}), encoding="utf-8"
            )
            (tmp_path / "iq3xxs.json").write_text(
                json.dumps({"args": ["--native", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf"]}), encoding="utf-8"
            )
            found = backends.discover_strata_profile(
                "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "GSQ-RCO-IQ3_XXS", [tmp_path]
            )
            self.assertEqual(found, tmp_path / "iq3xxs.json")


class TestStrataTranslate(unittest.TestCase):
    def test_gguf_kv_vram_mtp_spec_cost_and_cleanup(self):
        base = {
            "exe": "strata.exe",
            "args": ["--native", "m.gguf", "--max-context", "8192", "--kv", "fp16",
                     "--mtp", "rt.bin", "--expert-profile-save", "ep.bin"],
            "vision": {"gpu": True},
            "args_written": ["--kv", "fp16"],
        }
        prof, _warns = backends.translate_strata_payload(base, {
            "max_seq_length": 32768, "cache_type_kv": "q8_0", "vram_reserve_mib": 1280,
            "speculative_type": "mtp", "spec_draft_n_max": 4, "spec_cost": True,
            "disable_vision": True,
        })
        args = prof["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "32768")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--vram-reserve-mib") + 1], "1280")
        self.assertEqual(args[args.index("--spec") + 1], "4")
        self.assertIn("--mtp", args)
        self.assertNotIn("--expert-profile-save", args)
        self.assertNotIn("vision", prof)
        self.assertNotIn("args_written", prof)
        self.assertEqual(prof["env"]["STRATA_SPEC_COST"], "1")

        prof2, _warns2 = backends.translate_strata_payload(base, {"speculative_type": "none", "spec_cost": False})
        args2 = prof2["args"]
        self.assertNotIn("--mtp", args2)
        self.assertEqual(args2[args2.index("--spec") + 1], "2")
        self.assertEqual(prof2["drafting"], "off")
        self.assertEqual(prof2["env"]["STRATA_SPEC_COST"], "0")

        _prof3, warns = backends.translate_strata_payload(base, {"speculative_type": "mtp+ngram"})
        self.assertTrue(any("ngram" in w.lower() for w in warns))

    def test_q4_lite_uses_max_ctx_and_qwen4_mtp_mode(self):
        base = {
            "exe": "component:strata-q4-lite/strata-q4-lite",
            "qwen4_mtp": "m.strata",
            "qwen4_mtp_mode": "on",
            "args": ["--model", "a.strata", "--max-ctx", "8192", "--kv", "q4_0", "--spec", "3"],
        }
        prof, _warns3 = backends.translate_strata_payload(base, {
            "max_seq_length": 32768, "cache_type_kv": "f16", "speculative_type": "none",
        })
        args = prof["args"]
        self.assertEqual(args[args.index("--max-ctx") + 1], "32768")
        self.assertNotIn("--max-context", args)
        self.assertNotIn("--spec", args)
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(prof["qwen4_mtp_mode"], "off")

    def test_q4_lite_native_pack_preserves_max_context_and_sets_mtp_spec(self):
        base = {
            "exe": "component:strata-q4-lite",
            "arch": "qwen4exp_q4_lite",
            "qwen4_mtp": "mtp-rt-blk40",
            "qwen4_mtp_mode": "on",
            "qwen4_mtp_spec": 3,
            "args": ["--pack", "p", "--native", "trunk40.gguf", "--max-context", "32768", "--kv", "int8", "--spec", "2"],
        }
        prof, _ = backends.translate_strata_payload(base, {
            "max_seq_length": 16384, "speculative_type": "mtp", "spec_draft_n_max": 4,
        })
        self.assertEqual(prof["args"][prof["args"].index("--max-context") + 1], "16384")
        self.assertNotIn("--max-ctx", prof["args"])
        self.assertEqual(prof["qwen4_mtp_spec"], 4)
        self.assertEqual(prof["qwen4_mtp_mode"], "on")

    def test_inkling_uses_fp8_kv_and_draft_flag_without_spec_or_vram_reserve(self):
        base = {
            "exe": "component:strata-inkling",
            "arch": "inkling2_loop",
            "args": ["--native", "Inkling-2-Mini-SQ-15.strata", "--max-context", "32768", "--draft", "off"],
            "drafting": "off",
        }
        prof, warns = backends.translate_strata_payload(base, {
            "max_seq_length": 65536, "cache_type_kv": "q8_0",
            "vram_reserve_mib": 1024, "speculative_type": "none",
        })
        args = prof["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(args[args.index("--kv") + 1], "fp8")
        self.assertEqual(args[args.index("--draft") + 1], "off")
        self.assertEqual(prof["drafting"], "off")
        self.assertNotIn("--spec", args)
        self.assertNotIn("--vram-reserve-mib", args)
        self.assertTrue(any("vram_reserve_mib" in w for w in warns))


class TestStrataBackendLifecycle(unittest.TestCase):
    def test_configure_strata_and_status(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    body = {"status": "ok"}
                elif self.path == "/v1/status":
                    body = {
                        "service": "strata", "model": "qwen4-iq2s", "loaded": True,
                        "cache_max_tokens": 32768,
                        "machine": {"gpu": {"name": "RX 9070 XT", "used_mib": 11900}},
                    }
                else:
                    body = {}
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        cfg = {"base_url": "http://x/v1", "api_key": ""}
        env = dict(os.environ)
        env.pop("BENCH_BACKEND", None)
        try:
            with mock.patch.dict(os.environ, env, clear=True):
                backends.configure(cfg, "strata")
                cfg["strata"] = {"port": srv.server_port, "manage": False}
                backends.configure(cfg, "strata")
                self.assertEqual(cfg["base_url"], f"http://127.0.0.1:{srv.server_port}/v1")
                self.assertEqual(os.environ["BENCH_BACKEND"], "strata")
                self.assertIs(uc._BACKEND, backends.active())
                status = uc.get_status(cfg["base_url"], cfg["api_key"])
                self.assertEqual(status["status"], "ready")
                self.assertEqual(status["resident_mib"], 11900)
                self.assertEqual(status["backend"], "strata")
                self.assertEqual(status["model_identifier"], "qwen4-iq2s")
        finally:
            uc.set_backend(None)
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()