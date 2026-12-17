"""Tests for backends.py: flag translation, probe parsing, selection, and a fake llama-server."""

import http.server
import json
import os
import threading
import unittest
from unittest import mock

import backends
import unsloth_client as uc


class TestTranslate(unittest.TestCase):
    def test_repo_payload(self):
        flags, warns = backends.translate_payload(
            {"model_path": "org/Repo-GGUF", "gguf_variant": "Q4_K_M", "max_seq_length": 8192,
             "gpu_layers": 99, "n_cpu_moe": 12, "cache_type_kv": "q8_0", "n_parallel": 1,
             "disable_vision": True, "llama_extra_args": ["-t", "8"]},
            caps={"--n-cpu-moe", "--no-mmproj", "--spec-type"},
        )
        self.assertEqual(flags[:2], ["-hf", "org/Repo-GGUF:Q4_K_M"])
        for pair in (["-c", "8192"], ["-ngl", "99"], ["--n-cpu-moe", "12"], ["-ctk", "q8_0"], ["-ctv", "q8_0"], ["-t", "8"]):
            i = flags.index(pair[0])
            self.assertEqual(flags[i:i + 2], pair)
        self.assertIn("--no-mmproj", flags)
        self.assertEqual(warns, [])

    def test_local_file_uses_dash_m(self):
        here = os.path.abspath(__file__)
        flags, _ = backends.translate_payload({"model_path": here, "gguf_variant": "Q8_0"})
        self.assertEqual(flags[:2], ["-m", here])

    def test_mtp_dropped_ngram_mapped(self):
        flags, warns = backends.translate_payload(
            {"model_path": "o/r", "speculative_type": "mtp+ngram", "spec_draft_n_max": 3}, caps={"--spec-type"})
        self.assertIn("--spec-type", flags)
        self.assertEqual(flags[flags.index("--spec-type") + 1], "ngram-mod")
        self.assertTrue(any("MTP" in w for w in warns))
        flags, _ = backends.translate_payload({"model_path": "o/r", "speculative_type": "none"})
        self.assertNotIn("--spec-type", flags)

    def test_unsupported_flags_warn(self):
        flags, warns = backends.translate_payload({"model_path": "o/r", "n_cpu_moe": 4}, caps={"--port"})
        self.assertNotIn("--n-cpu-moe", flags)
        self.assertTrue(warns)

    def test_parse_caps(self):
        caps = backends.parse_caps("-ngl, --gpu-layers N\n  --n-cpu-moe N   keep\n--spec-type X")
        self.assertTrue({"--gpu-layers", "--n-cpu-moe", "--spec-type"} <= caps)


class TestProbes(unittest.TestCase):
    def test_nvidia_smi(self):
        self.assertEqual(backends.parse_nvidia_smi("1024\n2048\n"), 3072)
        self.assertIsNone(backends.parse_nvidia_smi("garbage"))

    def test_rocm_smi(self):
        data = json.dumps({"card0": {"VRAM Total Used Memory (B)": str(2 * 1024 * 1024 * 1024)}})
        self.assertEqual(backends.parse_rocm_smi(data), 2048)
        self.assertIsNone(backends.parse_rocm_smi("not json"))

    def test_windows_counter_short_circuits_after_failure(self):
        orig = backends._WIN_COUNTER_UNAVAILABLE
        try:
            backends._WIN_COUNTER_UNAVAILABLE = False
            with mock.patch.object(backends.os, "name", "nt"), \
                 mock.patch.object(backends, "_run_text", return_value=None) as run_text:
                self.assertIsNone(backends._windows_process_vram_mib(1234))
                self.assertTrue(backends._WIN_COUNTER_UNAVAILABLE)
                self.assertIsNone(backends._windows_process_vram_mib(1234))
                self.assertEqual(run_text.call_count, 1)
        finally:
            backends._WIN_COUNTER_UNAVAILABLE = orig


class TestSelection(unittest.TestCase):
    def tearDown(self):
        uc.set_backend(None)

    def test_resolve_precedence(self):
        with mock.patch.dict(os.environ, {"BENCH_BACKEND": "llamacpp"}):
            self.assertEqual(backends.resolve_backend_name({"backend": "unsloth"}), "llamacpp")
            self.assertEqual(backends.resolve_backend_name({}, "unsloth"), "unsloth")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BENCH_BACKEND", None)
            self.assertEqual(backends.resolve_backend_name({}), "unsloth")
            self.assertEqual(backends.resolve_backend_name({"backend": "llama.cpp"}), "llamacpp")
        with self.assertRaises(ValueError):
            backends.resolve_backend_name({}, "bogus")

    def test_configure_llamacpp_sets_url_and_hook(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            cfg = {"base_url": "http://x/v1", "api_key": "", "llamacpp": {"port": 9123}}
            self.assertEqual(backends.configure(cfg, "llamacpp"), "llamacpp")
            self.assertEqual(cfg["base_url"], "http://127.0.0.1:9123/v1")
            self.assertIs(uc._BACKEND, backends.active())
            self.assertEqual(uc.get_status(cfg["base_url"], "k"), {"status": "stopped"})
            backends.configure(cfg, "unsloth")
            self.assertIsNone(uc._BACKEND)


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = {"/health": {"status": "ok"},
                "/props": {"default_generation_settings": {"n_ctx": 4096}}}.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


class TestAttachMode(unittest.TestCase):
    def test_attach_status_from_fake_server(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            be = backends.LlamaCppBackend({"manage": False, "port": srv.server_port})
            st = be.load({"model_path": "ignored"})
            self.assertEqual(st["status"], "ready")
            self.assertEqual(st["max_seq_length"], 4096)
            meta = uc.extract_status_meta(st)
            self.assertEqual(meta["max_seq_length"], 4096)
        finally:
            srv.shutdown()

    def test_attach_unreachable_raises(self):
        be = backends.LlamaCppBackend({"manage": False, "port": 1})
        with self.assertRaises(RuntimeError):
            be.load({})

    def test_managed_missing_binary_raises(self):
        be = backends.LlamaCppBackend({"bin": "definitely-not-a-real-binary-xyz"})
        be._caps = set()
        with self.assertRaises(RuntimeError):
            be.load({"model_path": "o/r"})

    def test_extract_status_meta_vulkan_resident_mib(self):
        self.assertEqual(
            uc.extract_status_meta({"resident_mib": 3494, "resident_vulkan_mib": {"0": 11150}})["resident_mib"],
            11150,
        )
        self.assertEqual(
            uc.extract_status_meta({"resident_mib": 11203, "resident_vulkan_mib": None})["resident_mib"],
            11203,
        )
        self.assertEqual(
            uc.extract_status_meta({"resident_mib": None, "resident_vulkan_mib": {"0": 6000, "1": 5000}})[
                "resident_mib"
            ],
            11000,
        )


if __name__ == "__main__":
    unittest.main()
