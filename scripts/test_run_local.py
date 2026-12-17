"""Offline unit tests for run_local.py and shared boost.py behavior."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_local  # noqa: E402

BOOST_PATH = Path.home() / ".agents" / "skills" / "local-llm-boost" / "scripts" / "boost.py"


def load_boost_module():
    spec = importlib.util.spec_from_file_location("boost_mod", BOOST_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestPresetDriftAndValidation(unittest.TestCase):
    def test_preset_matches_exact_status(self):
        preset = {
            "model_path": "unsloth/Inkling-2-Mini-GGUF",
            "gguf_variant": "UD-IQ3_XXS",
            "max_seq_length": 32768,
            "cache_type_kv": "q4_0",
            "gpu_layers": 25,
            "n_cpu_moe": 0,
            "speculative_type": "ngram",
        }
        status = {
            "load_in_flight": False,
            "active_model": "unsloth/Inkling-2-Mini-GGUF",
            "gguf_variant": "UD-IQ3_XXS",
            "context_length": 32768,
            "effective_cache_type_kv": "q4_0",
            "gpu_layers": 25,
            "n_cpu_moe": 0,
            "speculative_type": "ngram",
        }
        self.assertTrue(run_local.preset_matches_status(preset, status))

    def test_preset_detects_kv_spec_and_moe_drift(self):
        preset = {
            "model_path": "unsloth/Inkling-2-Mini-GGUF",
            "gguf_variant": "UD-IQ3_XXS",
            "max_seq_length": 32768,
            "cache_type_kv": "q4_0",
            "gpu_layers": 25,
            "n_cpu_moe": 0,
            "speculative_type": "ngram",
        }
        base = {
            "load_in_flight": False,
            "active_model": "unsloth/Inkling-2-Mini-GGUF",
            "gguf_variant": "UD-IQ3_XXS",
            "context_length": 32768,
            "effective_cache_type_kv": "q4_0",
            "gpu_layers": 25,
            "n_cpu_moe": 0,
            "speculative_type": "ngram",
        }
        for key, bad_val in [
            ("effective_cache_type_kv", "q8_0"),
            ("speculative_type", "dspark"),
            ("context_length", 65536),
            ("n_cpu_moe", 4),
        ]:
            drifted = dict(base, **{key: bad_val})
            self.assertFalse(run_local.preset_matches_status(preset, drifted), f"Missed drift in {key}")

    def test_validate_reasoning_effort_fallback(self):
        qwen_status = {"reasoning_effort_levels": ["low", "high", "xhigh"]}
        self.assertEqual(run_local.validate_reasoning_effort("low", qwen_status), "low")
        self.assertEqual(run_local.validate_reasoning_effort("medium", qwen_status), "low")
        self.assertEqual(run_local.validate_reasoning_effort("max", qwen_status), "high")


class TestFileToolsAndSyntax(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_edit_preserves_lf_and_crlf(self):
        lf_file = self.cwd / "lf.py"
        lf_file.write_bytes(b"def f():\n    return 1\n")
        res = run_local.tool_edit_file(self.cwd, {"path": "lf.py", "target": "return 1", "replacement": "return 2"})
        self.assertEqual(res, "Edited lf.py")
        self.assertEqual(lf_file.read_bytes(), b"def f():\n    return 2\n")

        crlf_file = self.cwd / "crlf.py"
        crlf_file.write_bytes(b"def g():\r\n    return 1\r\n")
        res2 = run_local.tool_edit_file(self.cwd, {"path": "crlf.py", "target": "return 1", "replacement": "return 3"})
        self.assertEqual(res2, "Edited crlf.py")
        self.assertEqual(crlf_file.read_bytes(), b"def g():\r\n    return 3\r\n")

    def test_edit_tier2_trailing_whitespace_and_tier3_hint(self):
        f = self.cwd / "app.py"
        f.write_bytes(b"def alpha():   \n    x = 10  \n    return x\n")
        res = run_local.tool_edit_file(
            self.cwd,
            {"path": "app.py", "target": "def alpha():\n    x = 10", "replacement": "def alpha():\n    x = 20"},
        )
        self.assertIn("trailing-whitespace normalization", res)
        self.assertIn("x = 20", f.read_text(encoding="utf-8"))

        miss = run_local.tool_edit_file(
            self.cwd,
            {"path": "app.py", "target": "def alpha():\n    x = 999\n    return x", "replacement": "pass"},
        )
        self.assertIn("Closest match around lines", miss)
        self.assertIn("x = 20", miss)

    def test_syntax_check_on_write_and_edit(self):
        res_py = run_local.tool_write_file(self.cwd, {"path": "bad.py", "content": "def broken(\n    pass\n"})
        self.assertIn("SYNTAX ERROR", res_py)
        res_json = run_local.tool_write_file(self.cwd, {"path": "bad.json", "content": '{"a": 1,}'})
        self.assertIn("JSON SYNTAX ERROR", res_json)

    def test_grep_search_filters_and_skips_binary(self):
        (self.cwd / "a.py").write_text("hello world\ndef target_fn():\n    pass\n", encoding="utf-8")
        (self.cwd / "b.txt").write_text("def target_fn():\n", encoding="utf-8")
        (self.cwd / ".git").mkdir()
        (self.cwd / ".git" / "ignored.py").write_text("target_fn\n", encoding="utf-8")
        (self.cwd / "bin.dat").write_bytes(b"\x00\x01target_fn\x00")

        out = run_local.tool_grep_search(self.cwd, {"pattern": "target_fn", "glob": "*.py"})
        self.assertEqual(out, "a.py:2: def target_fn():")

        out_rx = run_local.tool_grep_search(self.cwd, {"pattern": r"def\s+target_\w+", "regex": True})
        self.assertIn("a.py:2:", out_rx)
        self.assertIn("b.txt:1:", out_rx)
        self.assertNotIn("ignored.py", out_rx)
        self.assertNotIn("bin.dat", out_rx)

        # Verify dash-prefixed literal patterns work with ripgrep and Python fallback
        (self.cwd / "flags.py").write_text("arg = '--verify-cmd'\n", encoding="utf-8")
        out_rg = run_local.tool_grep_search(self.cwd, {"pattern": "--verify-cmd"})
        self.assertEqual(out_rg, "flags.py:1: arg = '--verify-cmd'")
        with mock.patch.object(run_local, "_find_ripgrep", return_value=None):
            out_py = run_local.tool_grep_search(self.cwd, {"pattern": "--verify-cmd"})
        self.assertEqual(out_py, "flags.py:1: arg = '--verify-cmd'")

    def test_head_tail_truncation_preserves_traceback(self):
        blob = "START_HEADER\n" + ("noise line\n" * 1000) + "Traceback (most recent call last):\nAssertionError: expected 42"
        out = run_local.truncate_head_tail(blob, max_chars=800)
        self.assertIn("START_HEADER", out)
        self.assertIn("AssertionError: expected 42", out)
        self.assertIn("omitted", out)


class TestContextMaskingAndLoopGuard(unittest.TestCase):
    def test_observation_masking_keeps_prefix_and_recent_pairs(self):
        big = "x" * 1000
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "plan"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "long thought",
                "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": big},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": big},
            {"role": "assistant", "content": "recent1"},
            {"role": "user", "content": "recent2"},
            {"role": "assistant", "content": "recent3"},
            {"role": "user", "content": "recent4"},
        ]
        compacted, count = run_local.compact_messages_observation_masking(msgs, keep_recent=4, min_tool_chars=400)
        self.assertEqual(count, 2)
        self.assertNotIn("reasoning_content", compacted[2])
        self.assertTrue(compacted[3]["content"].startswith("[masked earlier output from read_file(a.py)"))
        self.assertEqual(compacted[-1]["content"], "recent4")

    def test_loop_guard_blocks_repeated_failed_call_and_warns_on_cmd_repeat(self):
        g = run_local.LoopGuard()
        args = '{"path": "x.py", "target": "nope", "replacement": "y"}'
        self.assertIsNone(g.check_before("edit_file", args))
        g.record_after("edit_file", args, "Error: target text not found in x.py.")
        blocked = g.check_before("edit_file", args)
        self.assertIsNotNone(blocked)
        self.assertIn("loop breaker", blocked)

        cmd_args = '{"command": "pytest"}'
        r1 = g.record_after("run_command", cmd_args, "Exit code: 1\nFAIL test_a")
        self.assertNotIn("Loop warning", r1)
        r2 = g.record_after("run_command", cmd_args, "Exit code: 1\nFAIL test_a")
        self.assertIn("Loop warning", r2)


class TestVerifyGateProseNudgeAndGit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_cmd_gate_rejects_then_accepts(self):
        marker = self.cwd / "ok.txt"
        responses = [
            # Turn 1: prose-only stall -> should be nudged, not exit 0
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Thinking..."}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            # Turn 2: calls done(completed) prematurely while ok.txt does not exist -> gate rejects!
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "t1", "function": {"name": "done", "arguments": '{"status": "completed", "summary": "premature"}'}}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 20},
            },
            # Turn 3: writes ok.txt
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "t2", "function": {"name": "write_file", "arguments": '{"path": "ok.txt", "content": "yes"}'}}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 20},
            },
            # Turn 4: calls done(completed) again -> gate passes!
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "t3", "function": {"name": "done", "arguments": '{"status": "completed", "summary": "verified"}'}}],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 220, "completion_tokens": 20},
            },
        ]
        call_iter = iter(responses)

        def fake_api(base_url, api_key, endpoint, payload=None, timeout=300):
            if endpoint == "/api/inference/status":
                return {"context_length": 32768, "reasoning_effort_levels": ["low", "medium"]}
            if endpoint == "/models":
                return {"data": [{"id": "mock-model", "loaded": True}]}
            return next(call_iter)

        verify_cmd = "python -c \"import pathlib, sys; sys.exit(0 if pathlib.Path('ok.txt').is_file() else 1)\""
        events_log = self.cwd / "run-events.jsonl"
        with mock.patch.object(run_local, "api_request", side_effect=fake_api), mock.patch.object(
            run_local, "LOCAL_USAGE_LOG_PATH", self.cwd / "local_usage.jsonl"
        ), mock.patch.object(
            run_local, "RUN_EVENTS_PATH", events_log
        ):
            rc = run_local.main(
                [
                    "--prompt", "create ok.txt",
                    "--cwd", str(self.cwd),
                    "--verify-cmd", verify_cmd,
                    "--no-git-checkpoint",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(marker.is_file())
        ev_types = [json.loads(ln)["event"] for ln in events_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertIn("run_start", ev_types)
        self.assertIn("tool", ev_types)
        self.assertIn("verify", ev_types)
        self.assertIn("run_end", ev_types)

    def test_git_checkpoint_does_not_dirty_stash_list(self):
        subprocess.run(["git", "init"], cwd=str(self.cwd), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(self.cwd), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(self.cwd), check=True, capture_output=True)
        (self.cwd / "a.txt").write_text("v1\n", encoding="utf-8")
        subprocess.run(["git", "add", "a.txt"], cwd=str(self.cwd), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(self.cwd), check=True, capture_output=True)
        (self.cwd / "a.txt").write_text("v2\n", encoding="utf-8")

        chk = run_local.create_git_checkpoint(self.cwd)
        self.assertIsNotNone(chk)
        self.assertEqual(chk[1], "stash-tree")
        stash_list = subprocess.run(["git", "stash", "list"], cwd=str(self.cwd), capture_output=True, text=True).stdout.strip()
        self.assertEqual(stash_list, "")


class TestBoostUnification(unittest.TestCase):
    def test_boost_loads_shared_config_and_prefers_loaded_model(self):
        if not BOOST_PATH.is_file():
            self.skipTest("boost.py not installed")
        boost = load_boost_module()
        self.assertIn("127.0.0.1:8888", boost.DEFAULT_BASE_URL)
        models_resp = {
            "data": [
                {"id": "unloaded-first", "loaded": False},
                {"id": "loaded-second", "loaded": True},
            ]
        }
        with mock.patch.object(boost, "api_request", return_value=models_resp):
            chosen = boost.resolve_model("http://127.0.0.1:8888/v1", "k", None, 10)
        self.assertEqual(chosen, "loaded-second")


class TestHeadlessAutoStart(unittest.TestCase):
    def test_ensure_server_running_already_up(self):
        with mock.patch.object(run_local, "is_server_reachable", return_value=True), mock.patch.object(
            subprocess, "Popen"
        ) as popen_mock:
            started = run_local.ensure_server_running("http://127.0.0.1:8888/v1", "k", {})
        self.assertFalse(started)
        popen_mock.assert_not_called()

    def test_ensure_server_running_disabled(self):
        with mock.patch.object(run_local, "is_server_reachable", return_value=False), mock.patch.object(
            subprocess, "Popen"
        ) as popen_mock:
            with self.assertRaises(RuntimeError):
                run_local.ensure_server_running("http://127.0.0.1:8888/v1", "k", {}, auto_start=False)
        popen_mock.assert_not_called()

    def test_ensure_server_running_refuses_remote(self):
        with mock.patch.object(run_local, "is_server_reachable", return_value=False), mock.patch.object(
            subprocess, "Popen"
        ) as popen_mock:
            with self.assertRaises(RuntimeError):
                run_local.ensure_server_running("http://10.0.0.5:8888/v1", "k", {}, auto_start=True)
        popen_mock.assert_not_called()

    def test_ensure_server_running_spawns_headless(self):
        fake_proc = mock.MagicMock(pid=1234, returncode=None)
        fake_proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "unsloth-headless.log"
            with mock.patch.object(run_local, "HEADLESS_LOG_PATH", log_path), mock.patch.object(
                run_local, "find_unsloth_bin", return_value="/fake/unsloth.exe"
            ), mock.patch.object(
                run_local, "is_server_reachable", side_effect=[False, False, True]
            ), mock.patch.object(
                subprocess, "Popen", return_value=fake_proc
            ) as popen_mock, mock.patch.object(
                run_local.time, "sleep"
            ):
                started = run_local.ensure_server_running(
                    "http://127.0.0.1:8888/v1", "k", {"startup_timeout": 10}, auto_start=True
                )
        self.assertTrue(started)
        popen_mock.assert_called_once()
        cmd = popen_mock.call_args[0][0]
        self.assertEqual(cmd, ["/fake/unsloth.exe", "studio", "--api-only", "-H", "127.0.0.1", "-p", "8888"])

    def test_ensure_server_running_early_exit(self):
        fake_proc = mock.MagicMock(pid=1234, returncode=1)
        fake_proc.poll.return_value = 1
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "unsloth-headless.log"
            log_path.write_text("boom", encoding="utf-8")
            with mock.patch.object(run_local, "HEADLESS_LOG_PATH", log_path), mock.patch.object(
                run_local, "find_unsloth_bin", return_value="/fake/unsloth.exe"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=False
            ), mock.patch.object(
                subprocess, "Popen", return_value=fake_proc
            ), mock.patch.object(
                run_local.time, "sleep"
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    run_local.ensure_server_running(
                        "http://127.0.0.1:8888/v1", "k", {"startup_timeout": 10}, auto_start=True
                    )
        self.assertIn("code 1", str(ctx.exception))

    def test_watchdog_stops_server_when_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local.time, "sleep"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=True
            ), mock.patch.object(
                run_local, "read_last_activity", return_value=run_local.time.time() - 700
            ), mock.patch.object(
                run_local, "fetch_inference_status", return_value={"load_in_flight": False}
            ), mock.patch.object(
                run_local, "stop_headless_server", return_value=0
            ) as stop_mock:
                rc = run_local.run_watchdog(
                    "http://127.0.0.1:8888/v1",
                    "k",
                    {"idle_timeout_sec": 600, "idle_action": "stop"},
                    poll_interval=0.01,
                )
        self.assertEqual(rc, 0)
        stop_mock.assert_called_once()

    def test_watchdog_unloads_when_action_unload(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local.time, "sleep"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=True
            ), mock.patch.object(
                run_local, "read_last_activity", return_value=run_local.time.time() - 700
            ), mock.patch.object(
                run_local, "fetch_inference_status", return_value={"load_in_flight": False}
            ), mock.patch.object(
                run_local, "api_request", return_value={"ok": True}
            ) as api_mock:
                rc = run_local.run_watchdog(
                    "http://127.0.0.1:8888/v1",
                    "k",
                    {"idle_timeout_sec": 600, "idle_action": "unload"},
                    poll_interval=0.01,
                )
        self.assertEqual(rc, 0)
        api_mock.assert_called_once()
        self.assertEqual(api_mock.call_args[0][2], "/api/inference/unload")

    def test_watchdog_exits_when_server_already_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local.time, "sleep"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=False
            ), mock.patch.object(
                run_local, "stop_headless_server"
            ) as stop_mock:
                rc = run_local.run_watchdog(
                    "http://127.0.0.1:8888/v1",
                    "k",
                    {"idle_timeout_sec": 600, "idle_action": "stop"},
                    poll_interval=0.01,
                )
        self.assertEqual(rc, 0)
        stop_mock.assert_not_called()

    def test_ensure_watchdog_skips_when_already_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            pid_path.write_text("99999\n", encoding="utf-8")
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local, "is_pid_alive", return_value=True
            ), mock.patch.object(
                subprocess, "Popen"
            ) as popen_mock:
                started = run_local.ensure_watchdog_running(
                    "http://127.0.0.1:8888/v1", "k", {"idle_timeout_sec": 600}
                )
        self.assertFalse(started)
        popen_mock.assert_not_called()

    def test_watchdog_prevents_sleep_and_releases_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local.time, "sleep"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=True
            ), mock.patch.object(
                run_local, "read_last_activity", return_value=run_local.time.time() - 700
            ), mock.patch.object(
                run_local, "fetch_inference_status", return_value={"load_in_flight": False}
            ), mock.patch.object(
                run_local, "stop_headless_server", return_value=0
            ), mock.patch.object(
                run_local, "set_prevent_sleep", return_value=True
            ) as sleep_mock:
                rc = run_local.run_watchdog(
                    "http://127.0.0.1:8888/v1",
                    "k",
                    {"idle_timeout_sec": 600, "idle_action": "stop", "prevent_sleep": True},
                    poll_interval=0.01,
                )
        self.assertEqual(rc, 0)
        self.assertEqual(sleep_mock.call_args_list[0], mock.call(True))
        self.assertEqual(sleep_mock.call_args_list[-1], mock.call(False))

    def test_watchdog_respects_prevent_sleep_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "watchdog.pid"
            with mock.patch.object(run_local, "WATCHDOG_PID_PATH", pid_path), mock.patch.object(
                run_local.time, "sleep"
            ), mock.patch.object(
                run_local, "is_server_reachable", return_value=False
            ), mock.patch.object(
                run_local, "set_prevent_sleep", return_value=True
            ) as sleep_mock:
                rc = run_local.run_watchdog(
                    "http://127.0.0.1:8888/v1",
                    "k",
                    {"idle_timeout_sec": 600, "idle_action": "stop", "prevent_sleep": False},
                    poll_interval=0.01,
                )
        self.assertEqual(rc, 0)
        sleep_mock.assert_not_called()

    def test_spawn_detached_falls_back_when_breakaway_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "headless.log"
            fake_proc = mock.MagicMock()
            with mock.patch.object(run_local.os, "name", "nt"), mock.patch.object(
                run_local.subprocess, "Popen", side_effect=[PermissionError(13, "denied"), fake_proc]
            ) as popen_mock:
                proc = run_local._spawn_detached(["unsloth", "studio"], log_path)
            self.assertIs(proc, fake_proc)
            self.assertEqual(popen_mock.call_count, 2)
            first_flags = popen_mock.call_args_list[0].kwargs["creationflags"]
            second_flags = popen_mock.call_args_list[1].kwargs["creationflags"]
            breakaway = getattr(run_local.subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
            self.assertTrue(first_flags & breakaway)
            self.assertFalse(second_flags & breakaway)

    def test_strata_backend_probes_models_and_never_autostarts(self):
        with mock.patch.object(run_local, "STRATA", True), mock.patch.object(
            run_local, "LLAMACPP", False
        ), mock.patch.object(run_local, "OPENAI_COMPAT", False):
            api_mock = mock.Mock(return_value={"data": []})
            with mock.patch.object(run_local, "api_request", api_mock):
                reachable = run_local.is_server_reachable("http://127.0.0.1:8089/v1", "strata")
        self.assertTrue(reachable)
        api_mock.assert_called_once()
        self.assertEqual(api_mock.call_args[0][2], "/models")
        self.assertNotEqual(api_mock.call_args[0][2], "/api/inference/status")

        with mock.patch.object(run_local, "STRATA", True), mock.patch.object(
            run_local, "LLAMACPP", False
        ), mock.patch.object(run_local, "OPENAI_COMPAT", False), mock.patch.object(
            run_local, "is_server_reachable", return_value=False
        ), mock.patch.object(run_local, "_spawn_detached") as spawn_mock:
            with self.assertRaises(RuntimeError) as ctx:
                run_local.ensure_server_running("http://127.0.0.1:8089/v1", "strata", {}, auto_start=True)
        self.assertIn("Strata", str(ctx.exception))
        spawn_mock.assert_not_called()


class TestRepoMapAstGrepAndRuff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_repo_map_python_and_ts(self):
        (self.cwd / "app.py").write_text(
            "class Service:\n    def run(self, x):\n        return x\n\ndef helper(a, b):\n    return a + b\n",
            encoding="utf-8",
        )
        (self.cwd / "ui.ts").write_text(
            "export interface Item { id: string }\nexport function renderItem(id: string) { return id; }\n",
            encoding="utf-8",
        )
        cache_dir = self.cwd / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "ignored.py").write_text("def should_skip():\n    pass\n", encoding="utf-8")

        out = run_local.tool_repo_map(self.cwd, {})
        self.assertIn("app.py", out)
        self.assertIn("L1: class Service", out)
        self.assertIn("L2: def run(self, x)", out)
        self.assertIn("L5: def helper(a, b)", out)
        self.assertIn("ui.ts", out)
        self.assertIn("interface Item", out)
        self.assertIn("function renderItem", out)
        self.assertNotIn("should_skip", out)

    def test_ast_grep_search_and_rewrite(self):
        if not run_local._find_ast_grep():
            self.skipTest("ast-grep not installed")
        target = self.cwd / "mod.py"
        target.write_text("def foo(x):\n    return x + 1\n", encoding="utf-8")

        search_out = run_local.tool_ast_grep(
            self.cwd, {"pattern": "return $X + 1", "lang": "python"}
        )
        self.assertIn("mod.py", search_out)
        self.assertIn("return x + 1", search_out)

        dry_out = run_local.tool_ast_grep(
            self.cwd, {"pattern": "return $X + 1", "rewrite": "return $X + 2", "lang": "python"}
        )
        self.assertNotIn("Error:", dry_out)
        self.assertIn("return x + 1", target.read_text(encoding="utf-8"))

        apply_out = run_local.tool_ast_grep(
            self.cwd,
            {"pattern": "return $X + 1", "rewrite": "return $X + 2", "lang": "python", "apply": True},
        )
        self.assertIn("Applied ast-grep rewrite", apply_out)
        self.assertIn("return x + 2", target.read_text(encoding="utf-8"))

    def test_ruff_lint_warning_on_undefined_name(self):
        if not run_local._find_ruff():
            self.skipTest("ruff not installed")
        bad = run_local.tool_write_file(
            self.cwd, {"path": "bad.py", "content": "def f():\n    return missing_var\n"}
        )
        self.assertIn("RUFF LINT WARNING", bad)
        self.assertIn("F821", bad)

        good = run_local.tool_write_file(
            self.cwd, {"path": "good.py", "content": "def f(x):\n    return x\n"}
        )
        self.assertNotIn("RUFF", good)

    def test_record_local_usage_writes_jsonl(self):
        log_path = self.cwd / "local_usage.jsonl"
        run_local.record_local_usage(
            "unsloth/Inkling-2-Mini-GGUF",
            {
                "prompt_tokens": 1200,
                "completion_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 900},
            },
            source="run_local",
            log_path=log_path,
        )
        lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["model"], "unsloth/Inkling-2-Mini-GGUF")
        self.assertEqual(lines[0]["input_tokens"], 300)
        self.assertEqual(lines[0]["cache_read_tokens"], 900)
        self.assertEqual(lines[0]["output_tokens"], 150)
        self.assertEqual(lines[0]["source"], "run_local")

    def test_lessons_load_merge_dedup_and_cap(self):
        global_lessons = self.cwd / "global_lessons.md"
        work_dir = self.cwd / "work"
        work_dir.mkdir()
        local_lessons = work_dir / "lessons.md"

        global_lessons.write_text(
            "# Header\n- Rule one\n- Rule TWO\n",
            encoding="utf-8",
        )
        local_lessons.write_text(
            "# Local\n- rule two\n- Rule three\n",
            encoding="utf-8",
        )
        merged = run_local.load_lessons(work_dir, global_path=global_lessons, max_lines=2)
        self.assertEqual(merged, ["- Rule TWO", "- Rule three"])

        prompt = run_local.build_system_prompt(work_dir, use_lessons=True, global_path=global_lessons)
        self.assertIn("Lessons from prior runs:", prompt)
        self.assertIn("- Rule three", prompt)

        no_lessons_prompt = run_local.build_system_prompt(work_dir, use_lessons=False, global_path=global_lessons)
        self.assertEqual(no_lessons_prompt, run_local.SYSTEM_PROMPT)

    def test_append_lesson_dedup_and_cap(self):
        target = self.cwd / "lessons.md"
        self.assertTrue(run_local.append_lesson("First rule", path=target, max_lines=2))
        self.assertFalse(run_local.append_lesson("first rule", path=target, max_lines=2))
        self.assertTrue(run_local.append_lesson("- Second rule", path=target, max_lines=2))
        self.assertTrue(run_local.append_lesson("Third rule", path=target, max_lines=2))
        bullets = run_local._parse_lesson_bullets(target)
        self.assertEqual(bullets, ["- Second rule", "- Third rule"])

    def test_api_request_omits_auth_when_key_empty_or_none(self):
        captured = []

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(req, timeout=300):
            captured.append(dict(req.header_items()))
            return _Resp()

        with mock.patch.object(run_local.urllib.request, "urlopen", side_effect=fake_urlopen):
            for key in ("", "none", "NONE"):
                run_local.api_request("http://127.0.0.1:8888/v1", key, "/models")
                self.assertNotIn("Authorization", captured[-1])
            run_local.api_request("http://127.0.0.1:8888/v1", "sk-secret", "/models")
            self.assertEqual(captured[-1].get("Authorization"), "Bearer sk-secret")


if __name__ == "__main__":
    unittest.main()
