"""Unit tests for early stop, role split, realworld plan tasks, and review leaderboard column."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bench
import realworld as rw
import suite


class TestEarlyStop(unittest.TestCase):
    def _sample(self, task: str, passed: int, total: int = 10, outcome: str = "tests_failed"):
        return {
            "task": task,
            "passed": passed,
            "total": total,
            "outcome": outcome,
            "truncated": False,
        }

    def test_respects_min_samples_and_all_tasks_covered(self):
        # 7 samples (< 8) -> None
        samples = [self._sample(f"t{i % 3}", 0) for i in range(7)]
        self.assertIsNone(bench.early_stop_check(samples, n_tasks=3, min_samples=8, stop_below=0.5))

        # 8 samples but only 2 of 3 tasks covered -> None
        samples = [self._sample(f"t{i % 2}", 0) for i in range(8)]
        self.assertIsNone(bench.early_stop_check(samples, n_tasks=3, min_samples=8, stop_below=0.5))

        # 8 samples, all 3 tasks covered, 0% score -> triggers
        samples = [self._sample(f"t{i % 3}", 0) for i in range(8)]
        res = bench.early_stop_check(samples, n_tasks=3, min_samples=8, stop_below=0.5)
        self.assertIsNotNone(res)
        self.assertEqual(res["n"], 8)
        self.assertEqual(res["score"], 0.0)

    def test_ignores_infra_errors(self):
        samples = [self._sample(f"t{i % 2}", 0, outcome="infra_error") for i in range(10)]
        self.assertIsNone(bench.early_stop_check(samples, n_tasks=2, min_samples=8, stop_below=0.5))

        # 6 real + 4 infra -> still < 8 real
        mixed = [self._sample(f"t{i % 2}", 0) for i in range(6)] + [
            self._sample(f"t{i % 2}", 0, outcome="infra_timeout") for i in range(4)
        ]
        self.assertIsNone(bench.early_stop_check(mixed, n_tasks=2, min_samples=8, stop_below=0.5))

    def test_cmd_run_early_stop_and_disable_flag(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "results"
            args = bench.build_parser().parse_args([
                "run", "--tag", "fail_bot", "--tasks", "intervalmap,semver",
                "--repeats", "6", "--min-samples", "8", "--stop-below", "0.5",
                "--results-dir", str(rdir),
            ])
            fake_meta = {"model_id": "fake/model", "gguf_variant": "Q4"}
            with (
                mock.patch("bench.uc.get_status", return_value={}),
                mock.patch("bench.uc.extract_status_meta", return_value=fake_meta),
                mock.patch("bench._run_code_sample", return_value={
                    "passed": 0, "total": 10, "decode_tps": 10.0, "prompt_tps": 50.0,
                    "wall_s": 0.1, "tokens": 10, "finish_reason": "stop", "truncated": False,
                    "reasoning_chars": 0, "outcome": "tests_failed", "errors": [],
                }),
            ):
                bench.cmd_run(args, {"base_url": "http://x", "api_key": "k"})
                meta, samples = bench.load_result(rdir / "fail_bot.jsonl")
                self.assertEqual(len(samples), 8)
                self.assertIn("early_stop", meta)

                # With --no-early-stop, all 12 samples run
                args_no = bench.build_parser().parse_args([
                    "run", "--tag", "fail_bot_full", "--tasks", "intervalmap,semver",
                    "--repeats", "6", "--no-early-stop", "--results-dir", str(rdir),
                ])
                bench.cmd_run(args_no, {"base_url": "http://x", "api_key": "k"})
                meta2, samples2 = bench.load_result(rdir / "fail_bot_full.jsonl")
                self.assertEqual(len(samples2), 12)
                self.assertNotIn("early_stop", meta2)


class TestRealworldTasks(unittest.TestCase):
    def test_exec_plan_graders_reference_and_failures(self):
        for variant in ("tint", "undo"):
            with tempfile.TemporaryDirectory() as td:
                ws = Path(td)
                rw.setup_repo(ws)
                rw.apply_reference(ws, variant)
                tests_src, total = rw.HIDDEN[variant]
                g = rw.grade_workspace(ws, tests_src, total)
                self.assertEqual(g["passed"], total, (variant, g["errors"]))

                # Garbage / untouched repo fails
                rw.setup_repo(ws)
                g_bad = rw.grade_workspace(ws, tests_src, total)
                self.assertLess(g_bad["passed"], total)

    def test_exec_plan_gotcha_and_duplicate_checks(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            rw.setup_repo(ws)
            rw.apply_reference(ws, "tint")
            # Violate reserved `type` gotcha
            p = ws / "model.py"
            p.write_text(p.read_text(encoding="utf-8") + "\ndef helper(type):\n  return type\n", encoding="utf-8")
            tests_src, total = rw.HIDDEN["tint"]
            g = rw.grade_workspace(ws, tests_src, total)
            self.assertLess(g["passed"], total)
            self.assertTrue(any("type_name" in e for e in g["errors"]))

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            rw.setup_repo(ws)
            rw.apply_reference(ws, "undo")
            # Violate "do NOT re-add" in history.py
            hp = ws / "history.py"
            hp.write_text(hp.read_text(encoding="utf-8") + "\n  def undo(self):\n    return False\n", encoding="utf-8")
            tests_src, total = rw.HIDDEN["undo"]
            g = rw.grade_workspace(ws, tests_src, total)
            self.assertLess(g["passed"], total)

    def test_make_plan_checks(self):
        good_plan = """\
# Step 1: Locked pieces

## Target files (3)
1. `model.py`
2. `scenario.py`
3. `tests/run_tests.py`

## Gotchas
- 2-space indentation in all files.
- Never name anything `type`.

## Already Done / do NOT re-add
- `Scenario.remove_piece` and `Scenario.move_piece` already exist; modify them in place.

## Edits
1. Update `TerrainPiece.to_dict` and `TerrainPiece.from_dict` in `model.py`.
2. Update `move_piece` and `remove_piece` and add `set_locked` in `scenario.py`.
3. Add tests in `tests/run_tests.py`.
"""
        score, errs = rw.check_plan(good_plan)
        self.assertEqual(score, 5, errs)

        bad_score, bad_errs = rw.check_plan("just do it")
        self.assertEqual(bad_score, 0)
        self.assertTrue(bad_errs)


class TestRolesAndLeaderboard(unittest.TestCase):
    def test_role_split_tasks_and_models(self):
        r1 = [t.name for t in suite.tasks_for_role(1)]
        r2 = [t.name for t in suite.tasks_for_role(2)]
        self.assertIn("make_plan_agent", r1)
        self.assertNotIn("make_plan_agent", r2)
        self.assertIn("exec_plan_agent", r1)
        self.assertIn("exec_plan_agent", r2)

    def test_leaderboard_roles_and_plan_quality(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "results"
            revdir = root / "reviews"
            rdir.mkdir()
            revdir.mkdir()
            for tag, role in (("m1", 1), ("m2", 2)):
                meta = {
                    "type": "meta",
                    "tag": tag,
                    "suite_version": suite.SUITE_VERSION,
                    "model_id": f"org/{tag}",
                    "model_meta": {"gguf_variant": "Q4", "resident_mib": 5000},
                    "role": role,
                }
                samp = {
                    "type": "sample",
                    "task": "intervalmap",
                    "idx": 0,
                    "seed": 1000,
                    "passed": 10,
                    "total": 10,
                    "decode_tps": 40.0,
                    "prompt_tps": 200.0,
                    "wall_s": 1.0,
                    "tokens": 100,
                    "truncated": False,
                    "reasoning_chars": 0,
                    "outcome": "ok",
                }
                (rdir / f"{tag}.jsonl").write_text(
                    json.dumps(meta) + "\n" + json.dumps(samp) + "\n", encoding="utf-8"
                )
            (revdir / "m1.json").write_text(json.dumps({"plan_quality": 4.5}), encoding="utf-8")
            md = bench.format_leaderboard(rdir, reviews_dir=revdir)
            self.assertIn("### Role 1:", md)
            self.assertIn("### Role 2:", md)
            self.assertIn("Plan quality (0-5)", md)
            self.assertIn("| 4.5 |", md)


if __name__ == "__main__":
    unittest.main()
