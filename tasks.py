"""Self-contained 3-task coding and agentic benchmark suite + Windows-safe graders."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

WINDOWS_RESERVED = ("nul", "NUL", "con", "CON", "prn", "PRN", "aux", "AUX")


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree, tolerating Windows reserved names or read-only files."""
    if not path.exists():
        return

    def _onerror(_func, p, _exc_info):
        try:
            os.chmod(p, 0o700)
            _func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)


def safe_copytree(src: Path, dst: Path) -> None:
    """Copy a directory tree while ignoring Windows reserved filenames like `nul`."""
    safe_rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*WINDOWS_RESERVED))


def run_unittest_code(
    solution_code: str,
    test_code: str,
    workdir: Path,
    expected_total: int,
) -> tuple[int, int, list[str]]:
    """Write `solution.py` + `test_eval.py` and run unittest in an isolated subprocess."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "solution.py").write_text(solution_code, encoding="utf-8")
    (workdir / "test_eval.py").write_text(test_code, encoding="utf-8")
    runner = textwrap.dedent(
        f"""
        import json, sys, unittest
        sys.path.insert(0, ".")
        loader = unittest.TestLoader()
        try:
            suite = loader.loadTestsFromName("test_eval")
        except Exception as e:
            print(json.dumps({{"passed": 0, "total": {expected_total}, "errors": [f"ImportError: {{e}}"]}}))
            raise SystemExit(0)
        res = unittest.TestResult()
        suite.run(res)
        total = res.testsRun
        errs = [f"{{t}}: {{tb.splitlines()[-1]}}" for t, tb in (res.failures + res.errors)]
        if total == 0 or (total == 1 and res.errors and "_FailedTest" in str(res.errors[0][0])):
            print(json.dumps({{"passed": 0, "total": {expected_total}, "errors": errs or ["No tests loaded"]}}))
            raise SystemExit(0)
        # subTest failures can outnumber testsRun; never report a negative pass count.
        passed = max(0, total - len(res.failures) - len(res.errors))
        print(json.dumps({{"passed": passed, "total": total, "errors": errs}}))
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return 0, expected_total, ["Timed out after 30s"]

    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
    if not lines:
        return 0, expected_total, [f"Runner crash: {proc.stderr[-400:]}"]
    out = json.loads(lines[-1])
    return int(out["passed"]), int(out["total"]), list(out["errors"])


# =====================================================================
# TASK 1: Disjoint Coalescing Half-Open IntervalMap (12 tests)
# =====================================================================
TASK1_TOTAL = 13

TASK1_PROMPT = textwrap.dedent(
    """
    Implement a class `IntervalMap` in Python 3 representing a map over integer coordinates using
    disjoint, sorted, coalesced half-open intervals `[start, end) -> value`.

    Required API:
    - `__init__(self)`
    - `set(self, start: int, end: int, value) -> None`:
        Assign `value` to `[start, end)`. If `start >= end`, do nothing.
        Must split or trim any overlapping existing intervals, and MUST coalesce (merge) adjacent
        or overlapping intervals that have equal values (`a == b`), so the internal list is always
        minimal, sorted, and pairwise disjoint.
    - `delete(self, start: int, end: int) -> None`:
        Remove all mappings in `[start, end)`. If `start >= end`, do nothing.
        Overlapping intervals must be trimmed or split cleanly.
    - `get(self, point: int, default=None)`:
        Return the value covering `point` (`start <= point < end`) in `O(log n)` time using binary search,
        or `default` if uncovered.
    - `items(self) -> list[tuple[int, int, object]]`:
        Return a copy of the minimal sorted list of `(start, end, value)` tuples.

    Output only the complete Python module inside a ```python``` block.
    """
).strip()

TASK1_TESTS = textwrap.dedent(
    """
    import random
    import unittest
    from solution import IntervalMap

    class TestIntervalMap(unittest.TestCase):
        def test_01_empty_and_noop(self):
            m = IntervalMap()
            m.set(5, 5, "a")
            m.set(10, 3, "b")
            self.assertEqual(m.items(), [])
            self.assertIsNone(m.get(5))
            self.assertEqual(m.get(5, -1), -1)

        def test_02_basic_half_open_bounds(self):
            m = IntervalMap()
            m.set(0, 10, "x")
            self.assertEqual(m.get(-1), None)
            self.assertEqual(m.get(0), "x")
            self.assertEqual(m.get(9), "x")
            self.assertEqual(m.get(10), None)

        def test_03_adjacent_coalesce_both_sides(self):
            m = IntervalMap()
            m.set(0, 5, 1)
            m.set(10, 15, 1)
            m.set(5, 10, 1)
            self.assertEqual(m.items(), [(0, 15, 1)])

        def test_04_adjacent_different_values_stay_separate(self):
            m = IntervalMap()
            m.set(0, 5, 1)
            m.set(5, 10, 2)
            self.assertEqual(m.items(), [(0, 5, 1), (5, 10, 2)])

        def test_05_split_middle_different_value(self):
            m = IntervalMap()
            m.set(0, 20, "A")
            m.set(5, 15, "B")
            self.assertEqual(m.items(), [(0, 5, "A"), (5, 15, "B"), (15, 20, "A")])

        def test_06_split_middle_same_value_stays_merged(self):
            m = IntervalMap()
            m.set(0, 20, "A")
            m.set(5, 15, "A")
            self.assertEqual(m.items(), [(0, 20, "A")])

        def test_07_overwrite_spanning_multiple(self):
            m = IntervalMap()
            for i in range(0, 20, 4):
                m.set(i, i + 2, i)
            m.set(1, 17, 99)
            self.assertEqual(m.items(), [(0, 1, 0), (1, 17, 99), (17, 18, 16)])

        def test_08_delete_middle_punches_hole(self):
            m = IntervalMap()
            m.set(-10, 10, "v")
            m.delete(-3, 4)
            self.assertEqual(m.items(), [(-10, -3, "v"), (4, 10, "v")])
            self.assertIsNone(m.get(-3))
            self.assertEqual(m.get(4), "v")

        def test_09_delete_noop_and_full_clear(self):
            m = IntervalMap()
            m.set(0, 10, 1)
            m.delete(5, 5)
            m.delete(8, 2)
            self.assertEqual(m.items(), [(0, 10, 1)])
            m.delete(-5, 20)
            self.assertEqual(m.items(), [])

        def test_10_bridge_after_delete_coalesces(self):
            m = IntervalMap()
            m.set(0, 20, 7)
            m.delete(5, 15)
            m.set(5, 15, 7)
            self.assertEqual(m.items(), [(0, 20, 7)])

        def test_11_falsy_values_coalesce_properly(self):
            m = IntervalMap()
            m.set(0, 5, 0)
            m.set(5, 10, 0)
            self.assertEqual(m.items(), [(0, 10, 0)])
            self.assertEqual(m.get(3, "missing"), 0)

        def test_12_random_fuzz_2000_ops(self):
            rng = random.Random(1337)
            m = IntervalMap()
            ref = {}
            vals = [0, 1, 2, "a", "b"]
            for _ in range(2000):
                a = rng.randint(-40, 40)
                b = rng.randint(-40, 40)
                if rng.random() < 0.7:
                    v = rng.choice(vals)
                    m.set(a, b, v)
                    if a < b:
                        for x in range(a, b):
                            ref[x] = v
                else:
                    m.delete(a, b)
                    if a < b:
                        for x in range(a, b):
                            ref.pop(x, None)
            for x in range(-45, 46):
                self.assertEqual(m.get(x, "NONE"), ref.get(x, "NONE"), f"Mismatch at {x}")
            items = m.items()
            for i in range(len(items) - 1):
                s1, e1, v1 = items[i]
                s2, e2, v2 = items[i + 1]
                self.assertLess(s1, e1)
                self.assertLessEqual(e1, s2)
                if e1 == s2:
                    self.assertNotEqual(v1, v2, f"Unmerged adjacent equal intervals: {items[i]} & {items[i+1]}")

        def test_13_scaling_5000_disjoint_inserts_and_lookups(self):
            import time

            m = IntervalMap()
            n = 5000
            t0 = time.perf_counter()
            for i in range(n):
                m.set(i * 2, i * 2 + 1, i)
            insert_s = time.perf_counter() - t0
            self.assertEqual(len(m.items()), n)
            t1 = time.perf_counter()
            for i in range(n):
                self.assertEqual(m.get(i * 2), i)
            get_s = time.perf_counter() - t1
            self.assertLess(get_s, 0.4, f"get() must be O(log n); 5000 lookups took {get_s:.2f}s")
            self.assertLess(insert_s, 3.0, f"5000 disjoint inserts took {insert_s:.2f}s")
    """
).strip()


# =====================================================================
# TASK 2: Multi-Bug Debugging (5 subtle planted bugs, 10 tests)
# =====================================================================
TASK2_TOTAL = 10

BUGGY_CODE = textwrap.dedent(
    """
    import heapq
    from dataclasses import dataclass

    @dataclass
    class TaskRecord:
        task_id: str
        payload: dict
        run_at: float
        max_attempts: int
        base_delay: float
        attempts: int = 0
        status: str = "pending"  # pending | inflight | done | dead | cancelled
        tags: list[str] = None


    class PriorityRetryQueue:
        def __init__(self):
            self._heap: list[tuple[float, int, str]] = []
            self._seq = 0
            self._tasks: dict[str, TaskRecord] = {}

        def enqueue(self, task_id: str, payload: dict, run_at: float, max_attempts: int = 3, base_delay: float = 2.0, tags: list[str] = []):
            if task_id in self._tasks and self._tasks[task_id].status not in ("done", "dead", "cancelled"):
                raise ValueError(f"Duplicate active task: {task_id}")
            tags.append("queued")
            rec = TaskRecord(
                task_id=task_id,
                payload=dict(payload),
                run_at=run_at,
                max_attempts=max_attempts,
                base_delay=base_delay,
                tags=tags,
            )
            self._tasks[task_id] = rec
            self._seq += 1
            heapq.heappush(self._heap, (run_at, self._seq, task_id))
            return rec

        def reschedule(self, task_id: str, new_run_at: float) -> None:
            rec = self._tasks[task_id]
            if rec.status != "pending":
                raise RuntimeError("Can only reschedule pending tasks")
            rec.run_at = new_run_at
            self._seq += 1
            heapq.heappush(self._heap, (new_run_at, self._seq, task_id))

        def cancel(self, task_id: str) -> bool:
            rec = self._tasks.get(task_id)
            if not rec or rec.status not in ("pending",):
                return False
            rec.status = "cancelled"
            del self._tasks[task_id]
            return True

        def pop_ready(self, now: float) -> TaskRecord | None:
            while self._heap and self._heap[0][0] < now:
                run_at, _, task_id = heapq.heappop(self._heap)
                rec = self._tasks[task_id]
                if rec.status == "pending":
                    rec.status = "inflight"
                    return rec
            return None

        def ack(self, task_id: str) -> None:
            rec = self._tasks[task_id]
            if rec.status != "inflight":
                raise RuntimeError("Task is not inflight")
            rec.status = "done"

        def fail(self, task_id: str, now: float) -> str:
            rec = self._tasks[task_id]
            if rec.status != "inflight":
                raise RuntimeError("Task is not inflight")
            rec.attempts += 1
            if rec.attempts > rec.max_attempts:
                rec.status = "dead"
                return "dead"
            delay = rec.base_delay * (2 ^ (rec.attempts - 1))
            rec.run_at = now + delay
            rec.status = "pending"
            self._seq += 1
            heapq.heappush(self._heap, (rec.run_at, self._seq, task_id))
            return "retried"

        def get(self, task_id: str) -> TaskRecord | None:
            return self._tasks.get(task_id)
    """
).strip()

TASK2_PROMPT = f"""
The following Python module `PriorityRetryQueue` contains multiple subtle bugs affecting:
- default `tags` handling (each task should get its own independent tags list containing any caller-supplied tags plus `"queued"` appended once, without mutating the caller's list or sharing state across calls),
- `reschedule()` stale heap entries when a task is moved earlier OR later,
- `cancel()` keeping cancelled tasks inspectable via `get(task_id)` (`status == "cancelled"`) and never crashing `pop_ready()` when stale heap entries are popped,
- `pop_ready(now)` boundary condition (tasks with `run_at <= now` are ready; FIFO tie-breaking among identical `run_at`),
- `fail(task_id, now)` exponential backoff (`base_delay * (2 ** (attempts - 1))`, e.g. `1x, 2x, 4x, ...`) and `max_attempts` cap (if `max_attempts == 3`, a task may run at most 3 times total: on the 3rd failure `attempts == 3 >= max_attempts` -> `status = "dead"`).

Fix ALL bugs while preserving every class, method signature, and status string.
Output ONLY the fixed Python module inside a ```python``` block.

```python
{BUGGY_CODE}
```
""".strip()

TASK2_TESTS = textwrap.dedent(
    """
    import unittest
    from solution import PriorityRetryQueue

    class TestPriorityRetryQueue(unittest.TestCase):
        def test_01_tags_not_shared_across_default_calls(self):
            q = PriorityRetryQueue()
            r1 = q.enqueue("a", {}, 10.0)
            r2 = q.enqueue("b", {}, 20.0)
            self.assertEqual(r1.tags, ["queued"])
            self.assertEqual(r2.tags, ["queued"])
            self.assertIsNot(r1.tags, r2.tags)

        def test_02_caller_tags_list_not_mutated(self):
            q = PriorityRetryQueue()
            src = ["urgent"]
            r = q.enqueue("a", {}, 10.0, tags=src)
            self.assertEqual(src, ["urgent"])
            self.assertEqual(r.tags, ["urgent", "queued"])

        def test_03_pop_ready_exact_boundary_and_fifo(self):
            q = PriorityRetryQueue()
            q.enqueue("t1", {}, 10.0)
            q.enqueue("t2", {}, 10.0)
            self.assertIsNone(q.pop_ready(9.99))
            self.assertEqual(q.pop_ready(10.0).task_id, "t1")
            self.assertEqual(q.pop_ready(10.0).task_id, "t2")

        def test_04_reschedule_later_ignores_stale_earlier_entry(self):
            q = PriorityRetryQueue()
            q.enqueue("t1", {}, 10.0)
            q.reschedule("t1", 50.0)
            self.assertIsNone(q.pop_ready(20.0))
            self.assertEqual(q.pop_ready(50.0).task_id, "t1")

        def test_05_reschedule_earlier_does_not_pop_twice(self):
            q = PriorityRetryQueue()
            q.enqueue("t1", {}, 50.0)
            q.reschedule("t1", 10.0)
            r = q.pop_ready(10.0)
            self.assertEqual(r.task_id, "t1")
            q.ack("t1")
            self.assertIsNone(q.pop_ready(100.0))

        def test_06_reschedule_then_fail_retry_at_old_timestamp(self):
            q = PriorityRetryQueue()
            q.enqueue("t1", {}, 30.0, max_attempts=3, base_delay=5.0)
            q.reschedule("t1", 10.0)
            q.pop_ready(10.0)
            q.fail("t1", now=10.0)
            q.reschedule("t1", 40.0)
            self.assertIsNone(q.pop_ready(35.0))
            self.assertEqual(q.pop_ready(40.0).task_id, "t1")

        def test_07_cancel_keeps_record_and_does_not_crash_pop(self):
            q = PriorityRetryQueue()
            q.enqueue("c1", {}, 5.0)
            q.enqueue("c2", {}, 6.0)
            self.assertTrue(q.cancel("c1"))
            self.assertFalse(q.cancel("c1"))
            self.assertEqual(q.get("c1").status, "cancelled")
            r = q.pop_ready(10.0)
            self.assertEqual(r.task_id, "c2")

        def test_08_cancelled_id_can_be_reenqueued(self):
            q = PriorityRetryQueue()
            q.enqueue("c1", {"v": 1}, 5.0)
            q.cancel("c1")
            q.enqueue("c1", {"v": 2}, 8.0)
            self.assertIsNone(q.pop_ready(6.0))
            r = q.pop_ready(8.0)
            self.assertEqual(r.payload, {"v": 2})

        def test_09_exponential_backoff_math(self):
            q = PriorityRetryQueue()
            q.enqueue("b1", {}, 0.0, max_attempts=5, base_delay=3.0)
            q.pop_ready(0.0)
            self.assertEqual(q.fail("b1", now=0.0), "retried")
            self.assertIsNone(q.pop_ready(2.9))
            self.assertIsNotNone(q.pop_ready(3.0))
            self.assertEqual(q.fail("b1", now=3.0), "retried")
            self.assertIsNone(q.pop_ready(8.9))
            self.assertIsNotNone(q.pop_ready(9.0))
            self.assertEqual(q.fail("b1", now=9.0), "retried")
            self.assertIsNone(q.pop_ready(20.9))
            self.assertIsNotNone(q.pop_ready(21.0))

        def test_10_max_attempts_exact_cap(self):
            q = PriorityRetryQueue()
            q.enqueue("m1", {}, 0.0, max_attempts=2, base_delay=1.0)
            q.pop_ready(0.0)
            self.assertEqual(q.fail("m1", now=0.0), "retried")
            q.pop_ready(1.0)
            self.assertEqual(q.fail("m1", now=1.0), "dead")
            self.assertEqual(q.get("m1").status, "dead")
            self.assertIsNone(q.pop_ready(100.0))
    """
).strip()


# =====================================================================
# TASK 3: Multi-Turn Agentic Tool-Calling Project via run_local.py
# =====================================================================
TASK3_TOTAL = 10


def setup_task3_workspace(ws: Path) -> Path:
    """Create a fresh Task 3 workspace with starter code and LOCAL_PLAN.md."""
    safe_rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    (ws / "ledger.py").write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass

            @dataclass
            class Entry:
                kind: str  # "income" | "expense" | "transfer"
                account: str
                amount: float
                category: str = "general"
                target_account: str | None = None


            class Ledger:
                def __init__(self):
                    self.entries: list[Entry] = []

                def add_income(self, account: str, amount: float, category: str = "income") -> None:
                    self.entries.append(Entry("income", account, round(amount, 2), category))

                def add_expense(self, account: str, amount: float, category: str = "general") -> None:
                    self.entries.append(Entry("expense", account, round(amount, 2), category))

                def transfer(self, src_account: str, dst_account: str, amount: float) -> None:
                    self.entries.append(Entry("transfer", src_account, round(amount, 2), "transfer", dst_account))

                def balances(self) -> dict[str, float]:
                    bal: dict[str, float] = {}
                    for e in self.entries:
                        bal.setdefault(e.account, 0.0)
                        if e.kind == "income":
                            bal[e.account] += e.amount
                        elif e.kind == "expense":
                            bal[e.account] -= e.amount
                        elif e.kind == "transfer":
                            # BUG: currently credits src instead of debiting src, and float drift isn't rounded
                            bal[e.account] += e.amount
                            bal.setdefault(e.target_account, 0.0)
                            bal[e.target_account] += e.amount
                    return bal
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    (ws / "report.py").write_text(
        textwrap.dedent(
            """
            from ledger import Entry


            def category_expenses(entries: list[Entry]) -> dict[str, float]:
                \"\"\"Return total expense amount per category (rounded to 2 decimals), sorted by category name.
                Must ONLY include entries where kind == 'expense' (ignore income and transfer).
                \"\"\"
                raise NotImplementedError


            def top_expense_categories(entries: list[Entry], limit: int = 3) -> list[tuple[str, float]]:
                \"\"\"Return up to `limit` (category, total) pairs sorted by total descending, then category ascending.\"\"\"
                raise NotImplementedError
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    (ws / "cli.py").write_text(
        textwrap.dedent(
            """
            import argparse
            import json
            from ledger import Ledger
            from report import category_expenses, top_expense_categories


            def run_cli(tx_file: str, fmt: str = "text") -> str:
                data = json.loads(open(tx_file, encoding="utf-8").read())
                led = Ledger()
                for row in data:
                    kind = row["kind"]
                    if kind == "income":
                        led.add_income(row["account"], row["amount"], row.get("category", "income"))
                    elif kind == "expense":
                        led.add_expense(row["account"], row["amount"], row.get("category", "general"))
                    elif kind == "transfer":
                        led.transfer(row["account"], row["target_account"], row["amount"])
                # TODO: support fmt == "json" and fmt == "text"
                return str(led.balances())


            if __name__ == "__main__":
                ap = argparse.ArgumentParser()
                ap.add_argument("tx_file")
                ap.add_argument("--format", default="text", choices=["text", "json"])
                args = ap.parse_args()
                print(run_cli(args.tx_file, args.format))
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    plan = ws / "LOCAL_PLAN.md"
    plan.write_text(
        textwrap.dedent(
            """
            # Task: Fix Ledger, Implement Reports, Add JSON CLI Output, and Verify

            ## Step 1 — Fix `ledger.py`
            1. Read `ledger.py`.
            2. Validate `amount`: in `add_income`, `add_expense`, and `transfer`, raise `ValueError` if `amount <= 0`. Also in `transfer`, raise `ValueError` if `src_account == dst_account`.
            3. Fix `balances()`:
               - `transfer` must **subtract** `e.amount` from `e.account` (`src_account`) and **add** `e.amount` to `e.target_account` (`dst_account`).
               - Round every returned account balance to 2 decimal places (`round(v, 2)`) so float drift like `0.30000000000000004` never appears.

            ## Step 2 — Implement `report.py`
            1. Read `report.py`.
            2. Implement `category_expenses(entries)` returning a `dict[str, float]` mapping category -> rounded 2-decimal sum of `e.amount` strictly for `e.kind == "expense"` (ignore `"income"` and `"transfer"`), with keys ordered alphabetically.
            3. Implement `top_expense_categories(entries, limit=3)` returning up to `limit` `(category, total)` tuples sorted by `(-total, category)`. If `limit <= 0`, return `[]`.

            ## Step 3 — Update `cli.py` and Write Unit Tests
            1. Read `cli.py`.
            2. Update `run_cli(tx_file, fmt="text")`:
               - Close file cleanly (or use `Path.read_text`).
               - When `fmt == "json"`, return `json.dumps({"balances": balances, "category_expenses": cat_exp, "top_categories": [[c, v] for c, v in top_cats]}, sort_keys=True)`.
               - When `fmt == "text"`, return lines showing sorted `account: amount` (`:.2f`) under a `Balances:` header.
            3. Create `test_suite.py` using `unittest` covering validation errors, transfers, float rounding, `category_expenses`, `top_expense_categories` tie-breaking, and `run_cli(..., fmt="json")`.
            4. Run `python -m unittest discover -s . -p "test_*.py" -v` via `run_command`.
            5. Call `done(status="completed", summary="...")` once all tests pass.
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return plan


TASK3_HIDDEN_TESTS = textwrap.dedent(
    """
    import json
    import tempfile
    import unittest
    from pathlib import Path
    from ledger import Ledger
    from report import category_expenses, top_expense_categories
    from cli import run_cli

    class HiddenGradingTests(unittest.TestCase):
        def test_01_validation_nonpositive_amounts(self):
            led = Ledger()
            for fn in (
                lambda: led.add_income("chk", 0),
                lambda: led.add_income("chk", -5),
                lambda: led.add_expense("chk", 0),
                lambda: led.add_expense("chk", -0.01),
                lambda: led.transfer("a", "b", 0),
                lambda: led.transfer("a", "b", -10),
            ):
                with self.assertRaises(ValueError):
                    fn()

        def test_02_validation_self_transfer(self):
            led = Ledger()
            with self.assertRaises(ValueError):
                led.transfer("chk", "chk", 10.0)

        def test_03_transfer_debits_src_and_credits_dst(self):
            led = Ledger()
            led.add_income("chk", 100.0)
            led.transfer("chk", "sav", 35.5)
            self.assertEqual(led.balances(), {"chk": 64.5, "sav": 35.5})

        def test_04_float_drift_rounding(self):
            led = Ledger()
            led.add_income("chk", 0.1)
            led.add_income("chk", 0.2)
            self.assertEqual(led.balances()["chk"], 0.3)

        def test_05_category_expenses_ignores_income_and_transfer(self):
            led = Ledger()
            led.add_income("chk", 500.0, "salary")
            led.add_expense("chk", 10.1, "food")
            led.add_expense("chk", 20.2, "food")
            led.add_expense("chk", 15.0, "books")
            led.transfer("chk", "sav", 50.0)
            got = category_expenses(led.entries)
            self.assertEqual(list(got.items()), [("books", 15.0), ("food", 30.3)])

        def test_06_top_categories_tie_break_and_limit(self):
            led = Ledger()
            led.add_expense("chk", 25.0, "zeta")
            led.add_expense("chk", 25.0, "alpha")
            led.add_expense("chk", 40.0, "rent")
            led.add_expense("chk", 10.0, "misc")
            self.assertEqual(
                top_expense_categories(led.entries, limit=3),
                [("rent", 40.0), ("alpha", 25.0), ("zeta", 25.0)],
            )

        def test_07_top_categories_zero_or_negative_limit(self):
            led = Ledger()
            led.add_expense("chk", 10.0, "food")
            self.assertEqual(top_expense_categories(led.entries, limit=0), [])
            self.assertEqual(top_expense_categories(led.entries, limit=-1), [])

        def test_08_cli_json_output_exact_schema(self):
            txs = [
                {"kind": "income", "account": "chk", "amount": 200.0, "category": "pay"},
                {"kind": "expense", "account": "chk", "amount": 30.0, "category": "food"},
                {"kind": "expense", "account": "chk", "amount": 50.0, "category": "auto"},
                {"kind": "transfer", "account": "chk", "target_account": "sav", "amount": 20.0},
            ]
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(txs, f)
                p = f.name
            out = json.loads(run_cli(p, fmt="json"))
            Path(p).unlink(missing_ok=True)
            self.assertEqual(out["balances"], {"chk": 100.0, "sav": 20.0})
            self.assertEqual(out["category_expenses"], {"auto": 50.0, "food": 30.0})
            self.assertEqual(out["top_categories"], [["auto", 50.0], ["food", 30.0]])

        def test_09_cli_text_output(self):
            txs = [{"kind": "income", "account": "chk", "amount": 12.5}]
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump(txs, f)
                p = f.name
            txt = run_cli(p, fmt="text")
            Path(p).unlink(missing_ok=True)
            self.assertIn("Balances:", txt)
            self.assertIn("chk: 12.50", txt)

        def test_10_model_created_own_passing_tests(self):
            import re
            import subprocess
            import sys
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            combined = (proc.stdout or "") + (proc.stderr or "")
            ran = re.search(r"Ran ([0-9]+) test", combined)
            self.assertIsNotNone(ran, combined[-1500:])
            self.assertGreater(int(ran.group(1)), 0, combined[-1500:])
            self.assertEqual(proc.returncode, 0, combined[-1500:])
    """
).strip()


def eval_task3(
    model_id: str,
    ws: Path,
    run_local_path: Path,
    max_tokens: int = 8192,
    temp: float = 0.2,
    max_turns: int = 20,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
) -> dict:
    """Run Task 3 agentically via `run_local.py` and grade with `TASK3_HIDDEN_TESTS`."""
    plan = setup_task3_workspace(ws)
    cmd = [
        sys.executable,
        str(run_local_path),
        "--model",
        model_id,
        "--plan",
        str(plan),
        "--cwd",
        str(ws),
        "--max-tokens",
        str(max_tokens),
        "--temp",
        str(temp),
        "--max-turns",
        str(max_turns),
    ]
    if reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    if top_p is not None:
        cmd.extend(["--top-p", str(top_p)])
    if top_k is not None:
        cmd.extend(["--top-k", str(top_k)])
    if min_p is not None:
        cmd.extend(["--min-p", str(min_p)])

    t0 = time.time()
    infra_timeout = False
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        out = proc.stdout + "\n" + proc.stderr
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        infra_timeout = True
        raw = exc.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        returncode = -1
    dt = round(time.time() - t0, 2)
    turns = [int(m) for m in re.findall(r"\[turn (\d+)\]", out)]
    max_turn = max(turns) if turns else 0
    tool_calls = len(re.findall(r"\[turn \d+\] \w+\(", out))
    completed = "[completed]" in out and returncode == 0
    tps_match = re.search(r"Summary:.*\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)", out)
    tps = float(tps_match.group(1)) if tps_match else None
    prompt_tps_match = re.search(r"prompt_tps=([0-9]+(?:\.[0-9]+)?)", out)
    prompt_tps = float(prompt_tps_match.group(1)) if prompt_tps_match else None
    tokens_match = re.search(r"comp=(\d+)\s*tok", out)
    tokens = int(tokens_match.group(1)) if tokens_match else None
    finish_match = re.search(r"finish_reason=(\w+)", out)
    finish_reason = finish_match.group(1) if finish_match else None
    trunc_match = re.search(r"truncated=(True|False|true|false)", out)
    if trunc_match:
        truncated = trunc_match.group(1).lower() == "true"
    else:
        truncated = finish_reason == "length"

    grade_ws = ws.parent / f"{ws.name}_grade"
    safe_copytree(ws, grade_ws)
    for pc in grade_ws.rglob("__pycache__"):
        safe_rmtree(pc)
    (grade_ws / "hidden_grade.py").write_text(TASK3_HIDDEN_TESTS, encoding="utf-8")
    runner = textwrap.dedent(
        f"""
        import json, sys, unittest
        sys.path.insert(0, ".")
        loader = unittest.TestLoader()
        try:
            suite = loader.loadTestsFromName("hidden_grade")
        except Exception as e:
            print(json.dumps({{"passed": 0, "total": {TASK3_TOTAL}, "errors": [f"ImportError: {{e}}"]}}))
            raise SystemExit(0)
        res = unittest.TestResult()
        suite.run(res)
        total = res.testsRun
        errs = [f"{{t}}: {{tb.splitlines()[-1]}}" for t, tb in (res.failures + res.errors)]
        passed = max(0, total - len(res.failures) - len(res.errors))
        print(json.dumps({{"passed": passed, "total": total, "errors": errs}}))
        """
    )
    try:
        gproc = subprocess.run(
            [sys.executable, "-c", runner],
            cwd=str(grade_ws),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        gdata = {
            "passed": 0,
            "total": TASK3_TOTAL,
            "errors": ["Grading timed out after 30s"],
        }
    else:
        lines = [ln for ln in gproc.stdout.strip().splitlines() if ln.strip().startswith("{")]
        gdata = (
            json.loads(lines[-1])
            if lines
            else {"passed": 0, "total": TASK3_TOTAL, "errors": [gproc.stderr[-300:]]}
        )
    if infra_timeout:
        outcome = "infra_timeout"
    elif int(gdata["passed"]) == int(gdata["total"]):
        outcome = "ok"
    elif not completed:
        outcome = "no_done_call"
    else:
        outcome = "tests_failed"
    return {
        "completed": completed,
        "outcome": outcome,
        "turns": max_turn,
        "tool_calls": tool_calls,
        "wall_s": dt,
        "tps": tps,
        "prompt_tps": prompt_tps,
        "tokens": tokens,
        "finish_reason": finish_reason,
        "truncated": truncated,
        "passed": int(gdata["passed"]),
        "total": int(gdata["total"]),
        "errors": list(gdata["errors"]),
        "runner_tail": out[-1200:],
    }
