"""Task registry (SUITE_VERSION 4): 9 code/agent tasks plus 3 plan tasks from `realworld`."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

from llm_bench.tasks import legacy as bt
from llm_bench.tasks import realworld as rw

SUITE_VERSION = 4


@dataclass(frozen=True)
class Task:
    name: str
    kind: str  # "code" | "agent" (run_local.py) | "plan_exec" (run plan via run_local.py) | "plan_make" (write a plan)
    prompt: str
    tests: str
    total: int
    max_tokens: int = 8192
    roles: tuple = (1, 2)  # 1 = general/coding fallback, 2 = fast plan executor
    variant: str = ""


def _d(s: str) -> str:
    return textwrap.dedent(s).strip()


# ---------------------------------------------------------------- TTL cache
TTL_PROMPT = _d(
    """
    Implement `class TTLCache` in Python 3 (stdlib only).

    - `__init__(self, capacity: int, ttl: float, clock=time.monotonic)`: raise `ValueError` if `capacity <= 0`.
      `clock` is a zero-argument callable returning the current time; always use it (never call time directly
      except as the default).
    - `put(self, key, value, ttl=None)`: store the entry; per-entry `ttl` overrides the default. An entry stored at
      time `t` with ttl `T` is expired when `now >= t + T`. Putting an existing key replaces its value and ttl, makes
      it most-recently-used, and never evicts another entry. When inserting a NEW key into a full cache, first drop
      every expired entry; if it is still full, evict the least-recently-used entry.
    - `get(self, key, default=None)`: return the value (falsy values such as 0 are valid) and mark the key
      most-recently-used. Expired entries are removed and `default` is returned.
    - `peek(self, key, default=None)`: like `get` but does NOT change recency (expired entries still count as missing).
    - `delete(self, key) -> bool`: True only if a live (unexpired) entry was removed.
    - `__len__`: number of unexpired entries.
    - `keys(self) -> list`: unexpired keys ordered from least- to most-recently-used.

    Output only the complete Python module inside a ```python``` block.
    """
)

TTL_TESTS = _d(
    """
    import unittest
    from solution import TTLCache

    class Clock:
        def __init__(self): self.t = 0.0
        def __call__(self): return self.t

    class T(unittest.TestCase):
        def mk(self, cap=3, ttl=10.0):
            c = Clock()
            return TTLCache(cap, ttl, clock=c), c

        def test_01_basic(self):
            q, _ = self.mk()
            q.put("a", 1)
            self.assertEqual(q.get("a"), 1)
            self.assertEqual(q.get("z", "d"), "d")

        def test_02_bad_capacity(self):
            for cap in (0, -1):
                with self.assertRaises(ValueError):
                    TTLCache(cap, 1.0)

        def test_03_lru_eviction_with_get_refresh(self):
            q, _ = self.mk(2)
            q.put("a", 1); q.put("b", 2)
            q.get("a")
            q.put("c", 3)
            self.assertEqual(q.keys(), ["a", "c"])
            self.assertIsNone(q.get("b"))

        def test_04_expiry_boundary(self):
            q, c = self.mk(3, 10.0)
            q.put("a", 1)
            c.t = 9.99
            self.assertEqual(q.get("a"), 1)
            c.t = 10.0
            self.assertIsNone(q.get("a"))

        def test_05_per_key_ttl(self):
            q, c = self.mk(3, 10.0)
            q.put("a", 1, ttl=2.0)
            q.put("b", 2)
            c.t = 2.0
            self.assertIsNone(q.get("a"))
            self.assertEqual(q.get("b"), 2)

        def test_06_len_ignores_expired(self):
            q, c = self.mk(3, 5.0)
            q.put("a", 1); q.put("b", 2, ttl=50.0)
            self.assertEqual(len(q), 2)
            c.t = 6.0
            self.assertEqual(len(q), 1)

        def test_07_put_existing_no_eviction_and_refreshes(self):
            q, _ = self.mk(2)
            q.put("a", 1); q.put("b", 2)
            q.put("a", 10)
            self.assertEqual(sorted(q.keys()), ["a", "b"])
            self.assertEqual(q.keys(), ["b", "a"])
            self.assertEqual(q.get("a"), 10)

        def test_08_eviction_prefers_expired(self):
            q, c = self.mk(2, 100.0)
            q.put("a", 1, ttl=5.0)
            q.put("b", 2)
            q.get("a")          # a is now MRU, b is LRU
            c.t = 6.0           # a expired
            q.put("c", 3)       # must drop expired a, keep b
            self.assertEqual(q.keys(), ["b", "c"])

        def test_09_peek_does_not_refresh(self):
            q, _ = self.mk(2)
            q.put("a", 1); q.put("b", 2)
            self.assertEqual(q.peek("a"), 1)
            q.put("c", 3)
            self.assertEqual(q.keys(), ["b", "c"])

        def test_10_delete_semantics(self):
            q, c = self.mk(3, 5.0)
            q.put("a", 1); q.put("b", 2)
            self.assertTrue(q.delete("a"))
            self.assertFalse(q.delete("a"))
            c.t = 6.0
            self.assertFalse(q.delete("b"))

        def test_11_falsy_values(self):
            q, _ = self.mk()
            q.put("z", 0)
            self.assertEqual(q.get("z", "d"), 0)
            q.put("e", "")
            self.assertEqual(q.get("e", "d"), "")
    """
)

# ---------------------------------------------------------------- expression evaluator
EXPR_PROMPT = _d(
    """
    Write `evaluate(expr: str) -> float | int` in Python 3 that evaluates arithmetic expressions. Do NOT use
    `eval`, `exec`, `ast` or `compile`; write a tokenizer and recursive-descent parser.

    Grammar / semantics:
    - Numbers: decimals such as `3`, `1.5`, `.5`, `2.` (no exponents, no underscores).
    - Binary operators `+ - * / **` and parentheses. Whitespace is ignored.
    - Unary `+` and `-` are allowed anywhere an operand may start, and may be repeated (`--3` is 3).
    - Precedence (high to low): `**`, unary `+ -`, `* /`, `+ -`.
    - `**` is right-associative and its right operand may itself be unary: `2**3**2 == 512`, `2**-1 == 0.5`.
      Because unary minus binds looser than `**`, `-2**2 == -4`.
    - `+ - * /` are left-associative. `/` is true division; division by zero raises `ZeroDivisionError`.
    - Any malformed input (empty string, unbalanced parentheses, dangling operator, adjacent numbers like `1 2`,
      unknown characters, `()`, `1..2`) raises `ValueError`.

    Output only the complete Python module inside a ```python``` block.
    """
)

EXPR_TESTS = _d(
    """
    import unittest
    from solution import evaluate

    class T(unittest.TestCase):
        def test_00_no_forbidden_builtins(self):
            import ast
            from pathlib import Path

            tree = ast.parse(Path("solution.py").read_text(encoding="utf-8"))
            banned_calls = {"eval", "exec", "compile"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Name):
                        self.assertNotIn(fn.id, banned_calls, f"forbidden builtin: {fn.id}")
                    elif (
                        isinstance(fn, ast.Attribute)
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "ast"
                    ):
                        self.fail("forbidden ast module call")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "ast", "forbidden import ast")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual((node.module or "").split(".")[0], "ast", "forbidden import ast")

        def test_01_precedence(self):
            self.assertEqual(evaluate("1+2*3"), 7)
            self.assertEqual(evaluate("(1+2)*3"), 9)

        def test_02_pow_right_assoc(self):
            self.assertEqual(evaluate("2**3**2"), 512)

        def test_03_unary_vs_pow(self):
            self.assertEqual(evaluate("-2**2"), -4)
            self.assertEqual(evaluate("(-2)**2"), 4)

        def test_04_pow_negative_exponent(self):
            self.assertAlmostEqual(evaluate("2**-1"), 0.5)

        def test_05_left_assoc(self):
            self.assertEqual(evaluate("10-4-3"), 3)
            self.assertEqual(evaluate("8/4/2"), 1)

        def test_06_decimals_and_spaces(self):
            self.assertAlmostEqual(evaluate(" 1.5 * 2 "), 3.0)
            self.assertAlmostEqual(evaluate(".5+.5"), 1.0)
            self.assertAlmostEqual(evaluate("2."), 2.0)

        def test_07_repeated_unary(self):
            self.assertEqual(evaluate("--3"), 3)
            self.assertEqual(evaluate("-+3"), -3)
            self.assertEqual(evaluate("1--1"), 2)
            self.assertEqual(evaluate("3*-2"), -6)

        def test_08_true_division(self):
            self.assertAlmostEqual(evaluate("7/2"), 3.5)

        def test_09_zero_division(self):
            with self.assertRaises(ZeroDivisionError):
                evaluate("1/0")
            with self.assertRaises(ZeroDivisionError):
                evaluate("1/(2-2)")

        def test_10_malformed(self):
            for bad in ("", "   ", "1+", "(1", "1)", "1 2", "2*(3", "a+1", "*1", "()", "1..2", "1+*2", "2 ** "):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        evaluate(bad)

        def test_11_nested(self):
            self.assertEqual(evaluate("((2+3)*(4-1))**2"), 225)
            self.assertEqual(evaluate("-(2+3)"), -5)
    """
)

# ---------------------------------------------------------------- toposort
TOPO_PROMPT = _d(
    """
    Implement in Python 3 (stdlib only):

    - `class CycleError(ValueError)`.
    - `toposort(graph: dict[str, list[str]]) -> list[str]`: `graph[node]` lists the nodes that must come BEFORE
      `node` (its dependencies). Nodes that only appear inside dependency lists are part of the graph too.
      Return a topological order. Among all nodes that are currently available, ALWAYS emit the
      lexicographically smallest first (so the result is unique). Duplicate entries in a dependency list are
      harmless. A self-dependency or any longer cycle raises `CycleError`. Do not mutate `graph`.
      It must handle chains of 5000+ nodes (no recursion).
    - `levels(graph) -> list[list[str]]`: parallel batches. Level 0 holds nodes with no dependencies; each later
      level holds nodes whose dependencies are all in earlier levels (and at least one in the immediately previous
      level). Each level is sorted lexicographically. Cycles raise `CycleError`.

    Output only the complete Python module inside a ```python``` block.
    """
)

TOPO_TESTS = _d(
    """
    import unittest
    from solution import toposort, levels, CycleError

    class T(unittest.TestCase):
        def test_01_empty(self):
            self.assertEqual(toposort({}), [])
            self.assertEqual(levels({}), [])

        def test_02_chain(self):
            self.assertEqual(toposort({"a": ["b"], "b": ["c"]}), ["c", "b", "a"])

        def test_03_dep_only_nodes_included(self):
            self.assertEqual(toposort({"x": ["y", "z"]}), ["y", "z", "x"])

        def test_04_lexicographic_tiebreak(self):
            self.assertEqual(toposort({"d": ["a"], "b": [], "c": []}), ["a", "b", "c", "d"])

        def test_05_diamond(self):
            g = {"top": ["l", "r"], "l": ["base"], "r": ["base"]}
            self.assertEqual(toposort(g), ["base", "l", "r", "top"])

        def test_06_cycle(self):
            with self.assertRaises(CycleError) as cm:
                toposort({"a": ["b"], "b": ["c"], "c": ["a"]})
            self.assertIsInstance(cm.exception, ValueError)

        def test_07_self_loop(self):
            with self.assertRaises(CycleError):
                toposort({"a": ["a"]})

        def test_08_duplicates_and_no_mutation(self):
            g = {"b": ["a", "a"], "a": []}
            snap = {k: list(v) for k, v in g.items()}
            self.assertEqual(toposort(g), ["a", "b"])
            self.assertEqual(g, snap)

        def test_09_levels_diamond(self):
            g = {"top": ["l", "r"], "l": ["base"], "r": ["base"]}
            self.assertEqual(levels(g), [["base"], ["l", "r"], ["top"]])

        def test_10_levels_uses_longest_path(self):
            g = {"c": ["a", "b"], "b": ["a"]}
            self.assertEqual(levels(g), [["a"], ["b"], ["c"]])

        def test_11_levels_cycle(self):
            with self.assertRaises(CycleError):
                levels({"a": ["b"], "b": ["a"], "c": []})

        def test_12_long_chain_no_recursion(self):
            n = 5000
            g = {f"n{i:05d}": [f"n{i+1:05d}"] for i in range(n)}
            out = toposort(g)
            self.assertEqual(len(out), n + 1)
            self.assertEqual(out[0], f"n{n:05d}")
            self.assertEqual(out[-1], "n00000")
            lv = levels(g)
            self.assertEqual(len(lv), n + 1)
            self.assertEqual(lv[0], [f"n{n:05d}"])
            self.assertEqual(lv[-1], ["n00000"])
    """
)

# ---------------------------------------------------------------- bug-fix: sliding window limiter
RL_BUGGY = _d(
    """
    class SlidingWindowLimiter:
        def __init__(self, limit: int, window: float):
            self.limit = limit
            self.window = window
            self._events: dict[str, list[float]] = {}

        def allow(self, key: str, now: float) -> bool:
            ev = self._events.setdefault(key, [])
            while ev and now - ev[0] > self.window:
                ev.pop(0)
            if len(ev) > self.limit:
                return False
            ev.append(now)
            return True

        def remaining(self, key: str, now: float) -> int:
            ev = self._events.get(key, [])
            return self.limit - len(ev)

        def retry_after(self, key: str, now: float) -> float:
            ev = self._events.get(key, [])
            if len(ev) < self.limit:
                return 0
            return ev[0] + self.window - now

        def reset(self, key=None) -> None:
            del self._events[key]
    """
)

RL_PROMPT = (
    _d(
        """
        The module below implements a sliding-window rate limiter and contains several bugs. Intended behavior:
        - An event at time `t` counts against the limit for `now` in `[t, t + window)`; it is expired once
          `now - t >= window`.
        - `allow(key, now)` records the event and returns True only if fewer than `limit` live events exist;
          rejected calls are NOT recorded. `limit == 0` always rejects.
        - `remaining(key, now)` = `limit` minus live events (expired events must not count); unknown key -> `limit`.
        - `retry_after(key, now)` = 0 if a request would be allowed now, otherwise seconds until the oldest live
          event expires (never negative).
        - `reset(key)` clears that key (unknown key is fine); `reset()` with no argument clears every key.

        Fix ALL bugs, keep every class/method signature. Output ONLY the fixed module in a ```python``` block.

        ```python
        """
    )
    + "\n"
    + RL_BUGGY
    + "\n```"
)

RL_TESTS = _d(
    """
    import unittest
    from solution import SlidingWindowLimiter as L

    class T(unittest.TestCase):
        def test_01_limit_then_reject(self):
            l = L(3, 10)
            self.assertEqual([l.allow("k", 0) for _ in range(4)], [True, True, True, False])

        def test_02_window_boundary(self):
            l = L(1, 10)
            self.assertTrue(l.allow("k", 0))
            self.assertFalse(l.allow("k", 9.99))
            self.assertTrue(l.allow("k", 10))

        def test_03_keys_independent(self):
            l = L(1, 10)
            self.assertTrue(l.allow("a", 0))
            self.assertTrue(l.allow("b", 0))
            self.assertFalse(l.allow("a", 1))

        def test_04_rejected_not_recorded(self):
            l = L(2, 10)
            self.assertEqual([l.allow("k", t) for t in (0, 1, 2, 3)], [True, True, False, False])
            self.assertTrue(l.allow("k", 10))
            self.assertFalse(l.allow("k", 10.5))
            self.assertTrue(l.allow("k", 11))

        def test_05_remaining_prunes(self):
            l = L(3, 10)
            l.allow("k", 0); l.allow("k", 1)
            self.assertEqual(l.remaining("k", 5), 1)
            self.assertEqual(l.remaining("k", 10), 2)
            self.assertEqual(l.remaining("k", 11), 3)

        def test_06_remaining_unknown_key(self):
            self.assertEqual(L(4, 10).remaining("nope", 0), 4)

        def test_07_retry_after(self):
            l = L(2, 10)
            l.allow("k", 0); l.allow("k", 4)
            self.assertEqual(l.retry_after("k", 5), 5)
            self.assertEqual(l.retry_after("k", 12), 0)
            self.assertEqual(l.retry_after("fresh", 5), 0)

        def test_08_reset_unknown_and_all(self):
            l = L(1, 10)
            l.reset("missing")
            l.allow("a", 0); l.allow("b", 0)
            l.reset()
            self.assertTrue(l.allow("a", 1))
            self.assertTrue(l.allow("b", 1))

        def test_09_reset_one_key(self):
            l = L(1, 10)
            l.allow("a", 0); l.allow("b", 0)
            l.reset("a")
            self.assertTrue(l.allow("a", 1))
            self.assertFalse(l.allow("b", 1))

        def test_10_limit_zero(self):
            l = L(0, 10)
            self.assertFalse(l.allow("k", 0))
            self.assertEqual(l.remaining("k", 0), 0)
    """
)

# ---------------------------------------------------------------- spec following: table formatter
TABLE_PROMPT = _d(
    """
    Implement `format_table(headers: list[str], rows: list[list]) -> str` in Python 3 following this exact spec.

    - Cell text: `None` -> `"-"`; `float` -> `f"{x:.2f}"`; everything else -> `str(x)` (note `bool` is NOT numeric).
    - A column is numeric if it has at least one non-None cell and every non-None cell is an `int` or `float`
      (not `bool`). Numeric columns (header included) are right-aligned; all others left-aligned.
    - Column width = max length of the header and the formatted cells in that column.
    - Layout: `border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"`; every row is
      `"|" + "|".join(" " + cell_aligned_to_width + " " for each column) + "|"`.
    - Output lines, joined with `"\\n"` and with NO trailing newline: border, header row, border, one line per
      data row, border. (With no rows: border, header, border, border.)
    - If any row's length differs from `len(headers)`, raise `ValueError`. Do not mutate the inputs.

    Output only the complete Python module inside a ```python``` block.
    """
)

TABLE_TESTS = _d(
    '''
    import unittest
    from solution import format_table

    class T(unittest.TestCase):
        def test_01_strings(self):
            out = format_table(["name", "city"], [["ann", "Oslo"], ["bo", "Rome"]])
            self.assertEqual(out, "\\n".join([
                "+------+------+",
                "| name | city |",
                "+------+------+",
                "| ann  | Oslo |",
                "| bo   | Rome |",
                "+------+------+",
            ]))

        def test_02_numeric_right_aligned_float_2dp(self):
            out = format_table(["item", "price"], [["tea", 3.5], ["cake", 12.0]])
            self.assertEqual(out, "\\n".join([
                "+------+-------+",
                "| item | price |",
                "+------+-------+",
                "| tea  |  3.50 |",
                "| cake | 12.00 |",
                "+------+-------+",
            ]))

        def test_03_none_in_numeric_column(self):
            out = format_table(["n"], [[5], [None], [123]])
            self.assertEqual(out, "\\n".join([
                "+-----+",
                "|   n |",
                "+-----+",
                "|   5 |",
                "|   - |",
                "| 123 |",
                "+-----+",
            ]))

        def test_04_mixed_column_left_aligned(self):
            out = format_table(["v"], [[1], ["abc"]])
            self.assertEqual(out.splitlines()[3], "| 1   |")

        def test_05_bool_not_numeric(self):
            out = format_table(["flag"], [[True], [False]])
            self.assertEqual(out.splitlines()[3], "| True  |")
            self.assertEqual(out.splitlines()[4], "| False |")

        def test_06_no_rows(self):
            out = format_table(["a", "bb"], [])
            self.assertEqual(out, "\\n".join(["+---+----+", "| a | bb |", "+---+----+", "+---+----+"]))

        def test_07_row_length_mismatch(self):
            with self.assertRaises(ValueError):
                format_table(["a", "b"], [[1]])
            with self.assertRaises(ValueError):
                format_table(["a"], [[1, 2]])

        def test_08_negative_float_and_width_from_cell(self):
            out = format_table(["x"], [[-3.5], [10]])
            self.assertEqual(out.splitlines()[3], "| -3.50 |")
            self.assertEqual(out.splitlines()[4], "|    10 |")

        def test_09_all_none_column_left_aligned(self):
            out = format_table(["col"], [[None]])
            self.assertEqual(out.splitlines()[1], "| col |")
            self.assertEqual(out.splitlines()[3], "| -   |")

        def test_10_no_mutation_no_trailing_newline(self):
            h, r = ["a"], [[1.0]]
            out = format_table(h, r)
            self.assertEqual(h, ["a"])
            self.assertEqual(r, [[1.0]])
            self.assertFalse(out.endswith("\\n"))
            self.assertIsInstance(out, str)
    '''
)

# ---------------------------------------------------------------- semver
SEMVER_PROMPT = _d(
    """
    Implement SemVer 2.0.0 precedence in Python 3 (stdlib only):

    - `is_valid(v: str) -> bool`
    - `compare_versions(a: str, b: str) -> int` returning exactly -1, 0 or 1; raises `ValueError` if either is invalid.
    - `sort_versions(versions: list[str]) -> list[str]`: ascending, stable, returns a new list; raises `ValueError`
      on any invalid entry.

    Rules: format is `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`. MAJOR/MINOR/PATCH are non-negative integers without
    leading zeros (`0` is fine). PRERELEASE is dot-separated identifiers of `[0-9A-Za-z-]`; identifiers must be
    non-empty and numeric identifiers must not have leading zeros. BUILD is dot-separated non-empty identifiers of
    `[0-9A-Za-z-]` (leading zeros allowed). Precedence: compare MAJOR, MINOR, PATCH numerically; a version with a
    prerelease is lower than the same version without; prerelease identifiers are compared left to right: numeric
    identifiers numerically, alphanumeric identifiers by ASCII order, numeric < alphanumeric, and if all preceding
    identifiers are equal the longer list is higher. BUILD metadata is ignored in comparisons (so
    `1.0.0+a` and `1.0.0+b` compare equal and keep their original order when sorted).

    Output only the complete Python module inside a ```python``` block.
    """
)

SEMVER_TESTS = _d(
    """
    import unittest
    from solution import is_valid, compare_versions as cmp, sort_versions

    class T(unittest.TestCase):
        def test_01_basic(self):
            self.assertEqual(cmp("1.2.3", "1.2.4"), -1)
            self.assertEqual(cmp("2.0.0", "1.9.9"), 1)
            self.assertEqual(cmp("1.2.3", "1.2.3"), 0)

        def test_02_numeric_not_lexical(self):
            self.assertEqual(cmp("1.10.0", "1.9.0"), 1)
            self.assertEqual(cmp("1.0.10", "1.0.9"), 1)

        def test_03_prerelease_lower_than_release(self):
            self.assertEqual(cmp("1.0.0-alpha", "1.0.0"), -1)
            self.assertEqual(cmp("1.0.0", "1.0.0-rc.1"), 1)

        def test_04_spec_ordering(self):
            ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
                       "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
            shuffled = [ordered[i] for i in (5, 0, 7, 2, 6, 1, 4, 3)]
            self.assertEqual(sort_versions(shuffled), ordered)

        def test_05_build_ignored(self):
            self.assertEqual(cmp("1.0.0+a", "1.0.0+b"), 0)
            self.assertEqual(cmp("1.0.0-rc.1+x", "1.0.0-rc.1"), 0)

        def test_06_invalid(self):
            for bad in ("", "1.0", "1.0.0.0", "01.0.0", "1.0.0-", "1.0.0-01", "a.b.c",
                        "1.0.0-alpha..1", "1.0.0+", "1.0.0-a_b", "v1.0.0", "1.0.0 ", "1.0.0\\n"):
                with self.subTest(bad=bad):
                    self.assertIs(is_valid(bad), False)
                    with self.assertRaises(ValueError):
                        cmp(bad, "1.0.0")

        def test_07_valid_edge_cases(self):
            for ok in ("0.0.0", "1.0.0-0", "1.0.0-a-b", "1.0.0-0.0", "1.0.0+001", "1.0.0-x.7.z.92", "10.20.30"):
                with self.subTest(ok=ok):
                    self.assertIs(is_valid(ok), True)

        def test_08_numeric_vs_alnum_identifier(self):
            self.assertEqual(cmp("1.0.0-1", "1.0.0-a"), -1)
            self.assertEqual(cmp("1.0.0-2", "1.0.0-10"), -1)
            self.assertEqual(cmp("1.0.0-a", "1.0.0-1"), 1)

        def test_09_ascii_order_and_hyphen(self):
            self.assertEqual(cmp("1.0.0-a-b", "1.0.0-a"), 1)
            self.assertEqual(cmp("1.0.0-B", "1.0.0-a"), -1)

        def test_10_sort_stable_and_new_list(self):
            src = ["1.0.0+b", "1.0.0+a", "0.9.0"]
            out = sort_versions(src)
            self.assertEqual(out, ["0.9.0", "1.0.0+b", "1.0.0+a"])
            self.assertIsNot(out, src)
            self.assertEqual(src, ["1.0.0+b", "1.0.0+a", "0.9.0"])

        def test_11_sort_invalid_raises(self):
            with self.assertRaises(ValueError):
                sort_versions(["1.0.0", "nope"])

        def test_12_longer_prerelease_higher(self):
            self.assertEqual(cmp("1.0.0-alpha.1", "1.0.0-alpha"), 1)
            self.assertEqual(cmp("1.0.0-alpha.1", "1.0.0-alpha.1.0"), -1)
    """
)


def _agent_prompt_marker() -> str:
    return "run_local.py agent task: see tasks.setup_task3_workspace"


TASKS: list[Task] = [
    Task("intervalmap", "code", bt.TASK1_PROMPT, bt.TASK1_TESTS, bt.TASK1_TOTAL, max_tokens=8192),
    Task("retryqueue_bugfix", "code", bt.TASK2_PROMPT, bt.TASK2_TESTS, bt.TASK2_TOTAL, max_tokens=8192),
    Task("ledger_agent", "agent", _agent_prompt_marker(), bt.TASK3_HIDDEN_TESTS, bt.TASK3_TOTAL, max_tokens=8192),
    Task("ttl_cache", "code", TTL_PROMPT, TTL_TESTS, 11, max_tokens=8192),
    Task("expr_eval", "code", EXPR_PROMPT, EXPR_TESTS, 12, max_tokens=8192),
    Task("toposort", "code", TOPO_PROMPT, TOPO_TESTS, 12, max_tokens=8192),
    Task("limiter_bugfix", "code", RL_PROMPT, RL_TESTS, 10, max_tokens=8192),
    Task("table_spec", "code", TABLE_PROMPT, TABLE_TESTS, 10, max_tokens=8192),
    Task("semver", "code", SEMVER_PROMPT, SEMVER_TESTS, 12, max_tokens=8192),
    Task("exec_plan_agent", "plan_exec", rw.plan_text("tint"), "", rw.HIDDEN["tint"][1], variant="tint"),
    Task("exec_plan_wiring", "plan_exec", rw.plan_text("undo"), "", rw.HIDDEN["undo"][1], variant="undo"),
    Task("make_plan_agent", "plan_make", rw.make_plan_prompt(), "", rw.MAKE_PLAN_TOTAL, roles=(1,)),
]


def tasks_for_role(role: int) -> list[Task]:
    return [t for t in TASKS if role in t.roles]

TASK_BY_NAME = {t.name: t for t in TASKS}
