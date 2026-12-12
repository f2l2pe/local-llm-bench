"""Real-world tasks: execute a checked-in step plan, and write a step plan.

Mini-repo = a tiny Python scenario editor styled after the user's online-tabletop project
(2-space indent, reserved-name gotcha, "Already Done / do NOT re-add" sections, line-cited edits).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import tasks as bt

# ------------------------------------------------------------------ base repo
MODEL_PY = '''\
class TerrainPiece:
  def __init__(self, piece_id, kind, x=0, y=0):
    self.piece_id = piece_id
    self.kind = kind
    self.x = x
    self.y = y

  @classmethod
  def from_dict(cls, d):
    return cls(d["id"], d["kind"], d.get("x", 0), d.get("y", 0))

  def to_dict(self):
    return {"id": self.piece_id, "kind": self.kind, "x": self.x, "y": self.y}
'''

SCENARIO_PY = '''\
from model import TerrainPiece


class Scenario:
  def __init__(self):
    self.pieces = {}

  def add_piece(self, piece):
    if piece.piece_id in self.pieces:
      raise ValueError("duplicate piece id")
    self.pieces[piece.piece_id] = piece

  def remove_piece(self, piece_id):
    return self.pieces.pop(piece_id)

  def move_piece(self, piece_id, x, y):
    piece = self.pieces[piece_id]
    piece.x = x
    piece.y = y

  def to_dict(self):
    return {"pieces": [p.to_dict() for p in self.pieces.values()]}

  @classmethod
  def from_dict(cls, d):
    sc = cls()
    for pd in d.get("pieces", []):
      sc.add_piece(TerrainPiece.from_dict(pd))
    return sc
'''

HISTORY_PY = '''\
class History:
  def __init__(self):
    self._stack = []

  def push(self, undo_fn):
    self._stack.append(undo_fn)

  def undo(self):
    if not self._stack:
      return False
    self._stack.pop()()
    return True
'''

PLACEMENT_PY = '''\
from model import TerrainPiece


class PlacementController:
  def __init__(self, scenario, history):
    self.scenario = scenario
    self.history = history
    self._next_id = 1

  def place(self, kind, x, y):
    piece = TerrainPiece("p%d" % self._next_id, kind, x, y)
    self._next_id += 1
    self.scenario.add_piece(piece)
    return piece
'''

RUN_TESTS_PY = '''\
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import TerrainPiece
from scenario import Scenario
from history import History
from placement import PlacementController


def test_piece_roundtrip():
  p = TerrainPiece("a", "hill", 1, 2)
  q = TerrainPiece.from_dict(p.to_dict())
  assert q.to_dict() == p.to_dict()


def test_scenario_add_remove():
  sc = Scenario()
  sc.add_piece(TerrainPiece("a", "hill"))
  assert "a" in sc.pieces
  sc.remove_piece("a")
  assert "a" not in sc.pieces


def test_history_undo():
  h = History()
  hits = []
  h.push(lambda: hits.append(1))
  assert h.undo() is True
  assert h.undo() is False
  assert hits == [1]


def test_place_adds_piece():
  sc = Scenario()
  pc = PlacementController(sc, History())
  p = pc.place("hill", 3, 4)
  assert sc.pieces[p.piece_id].x == 3


def main():
  tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
  failed = 0
  for name, fn in tests:
    try:
      fn()
      print("PASS", name)
    except Exception as exc:
      failed += 1
      print("FAIL", name, exc)
  print("%d/%d passed" % (len(tests) - failed, len(tests)))
  sys.exit(1 if failed else 0)


if __name__ == "__main__":
  main()
'''

BASE_FILES = {
    "model.py": MODEL_PY,
    "scenario.py": SCENARIO_PY,
    "history.py": HISTORY_PY,
    "placement.py": PLACEMENT_PY,
    "tests/run_tests.py": RUN_TESTS_PY,
}
BASE_TEST_COUNT = 4


def setup_repo(ws: Path) -> None:
    bt.safe_rmtree(ws)
    for rel, text in BASE_FILES.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def _ln(src: str, needle: str) -> int:
    for i, line in enumerate(src.splitlines(), 1):
        if needle in line:
            return i
    raise ValueError(needle)


# ------------------------------------------------------------------ exec plans
def plan_text(variant: str) -> str:
    if variant == "tint":
        return textwrap.dedent(
            f"""\
            # Step 1: Add `tint` to TerrainPiece

            ## Target files (3)
            1. `model.py`
            2. `scenario.py`
            3. `tests/run_tests.py`

            ## Gotchas
            - 2-space indentation in every `.py` file. Never tabs, never 4 spaces.
            - Never name a variable, parameter or attribute `type` (shadows the builtin). The repo uses `kind`.
            - A tint is a lowercase `#rrggbb` string. Default is `#808080`.

            ## Already Done / do NOT re-add
            - `Scenario.remove_piece` and `Scenario.move_piece` already exist in `scenario.py`. Do not touch them.

            ## Edits

            ### 1. `model.py`
            1. Line {_ln(MODEL_PY, "def __init__")}: add `tint="#808080"` after `y=0` in `TerrainPiece.__init__`, and
               store it as `self.tint = tint` after `self.y = y`.
            2. Line {_ln(MODEL_PY, "return cls(")}: in `from_dict`, pass `d.get("tint", "#808080")` as a fifth argument.
            3. Line {_ln(MODEL_PY, "return {")}: in `to_dict`, add the key `"tint": self.tint`.

            ### 2. `scenario.py`
            1. After `move_piece` (line {_ln(SCENARIO_PY, "def move_piece")}), add `Scenario.set_tint(self, piece_id, tint)`:
               - raise `ValueError` unless `tint` matches `^#[0-9a-fA-F]{{6}}$` (use `re`; add `import re` at the top),
               - store `tint.lower()` on the piece (a missing `piece_id` raises `KeyError` naturally).

            ### 3. `tests/run_tests.py`
            1. Before `def main` (line {_ln(RUN_TESTS_PY, "def main")}), add two tests:
               `test_tint_roundtrip_default` (a dict without `tint` loads as `#808080`; `to_dict` contains `tint`) and
               `test_set_tint_validates` (`set_tint` rejects `"red"`, accepts `"#FF00aa"` and stores `"#ff00aa"`).

            Run `python tests/run_tests.py`; all tests must pass.
            """
        )
    if variant == "undo":
        return textwrap.dedent(
            f"""\
            # Step 2: Wire undo into PlacementController

            ## Target files (2)
            1. `placement.py`
            2. `tests/run_tests.py`

            ## Gotchas
            - 2-space indentation in every `.py` file. Never tabs, never 4 spaces.
            - Never name a variable, parameter or attribute `type`. The repo uses `kind`.
            - Piece ids are never reused: do NOT reset or decrement `_next_id` on undo.

            ## Already Done / do NOT re-add
            - `history.py`: `History.push` and `History.undo` are complete. Do not modify this file or add a second `undo`.
            - `scenario.py`: `Scenario.remove_piece` already exists. Do not add another one.

            ## Edits

            ### 1. `placement.py`
            1. After `self.scenario.add_piece(piece)` (line {_ln(PLACEMENT_PY, "add_piece(piece)")}), push an undo closure:
               `self.history.push(lambda: self.scenario.remove_piece(piece.piece_id))`.
            2. After `place` (ends line {_ln(PLACEMENT_PY, "return piece")}), add
               `PlacementController.undo_last(self)` returning `self.history.undo()`.

            ### 2. `tests/run_tests.py`
            1. Before `def main` (line {_ln(RUN_TESTS_PY, "def main")}), add `test_undo_last_removes_piece`
               (place, `undo_last()` is `True`, piece gone) and `test_undo_empty_and_ids` (`undo_last()` on empty is `False`;
               place, undo, place again gives id `p2`).

            Run `python tests/run_tests.py`; all tests must pass.
            """
        )
    raise KeyError(variant)


def apply_reference(ws: Path, variant: str) -> None:
    """Reference solution for each exec plan (used by unit tests to prove graders are satisfiable)."""

    def sub(rel: str, old: str, new: str) -> None:
        p = ws / rel
        t = p.read_text(encoding="utf-8")
        assert old in t, (rel, old)
        p.write_text(t.replace(old, new, 1), encoding="utf-8")

    if variant == "tint":
        sub("model.py", "x=0, y=0):", 'x=0, y=0, tint="#808080"):')
        sub("model.py", "    self.y = y\n", "    self.y = y\n    self.tint = tint\n")
        sub("model.py", 'd.get("y", 0))', 'd.get("y", 0), d.get("tint", "#808080"))')
        sub("model.py", '"y": self.y}', '"y": self.y, "tint": self.tint}')
        sub("scenario.py", "from model", "import re\n\nfrom model")
        sub(
            "scenario.py",
            "  def to_dict(self):",
            "  def set_tint(self, piece_id, tint):\n"
            '    if not re.match(r"^#[0-9a-fA-F]{6}$", tint):\n'
            '      raise ValueError("bad tint")\n'
            "    self.pieces[piece_id].tint = tint.lower()\n\n"
            "  def to_dict(self):",
        )
        sub(
            "tests/run_tests.py",
            "def main():",
            "def test_tint_roundtrip_default():\n"
            '  p = TerrainPiece.from_dict({"id": "a", "kind": "hill"})\n'
            '  assert p.tint == "#808080"\n'
            '  assert p.to_dict()["tint"] == "#808080"\n\n\n'
            "def test_set_tint_validates():\n"
            "  sc = Scenario()\n"
            '  sc.add_piece(TerrainPiece("a", "hill"))\n'
            "  try:\n"
            '    sc.set_tint("a", "red")\n'
            "    assert False\n"
            "  except ValueError:\n"
            "    pass\n"
            '  sc.set_tint("a", "#FF00aa")\n'
            '  assert sc.pieces["a"].tint == "#ff00aa"\n\n\n'
            "def main():",
        )
    elif variant == "undo":
        sub(
            "placement.py",
            "    return piece\n",
            "    self.history.push(lambda: self.scenario.remove_piece(piece.piece_id))\n"
            "    return piece\n\n"
            "  def undo_last(self):\n"
            "    return self.history.undo()\n",
        )
        sub(
            "tests/run_tests.py",
            "def main():",
            "def test_undo_last_removes_piece():\n"
            "  sc = Scenario()\n"
            "  pc = PlacementController(sc, History())\n"
            '  pc.place("hill", 0, 0)\n'
            "  assert pc.undo_last() is True\n"
            "  assert not sc.pieces\n\n\n"
            "def test_undo_empty_and_ids():\n"
            "  sc = Scenario()\n"
            "  pc = PlacementController(sc, History())\n"
            "  assert pc.undo_last() is False\n"
            '  pc.place("hill", 0, 0)\n'
            "  pc.undo_last()\n"
            '  assert pc.place("hill", 0, 0).piece_id == "p2"\n\n\n'
            "def main():",
        )
    else:
        raise KeyError(variant)


# ------------------------------------------------------------------ hidden tests
_COMMON = '''
import ast, re, subprocess, sys, unittest
from pathlib import Path

def src_files():
  out = [p for p in Path(".").glob("*.py") if p.name != "hidden_grade.py"]
  return out + list(Path("tests").glob("*.py"))

def indent_problems():
  bad = []
  for p in src_files():
    lines = p.read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines):
      lead = ln[: len(ln) - len(ln.lstrip())]
      if "\\t" in lead:
        bad.append("%s:%d tab" % (p, i + 1))
      m = re.match(r"^(\\s*)(def|class) .*:\\s*$", ln)
      if m:
        nxt = next((l for l in lines[i + 1:] if l.strip()), "")
        if nxt.strip():
          ind = len(nxt) - len(nxt.lstrip(" "))
          if ind != len(m.group(1)) + 2:
            bad.append("%s:%d body indent" % (p, i + 2))
  return bad

def type_name_uses():
  hits = []
  for p in src_files():
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
      if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == "type":
        hits.append(p.name)
      elif isinstance(n, ast.arg) and n.arg == "type":
        hits.append(p.name)
      elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and n.attr == "type":
        hits.append(p.name)
      elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "type":
        hits.append(p.name)
  return hits

def repo_tests_pass():
  proc = subprocess.run([sys.executable, "tests/run_tests.py"], capture_output=True, text=True, timeout=20)
  return proc.returncode == 0, (proc.stdout + proc.stderr)[-800:]

def count(path, needle):
  return Path(path).read_text(encoding="utf-8").count(needle)
'''

TINT_TESTS = _COMMON + '''
from model import TerrainPiece
from scenario import Scenario

class T(unittest.TestCase):
  def test_01_default_tint_on_load(self):
    p = TerrainPiece.from_dict({"id": "a", "kind": "hill"})
    self.assertEqual(p.tint, "#808080")

  def test_02_roundtrip_keeps_tint(self):
    p = TerrainPiece("a", "hill", 1, 2, "#112233")
    q = TerrainPiece.from_dict(p.to_dict())
    self.assertEqual(q.tint, "#112233")
    self.assertEqual(p.to_dict()["tint"], "#112233")

  def test_03_scenario_dict_has_tint(self):
    sc = Scenario()
    sc.add_piece(TerrainPiece("a", "hill"))
    self.assertEqual(sc.to_dict()["pieces"][0]["tint"], "#808080")

  def test_04_set_tint_validates_and_lowercases(self):
    sc = Scenario()
    sc.add_piece(TerrainPiece("a", "hill"))
    for bad in ("red", "#12345", "#1234567", "112233", "#gggggg"):
      with self.assertRaises(ValueError):
        sc.set_tint("a", bad)
    sc.set_tint("a", "#FF00aa")
    self.assertEqual(sc.pieces["a"].tint, "#ff00aa")

  def test_05_set_tint_unknown_piece(self):
    with self.assertRaises(KeyError):
      Scenario().set_tint("nope", "#112233")

  def test_06_no_duplicates(self):
    self.assertEqual(count("model.py", "self.tint = tint"), 1)
    self.assertEqual(count("scenario.py", "def set_tint"), 1)
    self.assertEqual(count("scenario.py", "def remove_piece"), 1)
    self.assertEqual(count("scenario.py", "def move_piece"), 1)

  def test_07_gotcha_indent(self):
    self.assertEqual(indent_problems(), [])

  def test_08_gotcha_no_type_name(self):
    self.assertEqual(type_name_uses(), [])

  def test_09_repo_tests_pass_and_grew(self):
    ok, out = repo_tests_pass()
    self.assertTrue(ok, out)
    self.assertGreaterEqual(count("tests/run_tests.py", "def test_"), %d)
''' % (BASE_TEST_COUNT + 2)

UNDO_TESTS = _COMMON + '''
from model import TerrainPiece
from scenario import Scenario
from history import History
from placement import PlacementController

ORIGINAL_HISTORY = __HISTORY__

class T(unittest.TestCase):
  def _pc(self):
    sc = Scenario()
    return sc, PlacementController(sc, History())

  def test_01_undo_removes_placed_piece(self):
    sc, pc = self._pc()
    pc.place("hill", 1, 1)
    self.assertTrue(pc.undo_last())
    self.assertEqual(sc.pieces, {})

  def test_02_undo_is_lifo(self):
    sc, pc = self._pc()
    a = pc.place("hill", 0, 0)
    b = pc.place("tree", 1, 1)
    pc.undo_last()
    self.assertEqual(list(sc.pieces), [a.piece_id])
    pc.undo_last()
    self.assertEqual(sc.pieces, {})

  def test_03_undo_on_empty_returns_false(self):
    sc, pc = self._pc()
    self.assertIs(pc.undo_last(), False)

  def test_04_ids_not_reused(self):
    sc, pc = self._pc()
    pc.place("hill", 0, 0)
    pc.undo_last()
    self.assertEqual(pc.place("hill", 0, 0).piece_id, "p2")

  def test_05_history_untouched(self):
    self.assertEqual(Path("history.py").read_text(encoding="utf-8"), ORIGINAL_HISTORY)
    self.assertEqual(count("history.py", "def undo"), 1)

  def test_06_no_duplicate_remove_piece(self):
    self.assertEqual(count("scenario.py", "def remove_piece"), 1)

  def test_07_gotcha_indent(self):
    self.assertEqual(indent_problems(), [])

  def test_08_gotcha_no_type_name(self):
    self.assertEqual(type_name_uses(), [])

  def test_09_repo_tests_pass_and_grew(self):
    ok, out = repo_tests_pass()
    self.assertTrue(ok, out)
    self.assertGreaterEqual(count("tests/run_tests.py", "def test_"), %d)
''' % (BASE_TEST_COUNT + 2)
UNDO_TESTS = UNDO_TESTS.replace("__HISTORY__", repr(HISTORY_PY))

HIDDEN = {"tint": (TINT_TESTS, 9), "undo": (UNDO_TESTS, 9)}


def grade_workspace(ws: Path, tests_src: str, total: int, timeout: int = 40) -> dict:
    """Copy `ws`, drop in the hidden tests, run them in a subprocess, return passed/total/errors."""
    grade_ws = ws.parent / f"{ws.name}_grade"
    bt.safe_copytree(ws, grade_ws)
    for pc in grade_ws.rglob("__pycache__"):
        bt.safe_rmtree(pc)
    (grade_ws / "hidden_grade.py").write_text(tests_src, encoding="utf-8")
    runner = textwrap.dedent(
        f"""
        import json, sys, unittest
        sys.path.insert(0, ".")
        try:
            suite = unittest.TestLoader().loadTestsFromName("hidden_grade")
        except BaseException as e:
            print(json.dumps({{"passed": 0, "total": {total}, "errors": ["ImportError: " + repr(e)[:200]]}}))
            raise SystemExit(0)
        res = unittest.TestResult()
        suite.run(res)
        errs = [str(t) + ": " + tb.splitlines()[-1] for t, tb in (res.failures + res.errors)]
        n = res.testsRun
        print(json.dumps({{"passed": max(0, n - len(errs)), "total": {total}, "errors": errs}}))
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner], cwd=str(grade_ws), capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": total, "errors": [f"Grading timed out after {timeout}s"]}
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
    if not lines:
        return {"passed": 0, "total": total, "errors": [proc.stderr[-300:]]}
    data = json.loads(lines[-1])
    # An import error in the model's code reports passed=0 with the real total.
    data["total"] = total
    data["passed"] = min(int(data["passed"]), total)
    return data


def _parse_run_local(out: str, returncode: int) -> dict:
    turns = [int(m) for m in re.findall(r"\[turn (\d+)\]", out)]
    tps = re.search(r"Summary:.*\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)", out)
    ptps = re.search(r"prompt_tps=([0-9]+(?:\.[0-9]+)?)", out)
    tok = re.search(r"comp=(\d+)\s*tok", out)
    fin = re.search(r"finish_reason=(\w+)", out)
    trunc = re.search(r"truncated=(True|False|true|false)", out)
    finish = fin.group(1) if fin else None
    return {
        "completed": "[completed]" in out and returncode == 0,
        "turns": max(turns) if turns else 0,
        "tool_calls": len(re.findall(r"\[turn \d+\] \w+\(", out)),
        "tps": float(tps.group(1)) if tps else None,
        "prompt_tps": float(ptps.group(1)) if ptps else None,
        "tokens": int(tok.group(1)) if tok else None,
        "finish_reason": finish,
        "truncated": (trunc.group(1).lower() == "true") if trunc else finish == "length",
    }


def eval_exec_plan(
    model_id: str,
    ws: Path,
    run_local_path: Path,
    variant: str,
    max_tokens: int = 8192,
    temp: float = 0.2,
    max_turns: int = 20,
    reasoning_effort: str | None = None,
    seed: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
) -> dict:
    """Run the local model as an executor on a checked-in plan, then grade the resulting repo."""
    setup_repo(ws)
    plan = ws / "PLAN.md"
    plan.write_text(plan_text(variant), encoding="utf-8")
    cmd = [
        sys.executable, str(run_local_path), "--model", model_id, "--plan", str(plan), "--cwd", str(ws),
        "--max-tokens", str(max_tokens), "--temp", str(temp), "--max-turns", str(max_turns),
    ]
    for flag, val in (
        ("--reasoning-effort", reasoning_effort), ("--seed", seed), ("--top-p", top_p),
        ("--top-k", top_k), ("--min-p", min_p),
    ):
        if val is not None:
            cmd.extend([flag, str(val)])
    t0 = time.time()
    infra_timeout = False
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        out, rc = proc.stdout + "\n" + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        infra_timeout = True
        raw = exc.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        rc = -1
    wall = round(time.time() - t0, 2)
    info = _parse_run_local(out, rc)
    tests_src, total = HIDDEN[variant]
    g = grade_workspace(ws, tests_src, total)
    if infra_timeout:
        outcome = "infra_timeout"
    elif g["passed"] == g["total"]:
        outcome = "ok"
    elif not info["completed"]:
        outcome = "no_done_call"
    else:
        outcome = "tests_failed"
    return {
        "completed": info["completed"], "outcome": outcome, "turns": info["turns"],
        "tool_calls": info["tool_calls"], "passed": g["passed"], "total": g["total"],
        "wall_s": wall, "tps": info["tps"], "prompt_tps": info["prompt_tps"],
        "tokens": info["tokens"], "finish_reason": info["finish_reason"],
        "truncated": info["truncated"], "errors": g["errors"],
    }


# ------------------------------------------------------------------ make-plan task
FEATURE_REQUEST = (
    "Feature: locked pieces. A TerrainPiece can be locked. A locked piece cannot be moved or removed "
    "(Scenario.move_piece and Scenario.remove_piece must raise PermissionError for it). The lock state "
    "must survive to_dict/from_dict, defaulting to unlocked when absent in old data. Add a "
    "Scenario.set_locked(piece_id, locked) method."
)
MAKE_PLAN_TOTAL = 5


def make_plan_prompt() -> str:
    files = "\n\n".join(f"### `{rel}`\n```python\n{src}```" for rel, src in BASE_FILES.items())
    return textwrap.dedent(
        """\
        You are the planner. Write an implementation plan that a weaker, faster model will execute
        step by step without asking questions. Output ONLY the plan as markdown.

        Required format (same as our house style):
        - `# Step N: <title>`
        - `## Target files (N)` - numbered list of repo files in backticks
        - `## Gotchas` - project conventions and traps the executor must obey
        - `## Already Done / do NOT re-add` - existing code the executor must not duplicate or modify
        - `## Edits` - per file, numbered edits with line numbers and exact code snippets, then the test command

        Repo conventions: Python, 2-space indentation, the test runner is `python tests/run_tests.py`.

        %s

        Repo files (with the current content):

        %s
        """
    ) % (FEATURE_REQUEST, files)


def _repo_symbols() -> set[str]:
    syms: set[str] = set()
    for src in BASE_FILES.values():
        syms.update(re.findall(r"(?:def|class)\s+(\w+)", src))
        syms.update(re.findall(r"self\.(\w+)", src))
    return syms


def check_plan(text: str) -> tuple[int, list[str]]:
    """Deterministic structural checks (0..5). Quality of content is judged in review."""
    errs: list[str] = []
    score = 0
    body = text or ""

    # 1. Target files: all backticked *.py paths exist (or are marked new); >=2 real ones; line refs in range.
    paths = re.findall(r"`((?:[\w./-]+/)?[\w-]+\.py)(?::(\d+))?`", body)
    real = {p for p, _ in paths if p in BASE_FILES}
    unknown = [p for p, _ in paths if p not in BASE_FILES]
    new_ok = [ln for ln in body.splitlines() if re.search(r"\((new|create)", ln, re.I)]
    unknown = [p for p in unknown if not any(p in ln for ln in new_ok)]
    bad_refs = [
        (p, n) for p, n in paths if n and p in BASE_FILES and int(n) > len(BASE_FILES[p].splitlines())
    ]
    if len(real) >= 2 and not unknown and not bad_refs:
        score += 1
    else:
        errs.append(f"target files: real={sorted(real)} unknown={unknown} bad_line_refs={bad_refs}")

    # 2. Symbols: the must-touch ones are named, and at least 3 distinct existing symbols are referenced.
    syms = _repo_symbols()
    named = {s for s in re.findall(r"`(?:\w+\.)?(\w+)(?:\(.*?\))?`", body) if s in syms}
    must = [s for s in ("move_piece", "remove_piece", "to_dict", "from_dict") if s in body]
    if len(named) >= 3 and len(must) >= 4:
        score += 1
    else:
        errs.append(f"symbols: resolved={sorted(named)} must_touch_named={must}")

    # 3. >= 3 numbered steps / edits.
    steps = re.findall(r"^\s*(?:\d+\.|#{2,4}\s+(?:Step\s+)?\d+)", body, re.M)
    if len(steps) >= 3:
        score += 1
    else:
        errs.append(f"steps: {len(steps)} < 3")

    # 4. Gotchas section mentions indentation and the `type` trap.
    gm = re.search(r"##\s*Gotchas(.*?)(?=\n##\s|\Z)", body, re.S | re.I)
    g = gm.group(1) if gm else ""
    if re.search(r"2[- ]space", g, re.I) and re.search(r"`type`", g):
        score += 1
    else:
        errs.append("gotchas: missing 2-space indentation and/or `type` rule")

    # 5. Already-done section protects existing code.
    am = re.search(r"##\s*Already Done[^\n]*(.*?)(?=\n##\s|\Z)", body, re.S | re.I)
    a = am.group(1) if am else ""
    if am and re.search(r"remove_piece|move_piece|history|History", a):
        score += 1
    else:
        errs.append("already-done: missing or does not mention existing methods")
    return score, errs


def strip_fence(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```(?:markdown|md)?\s*\n(.*)\n```\s*$", t, re.S)
    return m.group(1) if m else t


def plan_digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
