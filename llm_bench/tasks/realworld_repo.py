"""Mini-repo fixture, reference solution, and plan-execution instructions for realworld tasks."""

from __future__ import annotations

import textwrap
from pathlib import Path

from llm_bench.tasks import sandbox as bt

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
