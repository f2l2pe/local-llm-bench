"""Tests for the model roster (models.json) loader and `add-model`."""

import json
import tempfile
import unittest
from pathlib import Path

import roster


class TestRoster(unittest.TestCase):
    def _write(self, td, data):
        p = Path(td) / "models.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_example_roster_is_valid(self):
        data = roster.load(roster.EXAMPLE_MODELS)
        self.assertTrue(data["models"])
        self.assertGreater(data["vram_cap_mib"], 0)

    def test_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write(td, {"models": [{"tag": "a", "repo": "o/r", "quant": "Q4_K_M"}]})
            m = roster.load(p)["models"][0]
            self.assertEqual((m["offload"], m["role"], m["priority"]), ("moe", 1, False))
            with self.assertRaises(roster.RosterError):
                roster.validate_entry({"tag": "a", "repo": "o/r", "quant": "Q4", "offload": "gpu"})
            with self.assertRaises(roster.RosterError):
                roster.validate_entry({"tag": "", "repo": "o/r", "quant": "Q4"})

    def test_duplicate_tags_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            e = {"tag": "a", "repo": "o/r", "quant": "Q4"}
            p = self._write(td, {"models": [e, e]})
            with self.assertRaises(roster.RosterError):
                roster.load(p)

    def test_add_model_creates_and_rejects_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "models.json"
            entry = {"tag": "x", "repo": "o/r", "quant": "Q8_0", "offload": "layers"}
            roster.add_model(entry, p)
            self.assertEqual(roster.load(p)["models"][0]["offload"], "layers")
            with self.assertRaises(roster.RosterError):
                roster.add_model(entry, p)


if __name__ == "__main__":
    unittest.main()
