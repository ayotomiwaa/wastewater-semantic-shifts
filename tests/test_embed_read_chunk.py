"""Unit tests for the unified read embedding helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
SCRIPT_PATH = SCRIPTS_DIR / "05_embed_read_chunk.py"
SPEC = importlib.util.spec_from_file_location("embed_read_chunk", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ExplicitForwardModel:
    def forward(self, input_ids, attention_mask=None):
        return input_ids, attention_mask


class KeywordForwardModel:
    def forward(self, input_ids, **kwargs):
        return input_ids, kwargs


class FilterModelInputsTests(unittest.TestCase):
    def test_drops_unsupported_tokenizer_output(self) -> None:
        encoded = {
            "input_ids": object(),
            "attention_mask": object(),
            "token_type_ids": object(),
        }
        filtered = MODULE.filter_model_inputs(ExplicitForwardModel(), encoded)
        self.assertEqual(
            set(filtered),
            {"input_ids", "attention_mask"},
        )

    def test_preserves_inputs_when_forward_accepts_kwargs(self) -> None:
        encoded = {
            "input_ids": object(),
            "attention_mask": object(),
            "token_type_ids": object(),
        }
        filtered = MODULE.filter_model_inputs(KeywordForwardModel(), encoded)
        self.assertEqual(filtered, encoded)


if __name__ == "__main__":
    unittest.main()
