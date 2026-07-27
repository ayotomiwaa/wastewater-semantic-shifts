"""Unit tests for model input transformations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from model_inputs import (  # noqa: E402
    kmer_vocabulary,
    normalized_kmer_frequencies,
    sequence_to_kmers,
)


class ModelInputTests(unittest.TestCase):
    def test_sequence_to_overlapping_kmers(self) -> None:
        self.assertEqual(sequence_to_kmers("ACGTA", 3), "ACG CGT GTA")

    def test_kmer_vocabulary_order(self) -> None:
        vocabulary = kmer_vocabulary(2)
        self.assertEqual(len(vocabulary), 16)
        self.assertEqual(vocabulary[:4], ("AA", "AC", "AG", "AT"))
        self.assertEqual(vocabulary[-1], "TT")

    def test_normalized_kmer_frequencies(self) -> None:
        vocabulary = kmer_vocabulary(2)
        frequencies = normalized_kmer_frequencies("AAAA", vocabulary)
        self.assertAlmostEqual(sum(frequencies), 1.0)
        self.assertEqual(frequencies[vocabulary.index("AA")], 1.0)

    def test_ambiguous_windows_are_excluded(self) -> None:
        vocabulary = kmer_vocabulary(2)
        frequencies = normalized_kmer_frequencies("AANA", vocabulary)
        self.assertEqual(frequencies[vocabulary.index("AA")], 1.0)


if __name__ == "__main__":
    unittest.main()
