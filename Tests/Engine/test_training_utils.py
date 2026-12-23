from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
from text_norm import compute_wer_cer, normalize_polish


class TrainingUtilsTests(unittest.TestCase):
    def test_normalize_polish_accepts_diacritics_and_strips_punctuation(self):
        self.assertEqual(
            normalize_polish("Cześć! Czy możemy przełożyć spotkanie na piątek?"),
            "cześć czy możemy przełożyć spotkanie na piątek",
        )
        self.assertEqual(
            normalize_polish("Łódź, Gdańsk — źródło żółć."),
            "łódź gdańsk źródło żółć",
        )

    def test_normalize_polish_rejects_digits_tags_and_foreign_scripts(self):
        for bad in [
            "",
            "ok",
            "[muzyka] dzień dobry",
            "spotkanie o 15:30 w piątek",
            "привет как дела",
            "to jest (śmiech) zabawne",
        ]:
            with self.subTest(bad=bad):
                self.assertIsNone(normalize_polish(bad))

    def test_wer_cer(self):
        wer, cer = compute_wer_cer(["dzień dobry wszystkim"], ["dzień dobry wszystkim"])
        self.assertEqual((wer, cer), (0.0, 0.0))
        wer, cer = compute_wer_cer(["ala ma kota"], ["ala ma psa"])
        self.assertAlmostEqual(wer, 1 / 3, places=4)
        self.assertGreater(cer, 0.0)
