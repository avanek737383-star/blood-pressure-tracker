import unittest

from lcd_ocr import _complete_vertical_labels, _digit_from_fills


class CompleteVerticalLabelsTests(unittest.TestCase):
    def test_infers_missing_top_label_from_two_lower_rows(self):
        labels = _complete_vertical_labels(
            None,
            {"x": 0.2, "y": 0.6},
            {"x": 0.21, "y": 0.4},
        )

        self.assertIsNotNone(labels)
        self.assertAlmostEqual(labels[0]["y"], 0.8)
        self.assertAlmostEqual(labels[1]["y"], 0.6)
        self.assertAlmostEqual(labels[2]["y"], 0.4)

    def test_refuses_to_infer_from_one_or_inconsistent_anchor(self):
        self.assertIsNone(_complete_vertical_labels(
            None,
            {"x": 0.2, "y": 0.6},
            None,
        ))
        self.assertIsNone(_complete_vertical_labels(
            {"x": 0.2, "y": 0.4},
            {"x": 0.2, "y": 0.6},
            None,
        ))


if __name__ == "__main__":
    unittest.main()


class DigitFromFillsTests(unittest.TestCase):
    # Fill order: (top, upper-right, lower-right, bottom, lower-left,
    # upper-left, middle). Vectors below are measured from real decodes.
    def test_glare_filled_segment_is_unreadable_not_a_nine(self):
        # Dec 7, 2026 misread: SYS "3" whose upper-left segment window
        # filled to 0.31 (glare) while every genuine segment measured
        # >= 0.81 full or <= 0.08 empty. The old 0.25 cutoff called the
        # marginal segment ON and produced a false 197 "Hypertensive
        # Crisis"; the digit must now be refused, not guessed.
        fills = (0.917, 0.860, 0.815, 0.912, 0.075, 0.308, 0.945)
        self.assertEqual(_digit_from_fills(fills), "?")

    def test_same_digit_with_segment_clearly_off_is_a_three(self):
        fills = (0.917, 0.860, 0.815, 0.912, 0.075, 0.050, 0.945)
        self.assertEqual(_digit_from_fills(fills), "3")

    def test_same_digit_with_segment_clearly_on_is_a_nine(self):
        fills = (0.917, 0.860, 0.815, 0.912, 0.075, 0.850, 0.945)
        self.assertEqual(_digit_from_fills(fills), "9")

    def test_clean_eight_and_marginal_middle(self):
        self.assertEqual(
            _digit_from_fills((0.95, 0.90, 0.88, 0.93, 0.87, 0.91, 0.96)), "8")
        self.assertEqual(
            _digit_from_fills((0.95, 0.90, 0.88, 0.93, 0.87, 0.91, 0.33)), "?")
