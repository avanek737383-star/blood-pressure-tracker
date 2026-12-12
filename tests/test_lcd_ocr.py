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

    def test_marginal_segment_with_unique_digit_is_accepted(self):
        # Dec 12, 2026: DIA "75" read as "?5" -- the "7" upper-left
        # segment was glare-marginal, but both states of that segment
        # are still "7", so the digit is certain, not guessed.
        fills = (0.92, 0.88, 0.85, 0.06, 0.05, 0.31, 0.07)
        self.assertEqual(_digit_from_fills(fills), "7")

    def test_glare_bottom_segment_on_seven_is_rescued(self):
        # Dec 12, 2026 measured fills for DIA "7": bottom segment
        # glare-filled to 0.54 (genuine segments >= 0.66), pattern
        # 1111010 matches no digit; flipping the weak bottom segment
        # is the unique wide-margin rescue.
        fills = (0.83, 0.76, 0.78, 0.54, 0.0, 0.66, 0.02)
        self.assertEqual(_digit_from_fills(fills), "7")
