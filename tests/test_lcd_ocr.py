import unittest

from lcd_ocr import _complete_vertical_labels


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
