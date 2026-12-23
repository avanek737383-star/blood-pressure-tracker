import unittest

import ocr_helper


class ToRawMappingTests(unittest.TestCase):
    def test_identity_and_flips(self):
        self.assertEqual(ocr_helper._to_raw(0.2, 0.3, 1), (0.2, 0.3))
        self.assertEqual(ocr_helper._to_raw(0.2, 0.3, 3), (0.8, 0.7))

    def test_orientation_6_iphone_portrait(self):
        # Upright top-left maps to raw bottom-left for orientation 6.
        self.assertEqual(ocr_helper._to_raw(0.0, 0.0, 6), (0.0, 1.0))
        self.assertEqual(ocr_helper._to_raw(1.0, 1.0, 6), (1.0, 0.0))

    def test_orientation_8(self):
        self.assertEqual(ocr_helper._to_raw(0.0, 0.0, 8), (1.0, 0.0))


class LabelCanonicalizationTests(unittest.TestCase):
    def test_unambiguous_variants(self):
        self.assertEqual(ocr_helper._canonical_text("Svs"), "SYS")
        self.assertEqual(ocr_helper._canonical_text("ULSE"), "PULSE")
        self.assertEqual(ocr_helper._canonical_text("DIA"), "DIA")

    def test_ambiguous_short_forms_left_alone(self):
        self.assertEqual(ocr_helper._canonical_text("SY"), "SY")
        self.assertEqual(ocr_helper._canonical_text("YS"), "YS")

    def test_label_count(self):
        words = [{"text": t} for t in ("SYS", "mmHg", "PULSE", "START")]
        self.assertEqual(ocr_helper._label_count(words), 2)


if __name__ == "__main__":
    unittest.main()
