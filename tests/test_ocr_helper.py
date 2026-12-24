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


class VoteReadingTests(unittest.TestCase):
    # Dec 24, 2026 photo: labels hidden by blur/cable, digits read
    # across scales (full-frame SYS+DIA, center crop all three).
    def test_multiscale_vote_completes_reading(self):
        groups = [
            (142, 0.75, 0.42, 0.45, 0.09),
            (81, 0.65, 0.52, 0.47, 0.08),
            (142, 0.65, 0.43, 0.45, 0.09),
            (81, 0.66, 0.53, 0.47, 0.08),
            (61, 0.58, 0.60, 0.48, 0.06),
        ]
        self.assertEqual(
            ocr_helper._vote_reading(groups),
            {"systolic": 142, "diastolic": 81, "pulse": 61})

    def test_repeat_reads_outvote_one_off_garble(self):
        groups = [
            (142, 0.7, 0.42, 0.45, 0.09),
            (142, 0.6, 0.42, 0.45, 0.09),
            (148, 0.9, 0.42, 0.45, 0.09),
            (81, 0.65, 0.52, 0.47, 0.08),
        ]
        self.assertEqual(ocr_helper._vote_reading(groups)["systolic"], 142)

    def test_lone_low_group_not_prefilled_as_sys(self):
        self.assertEqual(
            ocr_helper._vote_reading([(61, 0.9, 0.62, 0.48, 0.06)]), {})

    def test_implausible_pair_refused(self):
        groups = [(99, 0.9, 0.42, 0.45, 0.09), (96, 0.9, 0.52, 0.47, 0.08)]
        self.assertEqual(ocr_helper._vote_reading(groups), {})

    def test_sys_value_rejected_as_pulse(self):
        # Dec 24, 2026 live garble: 142 (SYS) assigned to PULSE.
        groups = [(81, 0.65, 0.52, 0.47, 0.08), (142, 0.75, 0.62, 0.48, 0.09)]
        reading = ocr_helper._vote_reading(groups)
        self.assertNotEqual(reading.get("pulse"), 142)
