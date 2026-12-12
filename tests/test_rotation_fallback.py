import unittest

import server


class ReadingPlausibilityTests(unittest.TestCase):
    def test_accepts_normal_reading(self):
        self.assertTrue(server.reading_is_acceptable(
            {"systolic": 131, "diastolic": 76, "pulse": 66}))

    def test_rejects_inverted_digit_garble(self):
        # The Dec 2, 2026 upside-down photo: 99/96 has a pulse pressure of 3,
        # which no real reading has — it must trigger the rotation retry.
        self.assertFalse(server.reading_is_acceptable(
            {"systolic": 99, "diastolic": 96, "pulse": None}))

    def test_rejects_missing_dia_ge_sys_and_out_of_range(self):
        self.assertFalse(server.reading_is_acceptable(
            {"systolic": None, "diastolic": 80, "pulse": 60}))
        self.assertFalse(server.reading_is_acceptable(
            {"systolic": 80, "diastolic": 96, "pulse": 60}))
        self.assertFalse(server.reading_is_acceptable(
            {"systolic": 300, "diastolic": 80, "pulse": 60}))
        self.assertFalse(server.reading_is_acceptable(
            {"systolic": 120, "diastolic": 200, "pulse": 60}))

    def test_complete_plausible_outranks_garbled_pair(self):
        garbled = server.score_reading({"systolic": 99, "diastolic": 96, "pulse": None})
        rotated = server.score_reading({"systolic": 131, "diastolic": 76, "pulse": 66})
        rotated_no_pulse = server.score_reading({"systolic": 131, "diastolic": 76, "pulse": None})
        self.assertGreater(rotated, garbled)
        self.assertGreater(rotated_no_pulse, garbled)

    def test_implausible_complete_does_not_outrank_correct_partial(self):
        # Dec 12, 2026: rotation garble 143/143/75 must not beat the
        # correct partial 143/-/63 just for having DIA filled in.
        garbled = server.score_reading({"systolic": 143, "diastolic": 143, "pulse": 75})
        partial = server.score_reading({"systolic": 143, "diastolic": None, "pulse": 63})
        self.assertGreater(partial, garbled)

    def test_fallback_leaves_good_reading_untouched(self):
        good = {"systolic": 131, "diastolic": 76, "pulse": 66, "raw_lines": []}
        result = server.apply_rotation_fallback(good, "/nonexistent/photo.jpg")
        self.assertEqual(result["systolic"], 131)
        self.assertEqual(result["diastolic"], 76)
        self.assertEqual(result["pulse"], 66)

    def test_fallback_degrades_gracefully_without_image(self):
        garbled = {"systolic": 99, "diastolic": 96, "pulse": None, "raw_lines": []}
        result = server.apply_rotation_fallback(garbled, "/nonexistent/photo.jpg")
        self.assertEqual(result["systolic"], 99)
        self.assertEqual(result["diastolic"], 96)


def _obs(text, x, y, h):
    return {"text": text, "x": x, "y": y, "height": h, "confidence": 0.9}


class DisplayCropParseTests(unittest.TestCase):
    def test_assigns_groups_left_to_right_with_split_sys(self):
        # The real Dec 2, 2026 rotated-photo crop: Vision split SYS into
        # '13 1%', DIA sits on the top row, PULSE bottom-right.
        ocr = {"observations": [
            _obs("13 1%", 0.08, 0.10, 0.34),
            _obs("76", 0.52, 0.55, 0.26),
            _obs("66", 0.74, 0.10, 0.22),
        ]}
        self.assertEqual(
            server._parse_display_crop(ocr),
            {"systolic": 131, "diastolic": 76, "pulse": 66},
        )

    def test_label_columns_identify_a_missing_sys(self):
        # SYS unread in this framing: the two surviving groups must land on
        # DIA and PULSE by their label columns, not shift into SYS/DIA.
        ocr = {"observations": [
            _obs("76", 0.374, 0.15, 0.31),
            _obs("66", 0.549, 0.19, 0.23),
        ]}
        result = server._parse_display_crop(
            ocr, label_xs=[0.326, 0.396, 0.458], crop_x0=0.276, crop_w=0.387)
        self.assertEqual(result, {"diastolic": 76, "pulse": 66})

    def test_two_groups_fall_back_to_left_to_right(self):
        ocr = {"observations": [
            _obs("131", 0.08, 0.10, 0.34),
            _obs("76", 0.52, 0.55, 0.26),
        ]}
        self.assertEqual(
            server._parse_display_crop(ocr),
            {"systolic": 131, "diastolic": 76},
        )

    def test_single_group_is_not_assigned(self):
        ocr = {"observations": [_obs("76", 0.52, 0.55, 0.26)]}
        self.assertEqual(server._parse_display_crop(ocr), {})


class SanitizeReadingTests(unittest.TestCase):
    def test_clears_dia_duplicating_sys(self):
        # The Dec 3, 2026 rotated-photo bug: the 90-degree pass slotted the
        # SYS digits into DIA (128/128), which the UI staged as a crisis.
        parsed = {"systolic": 128, "diastolic": 128, "pulse": 53}
        result = server.sanitize_reading(parsed)
        self.assertEqual(result["systolic"], 128)
        self.assertIsNone(result["diastolic"])
        self.assertEqual(result["pulse"], 53)

    def test_clears_out_of_range_dia(self):
        parsed = {"systolic": 120, "diastolic": 200, "pulse": 60}
        self.assertIsNone(server.sanitize_reading(parsed)["diastolic"])

    def test_keeps_plausible_reading(self):
        parsed = {"systolic": 128, "diastolic": 76, "pulse": 53}
        result = server.sanitize_reading(parsed)
        self.assertEqual(result["diastolic"], 76)


if __name__ == "__main__":
    unittest.main()
