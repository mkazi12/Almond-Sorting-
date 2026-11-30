"""Headless rules for SCRUM-99 threshold filtering and SCRUM-100 class visibility."""

import unittest

from app.detection_filter import (
    class_counts, filter_detections, format_threshold, passes_threshold, threshold_steps,
)
from app.inference import Detection, InferenceResult


def fixture_result():
    # Below, equal to and above a 0.50 threshold, across two classes.
    return InferenceResult(100, 60, .25, (
        Detection(17, .49, (1, 1, 10, 10)),
        Detection(17, .50, (20, 1, 30, 10)),
        Detection(17, .51, (40, 1, 50, 10)),
        Detection(21, .90, (60, 1, 70, 10)),
        Detection(21, .25, (80, 1, 90, 10)),
    ))


class ThresholdStepTests(unittest.TestCase):
    def test_minimum_is_saved_floor_and_maximum_is_one(self):
        for floor in (0.0, .25, .29, .333, .999, 1.0):
            with self.subTest(floor=floor):
                steps = threshold_steps(floor)
                self.assertEqual(steps[0], floor)
                self.assertEqual(steps[-1], 1.0)
                self.assertTrue(all(step >= floor for step in steps))
                self.assertEqual(list(steps), sorted(set(steps)), "steps must be unique and ascending")

    def test_floating_point_floor_is_not_duplicated(self):
        # 0.29 * 100 == 28.999999999999996 in binary floating point.
        steps = threshold_steps(.29)
        self.assertEqual(steps[:3], (.29, .30, .31))
        self.assertEqual(len(steps), 72)

    def test_off_grid_floor_is_kept_exactly_then_hundredths(self):
        self.assertEqual(threshold_steps(.333)[:3], (.333, .34, .35))
        self.assertEqual(threshold_steps(1.0), (1.0,))
        self.assertEqual(len(threshold_steps(0.0)), 101)

    def test_invalid_floor_rejected(self):
        for floor in (-.1, 1.1, float("nan"), True):
            with self.subTest(floor=floor), self.assertRaises(ValueError):
                threshold_steps(floor)

    def test_display_text_parses_back_to_the_rule_value(self):
        for floor in (.25, .29, .333, .1 + .2, 0.0):
            for value in threshold_steps(floor):
                with self.subTest(value=value):
                    self.assertEqual(float(format_threshold(value)), value)
        self.assertEqual(format_threshold(.3), "0.30")
        self.assertEqual(format_threshold(.333), "0.333")


class FilterTests(unittest.TestCase):
    def test_inclusive_threshold_keeps_equal_score(self):
        result = fixture_result()
        visible = filter_detections(result, threshold=.50)
        self.assertEqual([d.confidence for d in visible.detections], [.50, .51, .90])
        self.assertTrue(passes_threshold(.5, .5))
        self.assertFalse(passes_threshold(.49999, .5))

    def test_floor_shows_every_saved_detection(self):
        result = fixture_result()
        self.assertEqual(filter_detections(result, threshold=.25).detections, result.detections)

    def test_threshold_below_floor_or_above_one_is_rejected(self):
        result = fixture_result()
        for threshold in (.24, -1, 1.01):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                filter_detections(result, threshold=threshold)

    def test_class_visibility_is_combined_with_threshold(self):
        result = fixture_result()
        only_17 = filter_detections(result, threshold=.50, visible_class_ids={17})
        self.assertEqual([d.category_id for d in only_17.detections], [17, 17])
        none = filter_detections(result, threshold=.25, visible_class_ids=())
        self.assertEqual(none.detections, ())
        self.assertEqual(none.confidence_floor, .25)

    def test_filtering_never_mutates_or_copies_raw_records(self):
        result = fixture_result()
        before = result.detections
        visible = filter_detections(result, threshold=.9, visible_class_ids={21})
        self.assertEqual(result.detections, before)
        self.assertIs(visible.detections[0], before[3])
        self.assertEqual(len(result.detections), 5)

    def test_counts_include_zero_classes(self):
        result = fixture_result()
        visible = filter_detections(result, threshold=.95)
        self.assertEqual(class_counts(visible, {17: "Almond", 21: "Shell", 30: "Stone"}),
                         {17: 0, 21: 0, 30: 0})
        self.assertEqual(class_counts(result, {17: "Almond", 21: "Shell", 30: "Stone"}),
                         {17: 3, 21: 2, 30: 0})


if __name__ == "__main__":
    unittest.main()
