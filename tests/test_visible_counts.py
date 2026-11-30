"""SCRUM-101: visible counts come from the same filter that draws the boxes."""

import itertools
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from app.inference import Detection, InferenceResult
from app.results import create_analysis, save_analysis
from app.ui.main_window import MainWindow
from app.ui.overlays import class_color

CLASSES = {17: "Almond", 21: "Shell", 30: "Stone"}
WIDTH, HEIGHT = 260, 120
# Known fixture: separate boxes, two of them exactly at 0.60. Stone has none.
ALMOND_LOW = Detection(17, .30, (10, 40, 40, 100))
ALMOND_AT = Detection(17, .60, (55, 40, 85, 100))
ALMOND_HIGH = Detection(17, .95, (100, 40, 130, 100))
SHELL_AT = Detection(21, .60, (145, 40, 175, 100))
SHELL_HIGH = Detection(21, .80, (190, 40, 220, 100))
DETECTIONS = (ALMOND_LOW, ALMOND_AT, ALMOND_HIGH, SHELL_AT, SHELL_HIGH)


class VisibleCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        image_path = directory / "image.png"
        image = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
        image.fill(QColor("white"))
        self.assertTrue(image.save(str(image_path), "PNG"))
        analysis = create_analysis(image_path, InferenceResult(WIDTH, HEIGHT, .25, DETECTIONS),
                                   CLASSES, session_id="a" * 32, model_label="m")
        results_path = directory / "results.json"
        save_analysis(results_path, analysis)
        detector = Mock()
        detector.predict.side_effect = AssertionError("Filtering must not run inference")
        self.window = MainWindow(detector=detector, class_names=CLASSES)
        self.addCleanup(self.window.close)
        self.window.display_results_path(results_path)
        self.assertIsNotNone(self.window.current_analysis, self.window.status_label.text())

    def drawn_boxes(self):
        """Detections whose box edge is drawn in its class color in the shown image."""
        image = self.window.image_label.source_image
        drawn = []
        for detection in DETECTIONS:
            left, top, _right, bottom = detection.bbox_xyxy
            pixel = image.pixelColor(int(left), int((top + bottom) / 2)).name()
            if pixel == class_color(detection.category_id).name():
                drawn.append(detection)
            else:
                self.assertEqual(pixel, QColor("white").name(), detection)
        return drawn

    def test_every_class_count_equals_drawn_boxes_for_all_filter_combinations(self):
        thresholds = (.25, .30, .59, .60, .61, .80, .95, 1.0)
        hidden_sets = [frozenset(c) for r in range(4) for c in itertools.combinations(CLASSES, r)]
        for threshold, hidden in itertools.product(thresholds, hidden_sets):
            with self.subTest(threshold=threshold, hidden=sorted(hidden)):
                self.window.threshold_control.set_threshold(threshold)
                for category_id in CLASSES:
                    self.window.class_panel.set_class_visible(category_id, category_id not in hidden)
                drawn = self.drawn_boxes()
                for category_id in CLASSES:
                    expected = 0 if category_id in hidden else sum(
                        1 for d in DETECTIONS
                        if d.category_id == category_id and d.confidence >= threshold
                    )
                    self.assertEqual(sum(1 for d in drawn if d.category_id == category_id), expected)
                    self.assertEqual(self.window.visible_counts[category_id], expected)
                self.assertEqual(
                    self.window.visible_total_label.text(),
                    f"Showing {len(drawn)} of 5 saved detection(s)",
                )

    def test_detection_exactly_at_threshold_is_counted_only_while_its_class_is_visible(self):
        self.window.threshold_control.set_threshold(.60)
        self.assertIn(ALMOND_AT, self.window.visible_result.detections)
        self.assertIn(SHELL_AT, self.window.visible_result.detections)
        self.assertEqual(self.window.visible_counts, {17: 2, 21: 2, 30: 0})
        self.window.class_panel.set_class_visible(21, False)
        self.assertNotIn(SHELL_AT, self.window.visible_result.detections)
        self.assertEqual(self.window.visible_counts, {17: 2, 21: 0, 30: 0})

    def test_toggle_updates_boxes_and_count_in_one_view_update(self):
        with (
            patch.object(self.window, "_show_image", wraps=self.window._show_image) as show_image,
            patch.object(self.window.class_panel, "set_counts",
                         wraps=self.window.class_panel.set_counts) as set_counts,
        ):
            self.window.class_panel.entries[21].checkbox.click()
        self.assertEqual(show_image.call_count, 1)
        self.assertEqual(set_counts.call_count, 1)
        self.assertNotIn(21, {d.category_id for d in self.drawn_boxes()})
        self.assertEqual(self.window.class_panel.entries[21].count_label.text(), "hidden (2 saved)")

    def test_everything_filtered_out_reads_zero_and_is_not_a_failure(self):
        status_before = self.window.status_label.text()
        for hide_everything in (
            lambda: self.window.threshold_control.set_threshold(.96),
            lambda: [self.window.class_panel.set_class_visible(c, False) for c in CLASSES],
        ):
            with self.subTest(hide_everything=hide_everything):
                hide_everything()
                self.assertEqual(self.drawn_boxes(), [])
                self.assertEqual(sum(self.window.visible_counts.values()), 0)
                self.assertEqual(self.window.visible_total_label.text(),
                                 "Showing 0 of 5 saved detection(s)")
                self.assertFalse(self.window.filter_status_label.isHidden())
                self.assertIn("are hidden by the current filters", self.window.filter_status_label.text())
                self.assertEqual(self.window.status_label.text(), status_before)
                self.assertTrue(self.window.save_results_button.isEnabled())
                self.window.threshold_control.set_threshold(.25)
                for category_id in CLASSES:
                    self.window.class_panel.set_class_visible(category_id, True)

    def test_hidden_class_without_detections_reads_hidden_in_legend_and_summary(self):
        self.window.class_panel.set_class_visible(30, False)
        self.assertEqual(self.window.class_panel.entries[30].count_label.text(), "hidden (0 saved)")
        self.assertIn("Stone: hidden (0 saved)", self.window.counts_label.text())


if __name__ == "__main__":
    unittest.main()
