"""Desktop acceptance checks for SCRUM-99 (threshold slider) and SCRUM-100 (class toggles)."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel

from app.inference import Detection, InferenceResult
from app.results import create_analysis, load_analysis, save_analysis
from app.ui.main_window import MainWindow
from app.ui.overlays import class_color, confidence_label

CLASSES = {17: "Almond", 21: "Shell", 30: "Stone"}
WIDTH, HEIGHT = 200, 120
# Distinct boxes well below the top edge so labels sit above them.
BELOW = Detection(17, .49, (10, 40, 40, 100))
EQUAL = Detection(17, .50, (55, 40, 85, 100))
ABOVE = Detection(17, .51, (100, 40, 130, 100))
SHELL = Detection(21, .90, (145, 40, 175, 100))


def left_edge(detection):
    left, top, _right, bottom = detection.bbox_xyxy
    return int(left), int((top + bottom) / 2)


class DetectionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "image.png"
        image = QImage(WIDTH, HEIGHT, QImage.Format.Format_RGB32)
        image.fill(QColor("white"))
        self.assertTrue(image.save(str(self.path), "PNG"))
        self.result = InferenceResult(WIDTH, HEIGHT, .25, (BELOW, EQUAL, ABOVE, SHELL))

    def window(self, **kwargs):
        window = MainWindow(**kwargs)
        self.addCleanup(window.close)
        return window

    def analysed_window(self, result=None):
        detector = Mock()
        detector.predict.return_value = result or self.result
        window = self.window(detector=detector, class_names=CLASSES)
        window.display_image_path(self.path)
        window.run_analysis_button.click()
        deadline = time.monotonic() + 5
        while window.active_request is not None and time.monotonic() < deadline:
            self.application.processEvents()
            time.sleep(.005)
        self.application.processEvents()
        self.assertTrue(window.last_completion.succeeded, window.status_label.text())
        return window, detector

    def reopened_window(self, result=None, classes=None, floor_window=.25):
        saved = create_analysis(self.path, result or self.result, classes or CLASSES,
                                session_id="s", model_label="m")
        json_path = self.directory / "saved.json"
        save_analysis(json_path, saved, overwrite=True)
        detector = Mock()
        detector.predict.side_effect = AssertionError("Filtering must not run inference")
        window = self.window(detector=detector, class_names={17: "Almond"},
                             confidence_floor=floor_window)
        window.display_results_path(json_path)
        self.assertIsNotNone(window.current_analysis, window.status_label.text())
        return window, detector, json_path

    def shown_pixel(self, window, detection):
        return window.image_label.source_image.pixelColor(*left_edge(detection)).name()

    def assert_box_drawn(self, window, detection):
        self.assertEqual(self.shown_pixel(window, detection), class_color(detection.category_id).name())

    def assert_box_absent(self, window, detection):
        self.assertEqual(self.shown_pixel(window, detection), QColor("white").name())

    # ---- SCRUM-99 -----------------------------------------------------

    def test_slider_disabled_until_an_analysis_is_shown(self):
        window = self.window()
        self.assertFalse(window.threshold_control.isEnabled())
        self.assertIsNone(window.confidence_threshold)
        window.display_image_path(self.path)
        self.assertFalse(window.threshold_control.isEnabled())

    def test_slider_range_is_saved_floor_to_one_and_cannot_go_below(self):
        # The saved result's floor (0.4) differs from the window's run floor (0.25).
        result = InferenceResult(WIDTH, HEIGHT, .4, (EQUAL, ABOVE))
        window, _, _ = self.reopened_window(result=result)
        control = window.threshold_control
        self.assertTrue(control.isEnabled())
        self.assertEqual(control.steps[0], .4)
        self.assertEqual(control.steps[-1], 1.0)
        self.assertEqual(window.confidence_threshold, .4)
        self.assertEqual(control.value_label.text(), "0.40")
        control.slider.setValue(control.slider.minimum() - 5)
        self.assertEqual(window.confidence_threshold, .4)
        self.assertEqual(control.set_threshold(.1), .4)
        control.slider.setValue(control.slider.maximum())
        self.assertEqual(window.confidence_threshold, 1.0)
        self.assertEqual(control.value_label.text(), "1.00")
        control.slider.setValue(control.slider.maximum() + 5)
        self.assertEqual(window.confidence_threshold, 1.0)

    def test_off_grid_floor_is_displayed_exactly(self):
        result = InferenceResult(WIDTH, HEIGHT, .333, (EQUAL,))
        window, _, _ = self.reopened_window(result=result)
        self.assertEqual(window.threshold_control.value_label.text(), "0.333")
        self.assertEqual(float(window.threshold_control.value_label.text()), window.confidence_threshold)

    def test_displayed_threshold_includes_equal_score_and_hides_lower(self):
        window, _ = self.analysed_window()
        for box in (BELOW, EQUAL, ABOVE, SHELL):
            self.assert_box_drawn(window, box)
        applied = window.threshold_control.set_threshold(.50)
        self.assertEqual(applied, .50)
        self.assertEqual(window.threshold_control.value_label.text(), "0.50")
        self.assertEqual(float(window.threshold_control.value_label.text()), window.confidence_threshold)
        self.assertEqual(window.visible_result.detections, (EQUAL, ABOVE, SHELL))
        self.assert_box_absent(window, BELOW)
        self.assert_box_drawn(window, EQUAL)
        self.assert_box_drawn(window, ABOVE)
        self.assert_box_drawn(window, SHELL)
        window.threshold_control.set_threshold(.51)
        self.assertEqual(window.visible_result.detections, (ABOVE, SHELL))
        self.assert_box_absent(window, EQUAL)

    def test_threshold_applies_before_class_visibility(self):
        window, _ = self.analysed_window()
        window.threshold_control.set_threshold(.50)
        window.class_panel.set_class_visible(21, False)
        self.assertEqual(window.visible_result.detections, (EQUAL, ABOVE))
        self.assertEqual(window.visible_counts, {17: 2, 21: 0, 30: 0})

    def test_slider_changes_do_not_infer_or_modify_saved_predictions(self):
        window, detector, json_path = self.reopened_window()
        saved_before = json_path.read_text(encoding="utf-8")
        analysis = window.current_analysis
        for value in (.3, .5, .9, 1.0, .25):
            window.threshold_control.set_threshold(value)
            self.assertIsNone(window.active_request)
        detector.predict.assert_not_called()
        self.assertIs(window.current_analysis, analysis)
        self.assertEqual(analysis.result, self.result)
        self.assertEqual([d.confidence for d in analysis.result.detections], [.49, .50, .51, .90])
        self.assertEqual(json_path.read_text(encoding="utf-8"), saved_before)

    def test_running_analysis_calls_detector_only_once_while_filtering(self):
        window, detector = self.analysed_window()
        window.threshold_control.set_threshold(.9)
        window.class_panel.set_class_visible(17, False)
        window.threshold_control.set_threshold(.25)
        detector.predict.assert_called_once()

    def test_save_after_filtering_keeps_every_raw_detection(self):
        window, _ = self.analysed_window()
        window.threshold_control.set_threshold(1.0)
        window.class_panel.set_class_visible(21, False)
        destination = self.directory / "filtered.json"
        save_analysis(destination, window.current_analysis)
        self.assertEqual(load_analysis(destination).result.detections, self.result.detections)

    def test_overlay_label_never_contradicts_threshold(self):
        self.assertEqual(confidence_label(.296), "29%")
        self.assertEqual(confidence_label(.29), "29%")
        self.assertEqual(confidence_label(.30), "30%")
        self.assertEqual(confidence_label(1.0), "100%")
        self.assertEqual(confidence_label(0.0), "0%")

    def test_all_hidden_shows_clear_state(self):
        window, _ = self.analysed_window()
        self.assertTrue(window.filter_status_label.isHidden())
        window.threshold_control.set_threshold(1.0)
        self.assertEqual(window.visible_result.detections, ())
        self.assertFalse(window.filter_status_label.isHidden())
        self.assertIn("All 4 saved detection(s) are hidden", window.filter_status_label.text())
        self.assertIn("Almond: 0 of 3", window.counts_label.text())
        for box in (BELOW, EQUAL, ABOVE, SHELL):
            self.assert_box_absent(window, box)
        window.threshold_control.set_threshold(.25)
        self.assertTrue(window.filter_status_label.isHidden())
        self.assertIn("Detection counts — Almond: 3", window.counts_label.text())

    # ---- SCRUM-100 ----------------------------------------------------

    def test_one_toggle_and_legend_entry_per_configured_class(self):
        window, _ = self.analysed_window()
        panel = window.class_panel
        self.assertEqual(panel.class_ids, (17, 21, 30))
        toggles = panel.findChildren(QCheckBox)
        self.assertEqual(sorted(t.text() for t in toggles), sorted(CLASSES.values()))
        for category_id, name in CLASSES.items():
            entry = panel.entries[category_id]
            self.assertEqual(entry.checkbox.text(), name)
            self.assertTrue(entry.checkbox.isChecked())
            self.assertEqual(entry.color, class_color(category_id))
            self.assertIn(class_color(category_id).name(), entry.swatch.styleSheet())

    def test_reopened_result_uses_saved_class_map_names_and_colors(self):
        saved_classes = {21: "Shell fragment", 44: "Foreign material"}
        result = InferenceResult(WIDTH, HEIGHT, .25, (SHELL,))
        window, _, _ = self.reopened_window(result=result, classes=saved_classes)
        panel = window.class_panel
        self.assertEqual(panel.class_ids, (21, 44))
        self.assertEqual([e.checkbox.text() for e in panel.entries.values()],
                         ["Shell fragment", "Foreign material"])
        self.assertIsNone(panel.findChild(QCheckBox, "class_toggle_17"))
        self.assertEqual(panel.entries[21].color.name(), self.shown_pixel(window, SHELL))

    def test_legend_colors_match_rendered_overlay(self):
        window, _ = self.analysed_window()
        for box in (EQUAL, SHELL):
            self.assertEqual(window.class_panel.entries[box.category_id].color.name(),
                             self.shown_pixel(window, box))

    def test_toggling_one_class_leaves_others_and_restores_eligible_boxes(self):
        window, _ = self.analysed_window()
        panel = window.class_panel
        window.threshold_control.set_threshold(.50)
        panel.entries[17].checkbox.click()
        self.assertEqual(window.visible_class_ids, {21, 30})
        self.assertTrue(panel.entries[21].checkbox.isChecked())
        self.assertTrue(panel.entries[30].checkbox.isChecked())
        self.assertEqual(window.visible_result.detections, (SHELL,))
        for box in (EQUAL, ABOVE):
            self.assert_box_absent(window, box)
        self.assert_box_drawn(window, SHELL)
        self.assertIn("Almond: hidden (3 saved)", window.counts_label.text())
        self.assertEqual(panel.entries[17].count_label.text(), "hidden (3 saved)")

        panel.entries[17].checkbox.click()
        # Restores only boxes still eligible under the 0.50 threshold.
        self.assertEqual(window.visible_result.detections, (EQUAL, ABOVE, SHELL))
        self.assert_box_absent(window, BELOW)
        self.assert_box_drawn(window, EQUAL)
        self.assertEqual(window.threshold_control.threshold, .50)
        self.assertEqual(panel.entries[17].count_label.text(), "2 of 3 shown")

    def test_class_without_detections_is_understandable_and_toggle_preserves_records(self):
        window, detector, json_path = self.reopened_window()
        entry = window.class_panel.entries[30]
        self.assertEqual(entry.checkbox.text(), "Stone")
        self.assertTrue(entry.checkbox.isEnabled())
        self.assertEqual(entry.count_label.text(), "no detections in this result")
        self.assertIn("configured class", entry.count_label.toolTip())
        raw = window.current_analysis.result.detections
        entry.checkbox.click()
        entry.checkbox.click()
        window.class_panel.set_class_visible(17, False)
        self.assertIs(window.current_analysis.result.detections, raw)
        self.assertEqual([d.category_id for d in raw], [17, 17, 17, 21])
        self.assertEqual(dict(window.current_analysis.class_names), CLASSES)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["prediction"]["detections"]), 4)
        detector.predict.assert_not_called()

    def test_new_analysis_resets_filters_to_defaults(self):
        window, _ = self.analysed_window()
        window.threshold_control.set_threshold(.9)
        window.class_panel.set_class_visible(17, False)
        window.run_analysis_button.click()
        deadline = time.monotonic() + 5
        while window.active_request is not None and time.monotonic() < deadline:
            self.application.processEvents()
            time.sleep(.005)
        self.application.processEvents()
        self.assertEqual(window.confidence_threshold, .25)
        self.assertEqual(window.visible_class_ids, {17, 21, 30})
        self.assertEqual(window.visible_result.detections, self.result.detections)

    def test_new_preview_clears_controls(self):
        window, _ = self.analysed_window()
        window.display_image_path(self.path)
        self.assertFalse(window.threshold_control.isEnabled())
        self.assertFalse(window.class_panel.isEnabled())
        self.assertEqual(window.class_panel.class_ids, ())
        self.assertIsNone(window.visible_result)
        self.assertIsNotNone(window.findChild(QLabel, "class_legend_empty"))


if __name__ == "__main__":
    unittest.main()
