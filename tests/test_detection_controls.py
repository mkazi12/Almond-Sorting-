"""Desktop acceptance checks for SCRUM-99 (confidence-threshold slider)."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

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
        window.threshold_control.set_threshold(.25)
        detector.predict.assert_called_once()

    def test_save_after_filtering_keeps_every_raw_detection(self):
        window, _ = self.analysed_window()
        window.threshold_control.set_threshold(1.0)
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

    def test_new_analysis_resets_threshold_to_saved_floor(self):
        window, _ = self.analysed_window()
        window.threshold_control.set_threshold(.9)
        window.run_analysis_button.click()
        deadline = time.monotonic() + 5
        while window.active_request is not None and time.monotonic() < deadline:
            self.application.processEvents()
            time.sleep(.005)
        self.application.processEvents()
        self.assertEqual(window.confidence_threshold, .25)
        self.assertEqual(window.visible_result.detections, self.result.detections)

    def test_new_preview_disables_slider(self):
        window, _ = self.analysed_window()
        window.display_image_path(self.path)
        self.assertFalse(window.threshold_control.isEnabled())
        self.assertIsNone(window.confidence_threshold)
        self.assertIsNone(window.visible_result)


if __name__ == "__main__":
    unittest.main()
