"""SCRUM-102: viewing preferences are saved per session, restored and reset."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from app.inference import Detection, InferenceResult
from app.results import create_analysis, save_analysis
from app.ui.main_window import MainWindow
from app.view_preferences import ViewPreferences, ViewPreferenceStore

CLASSES = {17: "Almond", 21: "Shell", 30: "Stone"}
ALMOND_LOW = Detection(17, .30, (10, 40, 40, 100))
ALMOND_HIGH = Detection(17, .95, (100, 40, 130, 100))
SHELL = Detection(21, .80, (190, 40, 220, 100))
DETECTIONS = (ALMOND_LOW, ALMOND_HIGH, SHELL)
SESSION_A = "a" * 32
SESSION_B = "b" * 32


class ViewPreferenceStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ViewPreferenceStore(Path(temporary.name) / "prefs")

    def test_save_then_load_round_trips_per_session(self):
        self.assertIsNone(self.store.load(SESSION_A))
        self.store.save(SESSION_A, ViewPreferences(.6, frozenset({21})))
        self.store.save(SESSION_B, ViewPreferences(.9))
        self.assertEqual(self.store.load(SESSION_A), ViewPreferences(.6, frozenset({21})))
        self.assertEqual(self.store.load(SESSION_B), ViewPreferences(.9))
        self.assertEqual(sorted(p.name for p in self.store.folder.iterdir()),
                         [f"{SESSION_A}.json", f"{SESSION_B}.json"])

    def test_session_ids_that_are_not_plain_file_names_are_rejected(self):
        for session_id in ("", "../escape", "a/b", "a.b"):
            with self.subTest(session_id=session_id), self.assertRaises(ValueError):
                self.store.save(session_id, ViewPreferences(.5))

    def test_a_file_that_is_not_preferences_raises_value_error(self):
        self.store.folder.mkdir()
        for content in ("{broken", "[]", '{"threshold": 0.5}', '{"threshold": "x", "hidden_class_ids": []}'):
            with self.subTest(content=content):
                self.store.path_for(SESSION_A).write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.store.load(SESSION_A)


class ViewPreferenceWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.image_path = self.directory / "image.png"
        image = QImage(260, 120, QImage.Format.Format_RGB32)
        image.fill(QColor("white"))
        self.assertTrue(image.save(str(self.image_path), "PNG"))
        self.store = ViewPreferenceStore(self.directory / "prefs")

    def saved_results(self, session_id=SESSION_A, floor=.25):
        detections = tuple(d for d in DETECTIONS if d.confidence >= floor)
        analysis = create_analysis(self.image_path, InferenceResult(260, 120, floor, detections),
                                   CLASSES, session_id=session_id, model_label="m")
        path = self.directory / f"{session_id or 'legacy'}.json"
        save_analysis(path, analysis, overwrite=True)
        return path

    def opened(self, path, store=None):
        detector = Mock()
        detector.predict.side_effect = AssertionError("Viewing must not run inference")
        window = MainWindow(detector=detector, class_names=CLASSES,
                            view_preference_store=store or self.store)
        self.addCleanup(window.close)
        window.display_results_path(path)
        self.assertIsNotNone(window.current_analysis, window.status_label.text())
        return window

    def test_changes_are_saved_against_the_session_shown(self):
        window = self.opened(self.saved_results())
        window.threshold_control.set_threshold(.6)
        window.class_panel.set_class_visible(21, False)
        self.assertEqual(self.store.load(SESSION_A), ViewPreferences(.6, frozenset({21})))

    def test_reopening_the_session_restores_controls_boxes_and_counts(self):
        path = self.saved_results()
        first = self.opened(path)
        first.threshold_control.set_threshold(.6)
        first.class_panel.set_class_visible(21, False)
        first.close()

        second = self.opened(path)
        self.assertEqual(second.threshold_control.threshold, .6)
        self.assertEqual(second.threshold_control.value_label.text(), "0.60")
        self.assertFalse(second.class_panel.entries[21].checkbox.isChecked())
        self.assertEqual(second.visible_result.detections, (ALMOND_HIGH,))
        self.assertEqual(second.visible_counts, {17: 1, 21: 0, 30: 0})
        self.assertEqual(second.visible_total_label.text(), "Showing 1 of 3 saved detection(s)")

    def test_one_session_does_not_overwrite_another(self):
        path_a, path_b = self.saved_results(SESSION_A), self.saved_results(SESSION_B)
        window = self.opened(path_a)
        window.threshold_control.set_threshold(.6)
        window.display_results_path(path_b)
        self.assertEqual(window.confidence_threshold, .25)  # B has nothing saved yet
        window.class_panel.set_class_visible(17, False)
        window.display_results_path(path_a)
        self.assertEqual(window.confidence_threshold, .6)
        self.assertEqual(window.visible_class_ids, {17, 21, 30})
        self.assertEqual(self.store.load(SESSION_A), ViewPreferences(.6))
        self.assertEqual(self.store.load(SESSION_B), ViewPreferences(.25, frozenset({17})))

    def test_reset_returns_to_the_floor_with_every_class_visible(self):
        window = self.opened(self.saved_results())
        window.threshold_control.set_threshold(.9)
        window.class_panel.set_class_visible(17, False)
        window.reset_view_button.click()
        self.assertEqual(window.confidence_threshold, .25)
        self.assertEqual(window.visible_class_ids, {17, 21, 30})
        self.assertEqual(window.visible_result.detections, DETECTIONS)
        self.assertEqual(self.store.load(SESSION_A), ViewPreferences(.25))

    def test_restored_threshold_stays_within_the_saved_floor_and_one(self):
        for saved, expected in ((.3, .5), (1.5, 1.0)):
            with self.subTest(saved=saved):
                self.store.save(SESSION_A, ViewPreferences(saved, frozenset({99})))
                window = self.opened(self.saved_results(floor=.5))
                self.assertEqual(window.confidence_threshold, expected)
                self.assertEqual(window.visible_class_ids, {17, 21, 30})

    def test_saving_restoring_and_resetting_leave_raw_records_unchanged(self):
        path = self.saved_results()
        before = path.read_bytes()
        window = self.opened(path)
        window.threshold_control.set_threshold(.9)
        window.class_panel.set_class_visible(17, False)
        window.close()
        reopened = self.opened(path)
        reopened.reset_view_button.click()
        self.assertEqual(reopened.current_analysis.result.detections, DETECTIONS)
        self.assertEqual(path.read_bytes(), before)

    def test_results_without_a_session_still_filter_but_save_nothing(self):
        window = self.opened(self.saved_results(session_id=None))
        self.assertIn("not saved", window.view_preferences_note.text())
        self.assertFalse(window.view_preferences_note.isHidden())
        window.threshold_control.set_threshold(.6)
        self.assertEqual(window.visible_counts, {17: 1, 21: 1, 30: 0})
        self.assertFalse(self.store.folder.exists())

    def test_unreadable_preferences_show_defaults_with_a_note(self):
        self.store.folder.mkdir()
        self.store.path_for(SESSION_A).write_text("{broken", encoding="utf-8")
        window = self.opened(self.saved_results())
        self.assertEqual(window.confidence_threshold, .25)
        self.assertIn("could not be restored", window.view_preferences_note.text())

    def test_save_failure_is_reported_and_the_view_is_kept(self):
        blocker = self.directory / "blocked"
        blocker.write_text("x")  # a file where the folder should be
        window = self.opened(self.saved_results(), store=ViewPreferenceStore(blocker))
        window.threshold_control.set_threshold(.6)
        self.assertEqual(window.confidence_threshold, .6)
        self.assertIn("could not be saved", window.view_preferences_note.text())
        blocker.unlink()  # the problem goes away: the next save works and clears the note
        window.threshold_control.set_threshold(.7)
        self.assertTrue(window.view_preferences_note.isHidden())
        self.assertEqual(ViewPreferenceStore(blocker).load(SESSION_A), ViewPreferences(.7))

    def test_showing_no_result_disables_reset(self):
        window = self.opened(self.saved_results())
        self.assertTrue(window.reset_view_button.isEnabled())
        window.display_image_path(self.image_path)
        self.assertFalse(window.reset_view_button.isEnabled())
        self.assertEqual(window.visible_total_label.text(), "")


if __name__ == "__main__":
    unittest.main()
