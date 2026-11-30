"""Desktop image inspection and local JSON/CSV result files."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, QThreadPool, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.detection_filter import class_counts, filter_detections, format_threshold
from app.image_loader import (
    MAX_IMAGE_FILE_SIZE_BYTES, MAX_IMAGE_PIXELS, ImageLoadError, load_image,
    validate_image_extension, validate_image_file_size, validate_image_limits,
)
from app.inference import (
    Detector, InferenceResult, confidence_value, validate_class_map,
)
from app.model_selection import (
    ActiveModelSelection, ModelSelectionStore, default_model_selection_path,
    load_model_selection,
)
from app.results import (
    AnalysisRecord, ResultFileError, export_csv, load_analysis,
    save_analysis, source_image_sha256,
)
from app.ui.analysis_worker import (
    AnalysisCompletion, AnalysisRequest, AnalysisWorker, rgb_pixels,
)
from app.ui.assets import SAMPLE_IMAGE_PATH
from app.ui.detection_controls import ClassVisibilityPanel, ConfidenceThresholdControl
from app.ui.overlays import render_detections
from app.model_registry import DEFAULT_REGISTRY_ROOT
from app.model_workflow import ModelWorkflow, ModelError
from app.ui.model_registry import ModelRegistryDialog
from app.ui.preview_label import ResponsiveImageLabel
from app.view_preferences import ViewPreferences, ViewPreferenceStore


class MainWindow(QMainWindow):
    def __init__(
        self,
        *,
        detector: Detector | None = None,
        class_names: Mapping[int, str] | None = None,
        confidence_floor: float = 0.25,
        model_label: str | None = None,
        registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
        model_workflow: ModelWorkflow | None = None,
        max_image_file_size_bytes: int = MAX_IMAGE_FILE_SIZE_BYTES,
        max_image_pixels: int = MAX_IMAGE_PIXELS,
        session_id: str | None = None,
        model_selection_store: ModelSelectionStore | None = None,
        model_selection_loader=load_model_selection,
        initial_model_status: str | None = None,
    ):
        super().__init__()
        validate_image_limits(max_image_file_size_bytes, max_image_pixels)
        if model_label is not None and (not isinstance(model_label, str) or not model_label.strip()):
            raise ValueError("Model version must be a nonblank string.")
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise ValueError("Session ID must be a nonblank string.")
        if detector is not None:
            validate_class_map(class_names)
        self.detector = detector
        self.class_names = dict(class_names or {})
        self.confidence_floor = confidence_value(confidence_floor)
        self.model_label = model_label
        self.model_selection_store = model_selection_store or ModelSelectionStore(
            default_model_selection_path()
        )
        self._model_selection_loader = model_selection_loader
        self.session_id = session_id or uuid4().hex
        self.max_image_file_size_bytes = max_image_file_size_bytes
        self.max_image_pixels = max_image_pixels
        self.current_path: Path | None = None
        self.current_image_id: str | None = None
        self.current_image: QImage | None = None
        self.last_result: InferenceResult | None = None
        self.current_analysis: AnalysisRecord | None = None
        self.detection_counts: dict[int, int] | None = None
        # View-only subset of current_analysis.result after the combined
        # confidence + class filter; the saved analysis is never modified.
        self.visible_result: InferenceResult | None = None
        self.visible_counts: dict[int, int] | None = None
        self.active_request: AnalysisRequest | None = None
        self.last_completion: AnalysisCompletion | None = None
        self.completed_analyses: dict[str, AnalysisCompletion] = {}
        self._active_worker: AnalysisWorker | None = None
        # Where each session's viewing preferences are saved (SCRUM-102).
        # None: preferences are not saved, e.g. in tests that do not need them.
        self.view_preference_store = view_preference_store
        self.setWindowTitle("DINOS Almond Detection")
        self.resize(800, 600)

        self.image_label = ResponsiveImageLabel("Choose an image to begin")
        self.image_label.setObjectName("image_label")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setWordWrap(True)
        self.status_label = QLabel(initial_model_status or (
            "Choose an image to analyze." if detector is not None
            else "Model not configured. Open an image to preview it."
        ))
        self.status_label.setObjectName("inference_status")
        self.status_label.setWordWrap(True)
        self.counts_label = QLabel("Detection counts unavailable.")
        self.counts_label.setObjectName("detection_counts")
        self.counts_label.setWordWrap(True)

        open_button = QPushButton("Open image")
        open_button.setObjectName("open_image_button")
        open_button.clicked.connect(self.open_image)
        sample_button = QPushButton("Load sample image")
        sample_button.setObjectName("load_sample_button")
        sample_button.clicked.connect(self.load_sample_image)
        self.run_analysis_button = QPushButton("Run Analysis")
        self.run_analysis_button.setObjectName("run_analysis_button")
        self.run_analysis_button.clicked.connect(self.run_analysis)
        self.run_analysis_button.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(open_button)
        buttons.addWidget(sample_button)
        models_button = QPushButton("Saved models")
        models_button.setObjectName("saved_models_button")
        models_button.clicked.connect(self.open_model_registry)
        buttons.addWidget(models_button)
        buttons.addWidget(self.run_analysis_button)
        switch_model_button = QPushButton("Switch model")
        switch_model_button.setObjectName("switch_model_button")
        switch_model_button.clicked.connect(self.choose_model)
        buttons.addWidget(switch_model_button)
        open_results_button = QPushButton("Open saved results")
        open_results_button.setObjectName("open_results_button")
        open_results_button.clicked.connect(self.open_results)
        self.save_results_button = QPushButton("Save results (JSON)")
        self.save_results_button.setObjectName("save_results_button")
        self.save_results_button.clicked.connect(self.save_results)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.setObjectName("export_csv_button")
        self.export_csv_button.clicked.connect(self.export_results_csv)
        result_buttons = QHBoxLayout()
        result_buttons.addWidget(open_results_button)
        result_buttons.addWidget(self.save_results_button)
        result_buttons.addWidget(self.export_csv_button)
        self._enable_result_actions(False)

        self.threshold_control = ConfidenceThresholdControl()
        self.threshold_control.threshold_changed.connect(self._detection_filters_changed)
        self.class_panel = ClassVisibilityPanel()
        self.class_panel.setObjectName("class_visibility_panel")
        self.class_panel.visibility_changed.connect(self._detection_filters_changed)
        self.filter_status_label = QLabel("")
        self.filter_status_label.setObjectName("filter_status")
        self.filter_status_label.setWordWrap(True)
        self.filter_status_label.hide()
        self.visible_total_label = QLabel("")
        self.visible_total_label.setObjectName("visible_total")
        self.reset_view_button = QPushButton("Reset to defaults")
        self.reset_view_button.setObjectName("reset_view_button")
        self.reset_view_button.setToolTip(
            "Show every class at the saved confidence floor. Saved predictions are not changed."
        )
        self.reset_view_button.clicked.connect(self.reset_view)
        self.reset_view_button.setEnabled(False)
        summary_row = QHBoxLayout()
        summary_row.addWidget(self.visible_total_label, 1)
        summary_row.addWidget(self.reset_view_button)
        self.view_preferences_note = QLabel("")
        self.view_preferences_note.setObjectName("view_preferences_note")
        self.view_preferences_note.setWordWrap(True)
        self.view_preferences_note.hide()
        filter_box = QGroupBox("Display filters (saved predictions are not changed)")
        filter_box.setObjectName("detection_filters")
        filter_layout = QVBoxLayout(filter_box)
        filter_layout.addWidget(self.threshold_control)
        filter_layout.addWidget(QLabel("Classes / legend:"))
        filter_layout.addWidget(self.class_panel)
        filter_layout.addLayout(summary_row)
        filter_layout.addWidget(self.filter_status_label)
        filter_layout.addWidget(self.view_preferences_note)

        layout = QVBoxLayout()
        layout.addLayout(buttons)
        self.active_model_label = QLabel(f"Active model: {model_label or 'Not configured'}")
        self.active_model_label.setWordWrap(True)
        layout.addWidget(self.active_model_label)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(filter_box)
        layout.addLayout(result_buttons)
        layout.addWidget(self.counts_label)
        layout.addWidget(self.status_label)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        if detector is None:
            try:
                active = self.model_workflow.restore()
                if active is not None:
                    self._use_active_model(active)
            except ModelError as error:
                self.status_label.setText(str(error))

    def _use_active_model(self, active):
        self.detector = active.detector
        self.class_names = dict(active.class_map)
        self.model_label = active.label
        self.active_model_label.setText(f"Active model: {active.model_id} / {active.model_version}")
        # A completed preview belongs to its original model. A running worker
        # keeps its own detector and metadata snapshot until it finishes.
        self.last_result = None
        self.current_analysis = None
        self._show_analysis_counts(None)
        self._enable_result_actions(False)
        if self.current_image is not None:
            self._show_image(self.current_image)
        self._update_analysis_controls()
        if self._active_worker is not None:
            self.status_label.setText(
                f"Active model loaded: {active.model_id}. Previous analysis is still running; "
                "the new model will be used for the next analysis."
            )
        else:
            self.status_label.setText(f"Active model loaded: {active.model_id}. Ready to analyze.")

    def activate_model(self, model_id):
        active = self.model_workflow.activate(model_id)
        self._use_active_model(active)

    def open_model_registry(self) -> None:
        if self.registry_dialog is None:
            self.registry_dialog = ModelRegistryDialog(
                self.registry_root, self, workflow=self.model_workflow, activate=self.activate_model,
            )
        else:
            self.registry_dialog.refresh()
        self.registry_dialog.show()
        self.registry_dialog.raise_()

    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an inference configuration", "", "Inference JSON (*.json)"
        )
        if path:
            self.switch_model(path)

    def switch_model(self, config_path: str | Path) -> bool:
        """Load and persist a replacement before changing any active state."""
        previous = self.active_model_version
        try:
            replacement = self._model_selection_loader(config_path)
            if not isinstance(replacement, ActiveModelSelection):
                raise TypeError("model loader did not return an ActiveModelSelection")
            # Persistence is part of the commit. If it fails, the in-memory
            # model remains aligned with what the next application start sees.
            self.model_selection_store.save(replacement)
        except Exception as error:
            reason = str(error).strip() or type(error).__name__
            retained = (
                f" Active model remains {previous}." if previous is not None
                else " No model was activated."
            )
            self.status_label.setText(f"Could not switch model: {reason}.{retained}")
            return False

        self.detector = replacement.detector
        self.class_names = dict(replacement.class_map)
        self.confidence_floor = replacement.confidence_floor
        self.model_label = replacement.model_version
        self._update_analysis_controls()
        self.status_label.setText(f"Active model switched to {replacement.model_version}.")
        return True

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an image", "", "Images (*.jpg *.jpeg *.png)"
        )
        if path:
            self.display_image_path(path)

    def load_sample_image(self) -> None:
        self.display_image_path(str(SAMPLE_IMAGE_PATH))

    def _enable_result_actions(self, enabled: bool) -> None:
        self.save_results_button.setEnabled(enabled)
        self.export_csv_button.setEnabled(enabled)

    def _show_analysis_counts(self, analysis: AnalysisRecord | None) -> None:
        """Configure filters for ``analysis`` and refresh the view.

        Starts from the defaults (threshold at the saved prediction floor,
        every class visible), then applies the session's saved preferences.
        """
        if analysis is None:
            self.detection_counts = None
            self.visible_result = None
            self.visible_counts = None
            self.threshold_control.set_floor(None)
            self.class_panel.set_classes(None)
            self.filter_status_label.hide()
            self.visible_total_label.setText("")
            self.reset_view_button.setEnabled(False)
            self._show_view_preferences_note("")
            self.counts_label.setText("Detection counts unavailable.")
            return
        self.detection_counts = dict(analysis.class_counts)
        self.threshold_control.set_floor(analysis.result.confidence_floor)
        self.class_panel.set_classes(analysis.class_names, analysis.class_counts)
        saved = self._load_view_preferences(analysis)
        if saved is not None:
            self._set_view_controls(saved)
        self.reset_view_button.setEnabled(True)
        self._apply_detection_filters()

    # ---- Viewing preferences (SCRUM-102) ------------------------------

    def _load_view_preferences(self, analysis: AnalysisRecord) -> ViewPreferences | None:
        """The session's saved preferences, or None to keep the defaults."""
        self._show_view_preferences_note("")
        if self.view_preference_store is None:
            return None
        if analysis.session_id is None:
            self._show_view_preferences_note(
                "Viewing preferences are not saved for results files created "
                "before sessions were recorded."
            )
            return None
        try:
            return self.view_preference_store.load(analysis.session_id)
        except (OSError, ValueError) as error:
            self._show_view_preferences_note(
                f"Saved viewing preferences could not be restored ({error}). Showing defaults."
            )
            return None

    def _save_view_preferences(self) -> None:
        analysis = self.current_analysis
        if self.view_preference_store is None or analysis is None or analysis.session_id is None:
            return
        hidden = frozenset(self.class_panel.class_ids) - self.class_panel.visible_class_ids
        try:
            self.view_preference_store.save(
                analysis.session_id, ViewPreferences(self.threshold_control.threshold, hidden)
            )
            self._show_view_preferences_note("")  # clear any earlier problem
        except (OSError, ValueError) as error:
            self._show_view_preferences_note(f"Viewing preferences could not be saved ({error}).")

    def _set_view_controls(self, preferences: ViewPreferences) -> None:
        """Move the controls without triggering a redraw or save per change.

        The slider snaps the threshold into the saved floor..1 range.
        """
        with QSignalBlocker(self.threshold_control), QSignalBlocker(self.class_panel):
            self.threshold_control.set_threshold(preferences.threshold)
            for category_id in self.class_panel.class_ids:
                self.class_panel.set_class_visible(
                    category_id, category_id not in preferences.hidden_class_ids
                )

    def reset_view(self) -> None:
        """Return to the defaults: the saved confidence floor, every class visible."""
        analysis = self.current_analysis
        if analysis is None:
            return
        self._set_view_controls(ViewPreferences(analysis.result.confidence_floor))
        self._apply_detection_filters()
        self._save_view_preferences()

    def _show_view_preferences_note(self, text: str) -> None:
        self.view_preferences_note.setText(text)
        self.view_preferences_note.setVisible(bool(text))

    @property
    def confidence_threshold(self) -> float | None:
        """Displayed threshold, or None when no analysis is shown."""
        return self.threshold_control.threshold if self.current_analysis is not None else None

    @property
    def visible_class_ids(self) -> frozenset[int]:
        return self.class_panel.visible_class_ids

    def _detection_filters_changed(self, *_args) -> None:
        self._apply_detection_filters()
        self._save_view_preferences()

    def _apply_detection_filters(self) -> None:
        """Redraw boxes and counts from saved predictions through one filter.

        Never calls the detector and never replaces ``current_analysis``.
        """
        analysis = self.current_analysis
        if analysis is None or self.current_image is None:
            return
        threshold = self.threshold_control.threshold
        visible = filter_detections(
            analysis.result,
            threshold=threshold,
            visible_class_ids=self.class_panel.visible_class_ids,
        )
        self.visible_result = visible
        self.visible_counts = class_counts(visible, analysis.class_names)
        self._show_image(render_detections(self.current_image, visible, analysis.class_names))
        self.class_panel.set_counts(self.visible_counts, analysis.class_counts)

        hidden_classes = [
            category_id for category_id in sorted(analysis.class_names)
            if category_id not in self.class_panel.visible_class_ids
        ]
        filtered = threshold > analysis.result.confidence_floor or bool(hidden_classes)
        if not filtered:
            summary = " | ".join(
                f"{analysis.class_names[category_id]}: {count}"
                for category_id, count in sorted(self.detection_counts.items())
            )
            self.counts_label.setText(f"Detection counts — {summary}")
        else:
            parts = []
            for category_id in sorted(analysis.class_names):
                name = analysis.class_names[category_id]
                total = analysis.class_counts[category_id]
                if category_id in hidden_classes:
                    parts.append(f"{name}: hidden ({total} saved)")
                elif total == 0:
                    parts.append(f"{name}: 0 (none saved)")
                else:
                    parts.append(f"{name}: {self.visible_counts[category_id]} of {total}")
            self.counts_label.setText(
                f"Visible detections (confidence ≥ {format_threshold(threshold)}) — "
                + " | ".join(parts)
            )

        total_saved = len(analysis.result.detections)
        # Summed from the same per-class counts as the legend, so they always agree.
        total_visible = sum(self.visible_counts.values())
        self.visible_total_label.setText(
            f"Showing {total_visible} of {total_saved} saved detection(s)"
        )
        if total_saved and not visible.detections:
            self.filter_status_label.setText(
                f"All {total_saved} saved detection(s) are hidden by the current filters. "
                "Lower the confidence threshold or turn classes back on; "
                "the saved predictions are unchanged."
            )
            self.filter_status_label.show()
        else:
            self.filter_status_label.setText("")
            self.filter_status_label.hide()

    def open_results(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open saved analysis", "", "Result JSON (*.json);;All files (*)"
        )
        if path:
            self.display_results_path(path)

    def display_results_path(self, path: str | Path) -> None:
        """Reopen verified source pixels and saved predictions without inference."""
        try:
            analysis = load_analysis(path)
            image = load_image(analysis.image_path)
            if source_image_sha256(analysis.image_path) != analysis.image_sha256:
                raise ResultFileError("The source image changed while the saved result was opening.")
            rendered = render_detections(image, analysis.result, analysis.class_names)
        except Exception as error:
            self.status_label.setText(f"Could not open saved results: {error}")
            return
        self.current_path = analysis.image_path
        self.current_image_id = analysis.image_sha256
        self.current_image = image
        self.current_analysis = analysis
        self.last_result = analysis.result
        # Default filters show every saved detection, matching ``rendered``;
        # showing it first keeps the validated render path for reopen.
        self._show_image(rendered)
        self._show_analysis_counts(analysis)
        self._enable_result_actions(True)
        self._update_analysis_controls()
        self.status_label.setText(
            f"Loaded saved results: {len(analysis.result.detections)} detection(s)."
            if analysis.result.detections else "Loaded saved results: no detections."
        )

    def save_results(self) -> None:
        self._write_results(csv=False)

    def export_results_csv(self) -> None:
        self._write_results(csv=True)

    def _write_results(self, *, csv: bool) -> None:
        analysis = self.current_analysis
        if analysis is None:
            return
        title = "Export detections to CSV" if csv else "Save analysis results"
        suffix = ".csv" if csv else ".json"
        file_filter = "CSV (*.csv);;All files (*)" if csv else "Result JSON (*.json);;All files (*)"
        suggested = analysis.image_path.stem + ".results" + suffix
        path, _ = QFileDialog.getSaveFileName(self, title, suggested, file_filter)
        if not path:
            return
        try:
            writer = export_csv if csv else save_analysis
            # The standard save dialog confirms an existing destination. Use
            # exactly its selected path; appending a suffix afterward could
            # overwrite a different file that was never confirmed.
            destination = writer(path, analysis, overwrite=True)
        except Exception as error:
            self.status_label.setText(f"Could not save results: {error}")
            return
        self.status_label.setText(f"Saved results: {destination}")

    def _show_image(self, image: QImage) -> None:
        self.image_label.set_source_image(image)

    @property
    def active_model_version(self) -> str | None:
        if self.detector is None:
            return None
        version = self.model_label or getattr(self.detector, "model_label", None)
        return version if isinstance(version, str) and version.strip() else type(self.detector).__name__

    @property
    def active_model_id(self) -> str | None:
        return self.active_model_version

    def _update_analysis_controls(self) -> None:
        self.run_analysis_button.setEnabled(
            self.detector is not None
            and self.current_image is not None
            and self.current_image_id is not None
            and self._active_worker is None
        )

    def run_analysis(self) -> None:
        if self._active_worker is not None:
            return
        model_version = self.active_model_version
        if (
            self.detector is None or self.current_path is None
            or self.current_image is None or self.current_image_id is None
            or model_version is None
        ):
            return

        request = AnalysisRequest(
            request_id=uuid4().hex,
            image_id=self.current_image_id,
            image_path=self.current_path.resolve(),
            model_version=model_version,
            session_id=self.session_id,
            image=self.current_image.copy(),
            detector=self.detector,
            class_names=MappingProxyType(dict(self.class_names)),
            confidence_floor=self.confidence_floor,
        )
        worker = AnalysisWorker(request)
        worker.signals.finished.connect(self._analysis_finished)
        self.active_request = request
        self._active_worker = worker
        self.last_result = None
        self.current_analysis = None
        self._show_analysis_counts(None)
        self._enable_result_actions(False)
        self.run_analysis_button.setEnabled(False)
        self.status_label.setText(
            f"Analysis running for {request.image_path.name} "
            f"(model {request.model_version}; session {request.session_id})."
        )
        try:
            QThreadPool.globalInstance().start(worker)
        except Exception as error:
            reason = str(error).strip() or type(error).__name__
            self._analysis_finished(
                AnalysisCompletion(request, error=f"Could not start worker: {reason}")
            )

    def _analysis_finished(self, completion: AnalysisCompletion) -> None:
        self.last_completion = completion
        self.completed_analyses[completion.request.request_id] = completion
        self.active_request = None
        self._active_worker = None

        request = completion.request
        is_current = (
            request.image_id == self.current_image_id
            and request.image_path == self.current_path
            and request.model_version == self.active_model_version
            and request.detector is self.detector
        )
        if completion.succeeded:
            if is_current:
                self.last_result = completion.result
                self.current_analysis = completion.analysis
                if completion.rendered_image is not None:
                    self._show_image(completion.rendered_image)
                self._show_analysis_counts(completion.analysis)
                self._enable_result_actions(True)
                detections = len(completion.result.detections)
                outcome = f"{detections} detection(s)" if detections else "no detections"
                self.status_label.setText(
                    f"Analysis succeeded for {request.image_path.name} "
                    f"(model {request.model_version}): {outcome}."
                )
            else:
                self.status_label.setText(
                    f"Analysis succeeded for {request.image_path.name} "
                    f"(model {request.model_version}); the current selection was not changed."
                )
        else:
            if is_current:
                self.last_result = None
                self.current_analysis = None
                self._show_analysis_counts(None)
                self._enable_result_actions(False)
            self.status_label.setText(
                f"Analysis failed for {request.image_path.name} "
                f"(model {request.model_version}): {completion.error}"
            )
        self._update_analysis_controls()

    def display_image_path(self, path: str | Path) -> None:
        try:
            validate_image_extension(path)
            validate_image_file_size(path, self.max_image_file_size_bytes)
            resolved_path = Path(path).expanduser().resolve()
            source_digest = source_image_sha256(resolved_path)
            image = load_image(
                resolved_path,
                max_file_size_bytes=self.max_image_file_size_bytes,
                max_pixels=self.max_image_pixels,
            )
            if source_image_sha256(resolved_path) != source_digest:
                raise ResultFileError("The source image changed while it was being opened.")
        except ResultFileError as error:
            self.status_label.setText(
                f"Could not open this image: {error}. Choose a readable JPG or PNG image."
            )
            return
        except ImageLoadError as error:
            self.status_label.setText(str(error))
            return
        self.current_path = resolved_path
        self.current_image_id = source_digest
        self.current_image = image
        self.last_result = None
        self.current_analysis = None
        self._show_analysis_counts(None)
        self._enable_result_actions(False)
        self._show_image(image)
        self._update_analysis_controls()
        if self.active_model_version is None:
            self.status_label.setText("Image loaded. Model not configured; detection is unavailable.")
            return
        self.status_label.setText(
            f"Image loaded. Ready to analyze with {self.active_model_version}."
        )
