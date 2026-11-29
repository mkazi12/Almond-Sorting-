"""Confidence-threshold slider for saved predictions.

These widgets only describe *what to show*. They never touch saved
predictions or the detector; ``MainWindow`` applies their state through
``app.detection_filter.filter_detections``.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

from app.detection_filter import format_threshold, threshold_steps


class ConfidenceThresholdControl(QWidget):
    """Slider from the saved prediction floor to 1 with an exact value label.

    Slider positions index into ``threshold_steps(floor)``: position 0 is the
    floor itself, so values below it cannot be selected.
    """

    threshold_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._steps: tuple[float, ...] = (1.0,)
        self.title_label = QLabel("Minimum confidence ≥")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("confidence_threshold_slider")
        self.slider.setMinimum(0)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(5)
        self.value_label = QLabel()
        self.value_label.setObjectName("confidence_threshold_value")
        self.value_label.setMinimumWidth(48)
        self.range_label = QLabel()
        self.range_label.setObjectName("confidence_threshold_range")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title_label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_label)
        layout.addWidget(self.range_label)
        self.slider.valueChanged.connect(self._slider_moved)
        self.set_floor(None)

    @property
    def floor(self) -> float | None:
        return self._steps[0] if self.isEnabled() else None

    @property
    def steps(self) -> tuple[float, ...]:
        return self._steps

    @property
    def threshold(self) -> float:
        """The exact value shown in ``value_label`` and used for filtering."""
        return self._steps[self.slider.value()]

    def set_floor(self, confidence_floor: float | None) -> None:
        """Configure the range for a saved result and reset to its floor.

        ``None`` disables the control when no successful analysis is shown.
        Does not emit ``threshold_changed``; the caller refreshes the view.
        """
        enabled = confidence_floor is not None
        self._steps = threshold_steps(confidence_floor) if enabled else (1.0,)
        blocked = self.slider.blockSignals(True)
        try:
            self.slider.setMaximum(len(self._steps) - 1)
            self.slider.setValue(0)
        finally:
            self.slider.blockSignals(blocked)
        self.setEnabled(enabled)
        if enabled:
            self.range_label.setText(
                f"(range {format_threshold(self._steps[0])}–{format_threshold(1.0)})"
            )
            self.setToolTip(
                "Shows saved detections whose confidence is greater than or equal "
                "to this value. The minimum is the confidence floor used when the "
                "predictions were created; inference is not rerun."
            )
        else:
            self.range_label.setText("")
            self.setToolTip("Run or open an analysis to filter detections.")
        self._update_label()

    def set_threshold(self, value: float) -> float:
        """Select the smallest available step that is >= ``value``.

        Values below the floor select the floor. Returns the applied threshold.
        """
        index = next(
            (i for i, step in enumerate(self._steps) if step >= value),
            len(self._steps) - 1,
        )
        self.slider.setValue(index)
        return self.threshold

    def _update_label(self) -> None:
        self.value_label.setText(format_threshold(self.threshold) if self.isEnabled() else "—")

    def _slider_moved(self, _position: int) -> None:
        self._update_label()
        self.threshold_changed.emit(self.threshold)
