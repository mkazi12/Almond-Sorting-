"""Confidence-threshold slider and per-class visibility legend.

These widgets only describe *what to show*. They never touch saved
predictions or the detector; ``MainWindow`` applies their state through
``app.detection_filter.filter_detections``.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QWidget,
)

from app.detection_filter import format_threshold, threshold_steps
from app.inference import validate_class_map
from app.ui.overlays import class_color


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


@dataclass
class ClassLegendEntry:
    """One configured class: toggle, color swatch (legend) and count."""

    category_id: int
    name: str
    color: QColor
    checkbox: QCheckBox
    swatch: QLabel
    count_label: QLabel


class ClassVisibilityPanel(QWidget):
    """One visibility toggle and legend entry per configured class."""

    visibility_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries: dict[int, ClassLegendEntry] = {}
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setColumnStretch(1, 1)
        self.empty_label = QLabel("Classes appear here after an analysis is shown.")
        self.empty_label.setObjectName("class_legend_empty")
        self._grid.addWidget(self.empty_label, 0, 0, 1, 3)
        self.setEnabled(False)

    @property
    def visible_class_ids(self) -> frozenset[int]:
        return frozenset(
            category_id for category_id, entry in self.entries.items()
            if entry.checkbox.isChecked()
        )

    @property
    def class_ids(self) -> tuple[int, ...]:
        return tuple(self.entries)

    def set_classes(
        self,
        class_names: Mapping[int, str] | None,
        totals: Mapping[int, int] | None = None,
    ) -> None:
        """Rebuild entries for exactly the configured classes, all visible.

        Uses the saved display names and the same ``class_color`` as the
        overlay. Does not emit ``visibility_changed``.
        """
        self._clear()
        if not class_names:
            self.empty_label.show()
            self.setEnabled(False)
            return
        validate_class_map(class_names)
        self.empty_label.hide()
        totals = totals or {}
        for row, category_id in enumerate(sorted(class_names)):
            name = class_names[category_id]
            color = class_color(category_id)
            swatch = QLabel()
            swatch.setObjectName(f"class_swatch_{category_id}")
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(
                f"background-color: {color.name()}; border: 1px solid #444;"
            )
            swatch.setToolTip(f"Overlay color for {name}")
            checkbox = QCheckBox(name)
            checkbox.setObjectName(f"class_toggle_{category_id}")
            checkbox.setChecked(True)
            checkbox.setToolTip(f"Show or hide {name} boxes (class ID {category_id}).")
            checkbox.toggled.connect(self._toggled)
            count_label = QLabel()
            count_label.setObjectName(f"class_count_{category_id}")
            self._grid.addWidget(swatch, row + 1, 0)
            self._grid.addWidget(checkbox, row + 1, 1)
            self._grid.addWidget(count_label, row + 1, 2)
            self.entries[category_id] = ClassLegendEntry(
                category_id, name, color, checkbox, swatch, count_label
            )
        self.setEnabled(True)
        self.set_counts(totals, totals)

    def set_class_visible(self, category_id: int, visible: bool) -> None:
        self.entries[category_id].checkbox.setChecked(visible)

    def set_counts(self, visible: Mapping[int, int], totals: Mapping[int, int]) -> None:
        """Show ``visible of total`` per class; zero-detection classes say so.

        Hidden is checked first so the legend agrees with the summary line.
        """
        for category_id, entry in self.entries.items():
            total = totals.get(category_id, 0)
            shown = visible.get(category_id, 0)
            if not entry.checkbox.isChecked():
                entry.count_label.setText(f"hidden ({total} saved)")
                entry.count_label.setToolTip("")
            elif total == 0:
                entry.count_label.setText("no detections in this result")
                entry.count_label.setToolTip(
                    f"{entry.name} is a configured class, but this result has no saved "
                    "detections for it. Toggling it is still allowed."
                )
            else:
                entry.count_label.setText(f"{shown} of {total} shown")
                entry.count_label.setToolTip("")

    def _clear(self) -> None:
        for entry in self.entries.values():
            for widget in (entry.swatch, entry.checkbox, entry.count_label):
                self._grid.removeWidget(widget)
                widget.deleteLater()
        self.entries = {}

    def _toggled(self, _checked: bool) -> None:
        self.visibility_changed.emit()
