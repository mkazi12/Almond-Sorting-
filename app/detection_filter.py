"""View-only filtering of saved predictions (SCRUM-99 / SCRUM-100).

Filtering never reruns inference and never changes a saved record. It returns
new ``InferenceResult`` objects that contain a subset of the original,
unchanged ``Detection`` records so the same validated renderer can draw them.

One combined rule decides visibility everywhere (overlay boxes and counts):

    detection is visible  <=>  detection.confidence >= threshold
                               and detection.category_id in visible classes

The selectable thresholds start at the saved prediction confidence floor
(the lowest confidence the model was asked to return) and end at 1. Values
between are whole hundredths, so the value shown to the operator is exactly
the value used by the rule above.
"""

import math
from collections.abc import Iterable, Mapping

from app.inference import InferenceResult, confidence_value, validate_class_map

THRESHOLD_STEP_DIVISOR = 100


def threshold_steps(confidence_floor: float) -> tuple[float, ...]:
    """Return every selectable threshold: the exact floor, then hundredths up to 1.

    The first entry is always the saved floor itself, even when it is not a
    whole hundredth (for example 0.333), so the minimum never hides a saved
    prediction and values below the floor cannot be selected.
    """
    floor = confidence_value(confidence_floor)
    # Smallest whole hundredth strictly above the floor, robust to float noise
    # such as 0.29 * 100 == 28.999999999999996.
    first = math.floor(floor * THRESHOLD_STEP_DIVISOR) + 1
    while first > 0 and (first - 1) / THRESHOLD_STEP_DIVISOR > floor:
        first -= 1
    while first / THRESHOLD_STEP_DIVISOR <= floor:
        first += 1
    above = tuple(
        step / THRESHOLD_STEP_DIVISOR
        for step in range(first, THRESHOLD_STEP_DIVISOR + 1)
    )
    return (floor, *above)


def format_threshold(value: float) -> str:
    """Display a threshold without rounding it to a different number.

    Whole hundredths show as two decimals (``0.30``); any other value, such as
    an off-grid saved floor, uses Python's shortest round-trip form so the
    text parses back to exactly the threshold used for filtering.
    """
    value = confidence_value(value)
    hundredths = round(value * THRESHOLD_STEP_DIVISOR)
    if hundredths / THRESHOLD_STEP_DIVISOR == value:
        return f"{value:.2f}"
    return repr(value)


def validate_threshold(result: InferenceResult, threshold: float) -> float:
    """Reject thresholds below the saved floor or above 1."""
    if not isinstance(result, InferenceResult):
        raise ValueError("Filtering requires a saved InferenceResult.")
    threshold = confidence_value(threshold)
    if threshold < result.confidence_floor:
        raise ValueError(
            "Confidence threshold cannot be below the saved prediction floor "
            f"({format_threshold(result.confidence_floor)})."
        )
    return threshold


def passes_threshold(confidence: float, threshold: float) -> bool:
    """The single confidence rule: inclusive at the displayed threshold."""
    return confidence >= threshold


def filter_detections(
    result: InferenceResult,
    *,
    threshold: float,
    visible_class_ids: Iterable[int] | None = None,
) -> InferenceResult:
    """Return the visible subset; ``result`` and its detections are untouched.

    ``visible_class_ids=None`` means every class is visible. The confidence
    rule is applied first, then class visibility, as in the acceptance
    criteria; both are pure predicates so the order does not change the set.
    """
    threshold = validate_threshold(result, threshold)
    visible = None if visible_class_ids is None else frozenset(visible_class_ids)
    kept = tuple(
        detection for detection in result.detections
        if passes_threshold(detection.confidence, threshold)
        and (visible is None or detection.category_id in visible)
    )
    return InferenceResult(
        result.image_width, result.image_height, result.confidence_floor, kept
    )


def class_counts(result: InferenceResult, class_names: Mapping[int, str]) -> dict[int, int]:
    """Count detections per configured class, including zero entries."""
    validate_class_map(class_names)
    counts = {category_id: 0 for category_id in sorted(class_names)}
    for detection in result.detections:
        if detection.category_id not in counts:
            raise ValueError(f"No configured class name for category {detection.category_id}.")
        counts[detection.category_id] += 1
    return counts
