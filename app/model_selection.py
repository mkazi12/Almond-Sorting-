"""Load, persist, and restore the desktop application's active model.

The persisted document is a snapshot of the successfully loaded inference
configuration, not merely a pointer to the source config file.  This prevents
later edits to that file from silently changing the model restored at startup.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from app.inference import Detector, confidence_value, validate_class_map
from app.rfdetr_adapter import load_detector, load_inference_config


SCHEMA_VERSION = 1
SETTINGS_FILE = "active-model.json"


class ModelSelectionError(ValueError):
    """A model selection could not be loaded, persisted, or restored."""


@dataclass(frozen=True)
class ActiveModelSelection:
    """A fully loaded model and the immutable settings that identify it."""

    detector: Detector
    model_version: str
    checkpoint: Path
    checkpoint_sha256: str
    class_map: Mapping[int, str]
    variant: str
    device: str
    confidence_floor: float

    def __post_init__(self) -> None:
        try:
            version = self.model_version.strip()
            if not version:
                raise ValueError("model version must be a nonblank string")
            checkpoint = Path(self.checkpoint).expanduser().resolve()
            if not isinstance(self.checkpoint_sha256, str) or not self.checkpoint_sha256:
                raise ValueError("checkpoint SHA-256 must be a nonblank string")
            validate_class_map(self.class_map)
            floor = confidence_value(self.confidence_floor)
            if not isinstance(self.variant, str) or not self.variant.strip():
                raise ValueError("variant must be a nonblank string")
            if not isinstance(self.device, str) or not self.device.strip():
                raise ValueError("device must be a nonblank string")
            object.__setattr__(self, "model_version", version)
            object.__setattr__(self, "checkpoint", checkpoint)
            object.__setattr__(self, "class_map", MappingProxyType(dict(self.class_map)))
            object.__setattr__(self, "confidence_floor", floor)
        except (OSError, TypeError, ValueError) as error:
            raise ModelSelectionError(str(error)) from error

    @property
    def model_id(self) -> str:
        """Stable ID used by analysis requests and saved results."""
        return self.model_version


@dataclass(frozen=True)
class PersistedModelSelection:
    model_version: str
    checkpoint: Path
    checkpoint_sha256: str
    class_map: Mapping[int, str]
    variant: str
    device: str
    confidence_floor: float


def default_model_selection_path() -> Path:
    """Return the per-user settings path without creating it."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "DINOS" / "Almond Sorting" / SETTINGS_FILE


def _checkpoint_sha256(detector) -> str:
    digest = getattr(getattr(detector, "checkpoint", None), "sha256", None)
    if not isinstance(digest, str) or not digest:
        raise ModelSelectionError("loaded detector does not expose its checkpoint SHA-256")
    return digest


def _model_version(detector) -> str:
    version = getattr(detector, "model_label", None)
    if not isinstance(version, str) or not version.strip():
        raise ModelSelectionError("loaded detector does not expose a model version")
    return version.strip()


def load_model_selection(
    config_path,
    *,
    detector_loader: Callable = load_detector,
) -> ActiveModelSelection:
    """Validate a config and fully load its detector before returning it."""
    config = load_inference_config(config_path)
    detector = detector_loader(
        config.checkpoint,
        config.class_map,
        variant=config.variant,
        device=config.device,
    )
    return ActiveModelSelection(
        detector=detector,
        model_version=_model_version(detector),
        checkpoint=config.checkpoint,
        checkpoint_sha256=_checkpoint_sha256(detector),
        class_map=config.class_map,
        variant=config.variant,
        device=config.device,
        confidence_floor=config.confidence_floor,
    )


class ModelSelectionStore:
    """Atomic JSON persistence for the last successful active selection."""

    def __init__(self, path) -> None:
        self.path = Path(path).expanduser()

    def save(self, selection: ActiveModelSelection) -> Path:
        if not isinstance(selection, ActiveModelSelection):
            raise ModelSelectionError("a loaded ActiveModelSelection is required")
        document = {
            "schema_version": SCHEMA_VERSION,
            "model_version": selection.model_version,
            "checkpoint": str(selection.checkpoint),
            "checkpoint_sha256": selection.checkpoint_sha256,
            "class_map": [
                {"category_id": category_id, "name": name}
                for category_id, name in sorted(selection.class_map.items())
            ],
            "variant": selection.variant,
            "device": selection.device,
            "confidence_floor": selection.confidence_floor,
        }
        temporary = None
        try:
            target = self.path.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(document, indent=2, allow_nan=False) + "\n"
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=target.parent,
                prefix=f".{target.name}-", suffix=".tmp", delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
            temporary = None
            return target
        except (OSError, TypeError, ValueError) as error:
            raise ModelSelectionError(f"cannot persist active model: {error}") from error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load(self) -> PersistedModelSelection | None:
        path = self.path.resolve()
        if not path.exists():
            return None
        try:
            document = json.loads(path.read_text(encoding="utf-8-sig"))
            expected = {
                "schema_version", "model_version", "checkpoint", "checkpoint_sha256",
                "class_map", "variant", "device", "confidence_floor",
            }
            if not isinstance(document, dict) or set(document) != expected:
                raise ValueError("settings have missing or unsupported fields")
            if document["schema_version"] != SCHEMA_VERSION:
                raise ValueError("unsupported settings schema version")
            classes = document["class_map"]
            if not isinstance(classes, list) or not classes:
                raise ValueError("class_map must be a nonempty array")
            class_map = {}
            for item in classes:
                if not isinstance(item, dict) or set(item) != {"category_id", "name"}:
                    raise ValueError("class_map entry is invalid")
                category_id = item["category_id"]
                if type(category_id) is not int or category_id in class_map:
                    raise ValueError("class IDs must be unique integers")
                class_map[category_id] = item["name"]
            validate_class_map(class_map)
            version = document["model_version"]
            digest = document["checkpoint_sha256"]
            variant, device = document["variant"], document["device"]
            if not isinstance(version, str) or not version.strip():
                raise ValueError("model_version must be a nonblank string")
            if not isinstance(digest, str) or not digest:
                raise ValueError("checkpoint_sha256 must be a nonblank string")
            if not isinstance(variant, str) or not variant.strip():
                raise ValueError("variant must be a nonblank string")
            if not isinstance(device, str) or not device.strip():
                raise ValueError("device must be a nonblank string")
            return PersistedModelSelection(
                model_version=version.strip(),
                checkpoint=Path(document["checkpoint"]).expanduser().resolve(),
                checkpoint_sha256=digest,
                class_map=MappingProxyType(class_map),
                variant=variant,
                device=device,
                confidence_floor=confidence_value(document["confidence_floor"]),
            )
        except (OSError, TypeError, ValueError) as error:
            raise ModelSelectionError(f"cannot read active-model settings {path}: {error}") from error


def restore_model_selection(
    store: ModelSelectionStore,
    *,
    detector_loader: Callable = load_detector,
) -> ActiveModelSelection | None:
    """Reload the exact persisted model, rejecting a changed checkpoint."""
    persisted = store.load()
    if persisted is None:
        return None
    try:
        detector = detector_loader(
            persisted.checkpoint,
            persisted.class_map,
            variant=persisted.variant,
            device=persisted.device,
        )
        digest = _checkpoint_sha256(detector)
        if digest != persisted.checkpoint_sha256:
            raise ModelSelectionError(
                "checkpoint no longer matches the last successful selection"
            )
        version = _model_version(detector)
        if version != persisted.model_version:
            raise ModelSelectionError(
                "loaded model version no longer matches the last successful selection"
            )
        return ActiveModelSelection(
            detector=detector,
            model_version=persisted.model_version,
            checkpoint=persisted.checkpoint,
            checkpoint_sha256=persisted.checkpoint_sha256,
            class_map=persisted.class_map,
            variant=persisted.variant,
            device=persisted.device,
            confidence_floor=persisted.confidence_floor,
        )
    except ModelSelectionError:
        raise
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        raise ModelSelectionError(f"cannot restore active model: {error}") from error
