import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app.model_selection import (
    ActiveModelSelection, ModelSelectionError, ModelSelectionStore,
    load_model_selection, restore_model_selection,
)


def detector(version="rfdetr-nano:best.pth@abc123", digest="abc123"):
    return SimpleNamespace(
        model_label=version,
        checkpoint=SimpleNamespace(sha256=digest),
    )


def selection(tmp_path, *, version="rfdetr-nano:best.pth@abc123", digest="abc123"):
    return ActiveModelSelection(
        detector=detector(version, digest),
        model_version=version,
        checkpoint=tmp_path / "best.pth",
        checkpoint_sha256=digest,
        class_map={1: "Almond", 2: "Foreign material"},
        variant="nano",
        device="cpu",
        confidence_floor=0.4,
    )


def test_config_is_fully_loaded_before_a_selection_is_returned(tmp_path):
    config = SimpleNamespace(
        checkpoint=tmp_path / "best.pth",
        class_map={1: "Almond"},
        variant="nano",
        device="cpu",
        confidence_floor=0.5,
    )
    loaded_detector = detector()
    loader = Mock(return_value=loaded_detector)
    with patch("app.model_selection.load_inference_config", return_value=config):
        loaded = load_model_selection(tmp_path / "inference.json", detector_loader=loader)

    loader.assert_called_once_with(
        config.checkpoint, config.class_map, variant="nano", device="cpu"
    )
    assert loaded.detector is loaded_detector
    assert loaded.model_version == loaded_detector.model_label
    assert loaded.confidence_floor == 0.5


def test_successful_selection_roundtrips_through_atomic_settings(tmp_path):
    active = selection(tmp_path)
    store = ModelSelectionStore(tmp_path / "settings" / "active-model.json")

    saved = store.save(active)
    restored_detector = detector()
    restored = restore_model_selection(store, detector_loader=Mock(return_value=restored_detector))

    assert saved.is_file()
    assert restored.detector is restored_detector
    assert restored.model_version == active.model_version
    assert dict(restored.class_map) == dict(active.class_map)
    assert restored.checkpoint == active.checkpoint
    assert restored.confidence_floor == active.confidence_floor


def test_restore_rejects_checkpoint_that_changed_after_selection(tmp_path):
    active = selection(tmp_path)
    store = ModelSelectionStore(tmp_path / "active-model.json")
    store.save(active)
    changed = detector("rfdetr-nano:best.pth@changed", "changed")

    with pytest.raises(ModelSelectionError, match="checkpoint no longer matches"):
        restore_model_selection(store, detector_loader=Mock(return_value=changed))


def test_invalid_settings_are_reported_instead_of_partly_loaded(tmp_path):
    path = tmp_path / "active-model.json"
    path.write_text(json.dumps({"schema_version": 1, "checkpoint": "best.pth"}))

    with pytest.raises(ModelSelectionError, match="missing or unsupported fields"):
        ModelSelectionStore(path).load()


def test_failed_atomic_update_preserves_previous_successful_selection(tmp_path):
    store = ModelSelectionStore(tmp_path / "active-model.json")
    original = selection(tmp_path)
    replacement = selection(
        tmp_path, version="rfdetr-small:new.pth@def456", digest="def456"
    )
    store.save(original)

    with patch("app.model_selection.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(ModelSelectionError, match="disk full"):
            store.save(replacement)

    assert store.load().model_version == original.model_version


def test_absent_settings_mean_no_previous_selection(tmp_path):
    store = ModelSelectionStore(tmp_path / "active-model.json")
    assert store.load() is None
    assert restore_model_selection(store, detector_loader=Mock()) is None
