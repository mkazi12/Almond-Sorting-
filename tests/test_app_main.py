from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from app import __main__ as desktop
from app.model_selection import ModelSelectionError


def test_desktop_launcher_loads_and_persists_explicit_selection():
    class_map = {17: "Almond"}
    detector = SimpleNamespace(model_label="rfdetr-nano:checkpoint@abc123")
    selection = SimpleNamespace(
        detector=detector,
        class_map=class_map,
        confidence_floor=0.6,
        model_version=detector.model_label,
    )
    store = Mock()
    application = Mock()
    application.exec.return_value = 0
    data_folder = "/user/app-data"
    with (
        patch.object(desktop, "load_model_selection", return_value=selection) as load_selection,
        patch.object(desktop, "ModelSelectionStore", return_value=store) as store_type,
        patch.object(desktop, "QApplication", return_value=application),
        patch.object(desktop, "MainWindow") as main_window,
    ):
        assert desktop.main([
            "--inference-config", "inference.json",
            "--model-settings", "active-model.json",
        ]) == 0

    store_type.assert_called_once_with(desktop.Path("active-model.json"))
    load_selection.assert_called_once_with(desktop.Path("inference.json"))
    store.save.assert_called_once_with(selection)
    main_window.assert_called_once_with(
        detector=detector,
        class_names=class_map,
        confidence_floor=0.6,
        model_label=detector.model_label,
        model_selection_store=store,
        initial_model_status=None,
    )


def test_desktop_launcher_restores_last_successful_selection():
    selection = SimpleNamespace(
        detector=SimpleNamespace(model_label="saved-v2"),
        class_map={1: "Almond"},
        confidence_floor=0.45,
        model_version="saved-v2",
    )
    store = Mock()
    application = Mock()
    application.exec.return_value = 0
    with (
        patch.object(desktop, "ModelSelectionStore", return_value=store),
        patch.object(desktop, "restore_model_selection", return_value=selection) as restore,
        patch.object(desktop, "load_model_selection") as load,
        patch.object(desktop, "QApplication", return_value=application),
        patch.object(desktop, "MainWindow") as main_window,
    ):
        assert desktop.main(["--model-settings", "active-model.json"]) == 0

    restore.assert_called_once_with(store)
    load.assert_not_called()
    main_window.assert_called_once_with(
        detector=selection.detector,
        class_names=selection.class_map,
        confidence_floor=0.45,
        model_label="saved-v2",
        model_selection_store=store,
        initial_model_status="Restored active model saved-v2.",
    )


def test_restore_failure_starts_unconfigured_and_displays_reason():
    store = Mock()
    application = Mock()
    application.exec.return_value = 0
    with (
        patch.object(desktop, "ModelSelectionStore", return_value=store),
        patch.object(
            desktop, "restore_model_selection",
            side_effect=ModelSelectionError("checkpoint is missing"),
        ),
        patch.object(desktop, "QApplication", return_value=application),
        patch.object(desktop, "MainWindow") as main_window,
    ):
        assert desktop.main(["--model-settings", "active-model.json"]) == 0

    main_window.assert_called_once_with(
        detector=None,
        class_names=None,
        confidence_floor=0.25,
        model_label=None,
        model_selection_store=store,
        initial_model_status=(
            "Could not restore the last active model: checkpoint is missing"
        ),
    )
    store.save.assert_not_called()
