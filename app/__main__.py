"""Desktop launcher: python -m app."""

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from app.checkpoint import CheckpointError
from app.model_selection import (
    ModelSelectionError, ModelSelectionStore, default_model_selection_path,
    load_model_selection, restore_model_selection,
)
from app.ui.main_window import MainWindow
from app.view_preferences import ViewPreferenceStore


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DINOS almond image analysis.")
    parser.add_argument(
        "--inference-config",
        type=Path,
        help="load an RF-DETR checkpoint and class map from this inference JSON",
    )
    parser.add_argument(
        "--model-settings",
        type=Path,
        default=default_model_selection_path(),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    store = ModelSelectionStore(args.model_settings)
    selection = None
    initial_model_status = None
    if args.inference_config is not None:
        try:
            selection = load_model_selection(args.inference_config)
            store.save(selection)
        except (CheckpointError, ModelSelectionError, ImportError, OSError, ValueError) as error:
            parser.error(f"Could not load the RF-DETR model: {error}")
    else:
        try:
            selection = restore_model_selection(store)
        except (CheckpointError, ModelSelectionError, ImportError, OSError, ValueError) as error:
            initial_model_status = f"Could not restore the last active model: {error}"
        if selection is not None:
            initial_model_status = f"Restored active model {selection.model_version}."

    application = QApplication([sys.argv[0]])
    # The names pick the per-user data folder, for example
    # ~/Library/Application Support/DINOS/DINOS Almond Detection on macOS.
    application.setOrganizationName("DINOS")
    application.setApplicationName("DINOS Almond Detection")
    data_folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    window = MainWindow(
        detector=selection.detector if selection is not None else None,
        class_names=selection.class_map if selection is not None else None,
        confidence_floor=selection.confidence_floor if selection is not None else 0.25,
        model_label=selection.model_version if selection is not None else None,
        model_selection_store=store,
        initial_model_status=initial_model_status,
    )
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
