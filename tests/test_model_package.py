import hashlib
import json
import zipfile
from unittest.mock import patch

import pytest

from app.checkpoint import sha256_file
from app.model_package import (
    CHECKPOINT_PATH, MANIFEST_PATH, SOURCE_RECORD_PATH, VALIDATION_PATH,
    ModelPackageError, export_model_package, import_model_package,
)
from tests.checkpoint_fakes import load_fake, write_fake_checkpoint


def make_registered_model(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = write_fake_checkpoint(
        run / "checkpoint_best_total.pth", class_names=("A", "B"), stripped=True
    )
    selection = {
        "metric": "validation mAP@[.50:.95]",
        "split": "valid",
        "source": "regular",
        "epoch": 3,
        "value": 0.72,
    }
    dataset = {
        "path": "dataset",
        "dataset_version": "almonds-v4",
        "dataset_content_hash": "dataset-content-hash",
        "class_map": {"1": "A", "2": "B"},
        "file_sha256": {"train/_annotations.coco.json": "train-hash"},
        "image_set_sha256": {"train": "images-hash", "valid": "valid-hash"},
        "image_counts": {"train": 10, "valid": 4},
    }
    record = {
        "schema_version": 1,
        "run_id": "20261129T120000Z-deadbeef",
        "status": "completed",
        "created_at": "2026-11-29T12:00:00+00:00",
        "completed_at": "2026-11-29T13:00:00+00:00",
        "variant": "nano",
        "device": "cpu",
        "seed": 17,
        "parameters": {"epochs": 4, "lr": 0.0001},
        "model_kwargs": {"device": "cpu"},
        "train_kwargs": {"run_test": False},
        "dependencies": {"pinned": {"rfdetr": "1.3.0"}},
        "environment": {"python": "3.12", "platform": "test"},
        "initial_checkpoint": {"path": "initial.pth", "sha256": "initial-hash"},
        "dataset": dataset,
        "test_set_policy": "validation-only",
        "lineage": None,
        "logs": {},
        "checkpoints": {
            "latest": None,
            "best": {
                "path": checkpoint.name,
                "sha256": sha256_file(checkpoint),
                "size_bytes": checkpoint.stat().st_size,
                "selected_by": selection,
                "class_names": ["A", "B"],
            },
        },
        "failure": None,
    }
    record_path = run / "run.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    evaluation = {
        "schema_version": 1,
        "evaluation_id": "evaluation-v4",
        "created_at": "2026-11-29T14:00:00+00:00",
        "checkpoint": {"sha256": record["checkpoints"]["best"]["sha256"]},
        "dataset": {
            "version": dataset["dataset_version"],
            "content_hash": dataset["dataset_content_hash"],
        },
        "settings": {"split": "valid", "confidence_floor": 0.5},
        "classes": [
            {"class_id": 1, "class_name": "A"},
            {"class_id": 2, "class_name": "B"},
        ],
        "metrics": {
            "average_precision": {"map_50": 0.84, "map_50_95": 0.72}
        },
        "summary": {
            "images": 4, "precision": 0.8, "recall": 0.75,
            "true_positives": 6, "false_positives": 1, "false_negatives": 2,
        },
    }
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation, indent=2) + "\n")
    return record_path, checkpoint, record, evaluation_path, evaluation


def test_export_contains_weights_identity_provenance_validation_and_exact_hashes(tmp_path):
    record_path, checkpoint, record, evaluation_path, evaluation = make_registered_model(tmp_path)
    output = tmp_path / "model.dinos-model.zip"

    exported = export_model_package(
        record_path,
        output,
        validation_report=evaluation_path,
        checkpoint_loader=load_fake,
    )

    assert exported.path == output.resolve()
    assert exported.sha256 == sha256_file(output)
    assert exported.model_id == record["run_id"]
    assert exported.checkpoint_sha256 == sha256_file(checkpoint)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            MANIFEST_PATH, CHECKPOINT_PATH, SOURCE_RECORD_PATH, VALIDATION_PATH,
        }
        manifest = json.loads(archive.read(MANIFEST_PATH))
        assert manifest["model"] == {
            "model_id": record["run_id"],
            "version": record["run_id"],
            "variant": "nano",
            "checkpoint": CHECKPOINT_PATH,
            "checkpoint_sha256": sha256_file(checkpoint),
            "class_map": [
                {"category_id": 1, "name": "A"},
                {"category_id": 2, "name": "B"},
            ],
        }
        assert manifest["provenance"]["dataset"] == record["dataset"]
        assert manifest["provenance"]["training"]["seed"] == 17
        assert manifest["validation"]["training_selection"] == (
            record["checkpoints"]["best"]["selected_by"]
        )
        assert manifest["validation"]["evaluation"]["summary"] == evaluation["summary"]
        for name, integrity in manifest["files"].items():
            data = archive.read(name)
            assert integrity["sha256"] == hashlib.sha256(data).hexdigest()
            assert integrity["size_bytes"] == len(data)
        assert manifest["source"]["model_record_sha256"] == hashlib.sha256(
            archive.read(SOURCE_RECORD_PATH)
        ).hexdigest()


def test_reimport_uses_normal_checkpoint_validator_and_restores_metadata(tmp_path):
    record_path, checkpoint, record, evaluation_path, _ = make_registered_model(tmp_path)
    package = tmp_path / "model.zip"
    export_model_package(
        record_path, package, validation_report=evaluation_path,
        checkpoint_loader=load_fake,
    )

    imported = import_model_package(
        package, tmp_path / "imported", checkpoint_loader=load_fake
    )

    assert imported.checkpoint.is_file()
    assert imported.checkpoint_sha256 == sha256_file(checkpoint)
    assert sha256_file(imported.checkpoint) == sha256_file(checkpoint)
    assert dict(imported.class_map) == {1: "A", 2: "B"}
    assert imported.model_id == record["run_id"]
    assert imported.model_version == record["run_id"]
    assert imported.variant == "nano"
    assert imported.source_record.is_file()
    assert imported.training_provenance["dataset"] == record["dataset"]
    assert imported.validation["evaluation"]["evaluation_id"] == "evaluation-v4"


def test_missing_checkpoint_has_specific_error_and_publishes_nothing(tmp_path):
    record_path, checkpoint, _, _, _ = make_registered_model(tmp_path)
    checkpoint.unlink()
    output = tmp_path / "model.zip"

    with pytest.raises(ModelPackageError, match="required checkpoint file is missing"):
        export_model_package(record_path, output, checkpoint_loader=load_fake)

    assert not output.exists()
    assert not list(tmp_path.glob(".model.zip-*.tmp"))


def test_failed_archive_write_does_not_publish_incomplete_package(tmp_path):
    record_path, _, _, _, _ = make_registered_model(tmp_path)
    output = tmp_path / "model.zip"

    with patch("app.model_package.zipfile.ZipFile.write", side_effect=OSError("disk full")):
        with pytest.raises(ModelPackageError, match="disk full"):
            export_model_package(record_path, output, checkpoint_loader=load_fake)

    assert not output.exists()
    assert not list(tmp_path.glob(".model.zip-*.tmp"))


def test_mismatched_validation_report_is_rejected(tmp_path):
    record_path, _, _, evaluation_path, evaluation = make_registered_model(tmp_path)
    evaluation["checkpoint"]["sha256"] = "wrong-checkpoint"
    evaluation_path.write_text(json.dumps(evaluation))

    with pytest.raises(ModelPackageError, match="checkpoint SHA-256 does not match"):
        export_model_package(
            record_path, tmp_path / "model.zip",
            validation_report=evaluation_path,
            checkpoint_loader=load_fake,
        )


def test_tampered_package_is_not_imported_or_reported_successful(tmp_path):
    record_path, _, _, _, _ = make_registered_model(tmp_path)
    package = tmp_path / "model.zip"
    export_model_package(record_path, package, checkpoint_loader=load_fake)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(package) as source, zipfile.ZipFile(tampered, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == CHECKPOINT_PATH:
                data += b"tampered"
            target.writestr(name, data)

    destination = tmp_path / "imported"
    with pytest.raises(ModelPackageError, match="SHA-256 mismatch"):
        import_model_package(tampered, destination, checkpoint_loader=load_fake)

    assert not destination.exists()
    assert not list(tmp_path.glob(".imported-*"))
