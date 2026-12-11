"""Export and import portable, integrity-checked RF-DETR model packages.

Package layout (ZIP, schema version 1)::

    model-package.json
    weights/checkpoint.pth
    metadata/run.json
    metadata/validation.json       # optional full evaluation report

The manifest hashes every payload file.  Import extracts to a temporary
directory, verifies every hash and the source run identity, then applies the
same checkpoint/class-map validator used by training artifacts and inference.
Only a completely validated directory is published to the destination.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from app.checkpoint import CheckpointError, check_class_map, read_checkpoint, sha256_file
from app.inference import validate_class_map
from app.run_artifacts import RUN_RECORD


SCHEMA_VERSION = 1
PACKAGE_TYPE = "dinos-rfdetr-model"
MANIFEST_PATH = "model-package.json"
CHECKPOINT_PATH = "weights/checkpoint.pth"
SOURCE_RECORD_PATH = "metadata/run.json"
VALIDATION_PATH = "metadata/validation.json"


class ModelPackageError(RuntimeError):
    """A specific package operation failed without publishing partial output."""

    def __init__(self, operation: str, path, detail) -> None:
        self.operation = operation
        self.path = Path(path)
        self.detail = str(detail)
        super().__init__(f"{operation} failed for {self.path}: {self.detail}")


@dataclass(frozen=True)
class ExportedModelPackage:
    path: Path
    sha256: str
    model_id: str
    model_version: str
    checkpoint_sha256: str


@dataclass(frozen=True)
class ImportedModelPackage:
    root: Path
    checkpoint: Path
    checkpoint_sha256: str
    model_id: str
    model_version: str
    variant: str
    class_map: Mapping[int, str]
    training_provenance: Mapping
    validation: Mapping
    source_record: Path
    manifest: Mapping


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path, label: str) -> tuple[dict, bytes]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ModelPackageError(f"read {label}", path, error) from error
    if not isinstance(value, dict):
        raise ModelPackageError(f"read {label}", path, "expected a JSON object")
    return value, raw


def _nonblank(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonblank string")
    return value.strip()


def _class_map(value) -> dict[int, str]:
    if not isinstance(value, dict) or not value:
        raise ValueError("dataset.class_map must be a nonempty object")
    result = {}
    for key, name in value.items():
        try:
            category_id = int(key)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid class ID {key!r}") from error
        if isinstance(key, str) and str(category_id) != key:
            raise ValueError(f"invalid class ID {key!r}")
        if category_id in result:
            raise ValueError(f"duplicate class ID {category_id}")
        result[category_id] = name
    validate_class_map(result)
    return dict(sorted(result.items()))


def _class_rows(class_map: Mapping[int, str]) -> list[dict]:
    return [
        {"category_id": category_id, "name": name}
        for category_id, name in sorted(class_map.items())
    ]


def _rows_class_map(value) -> dict[int, str]:
    if not isinstance(value, list) or not value:
        raise ValueError("model.class_map must be a nonempty array")
    result = {}
    for row in value:
        if not isinstance(row, dict) or set(row) != {"category_id", "name"}:
            raise ValueError("model.class_map entry is invalid")
        category_id = row["category_id"]
        if type(category_id) is not int or category_id in result:
            raise ValueError("model class IDs must be unique integers")
        result[category_id] = row["name"]
    validate_class_map(result)
    return result


def _checkpoint_reference(record: dict, record_path: Path) -> tuple[dict, Path]:
    if record.get("status") != "completed":
        raise ModelPackageError(
            "validate model record", record_path,
            "only a completed run can be exported",
        )
    checkpoints = record.get("checkpoints")
    best = checkpoints.get("best") if isinstance(checkpoints, dict) else None
    if not isinstance(best, dict):
        raise ModelPackageError(
            "validate model record", record_path,
            "completed run has no best checkpoint reference",
        )
    try:
        reference = Path(_nonblank(best.get("path"), "checkpoints.best.path")).expanduser()
        if not reference.is_absolute():
            reference = record_path.parent / reference
        return best, reference.resolve()
    except (OSError, TypeError, ValueError) as error:
        raise ModelPackageError("validate model record", record_path, error) from error


def _training_provenance(record: dict) -> dict:
    fields = (
        "created_at", "completed_at", "device", "seed", "parameters",
        "model_kwargs", "train_kwargs", "dependencies", "environment",
        "initial_checkpoint", "test_set_policy", "lineage",
    )
    return {field: record.get(field) for field in fields}


def _validation_metadata(record: dict, report: dict | None = None) -> dict:
    best = record["checkpoints"]["best"]
    metadata = {"training_selection": best.get("selected_by"), "evaluation": None}
    if report is not None:
        metrics = report.get("metrics")
        average_precision = metrics.get("average_precision") if isinstance(metrics, dict) else None
        metadata["evaluation"] = {
            "evaluation_id": report.get("evaluation_id"),
            "created_at": report.get("created_at"),
            "settings": report.get("settings"),
            "summary": report.get("summary"),
            "average_precision": average_precision,
        }
    return metadata


def _validate_evaluation(
    report: dict,
    path: Path,
    *,
    checkpoint_sha256: str,
    dataset: dict,
    class_map: Mapping[int, str],
) -> None:
    try:
        checkpoint = report["checkpoint"]
        report_dataset = report["dataset"]
        classes = {
            row["class_id"]: row["class_name"] for row in report["classes"]
        }
        if checkpoint["sha256"] != checkpoint_sha256:
            raise ValueError("checkpoint SHA-256 does not match the selected model")
        if report_dataset["version"] != dataset.get("dataset_version"):
            raise ValueError("dataset version does not match the training record")
        expected_hash = dataset.get("dataset_content_hash")
        if expected_hash is not None and report_dataset.get("content_hash") != expected_hash:
            raise ValueError("dataset content hash does not match the training record")
        if classes != dict(class_map):
            raise ValueError("class map does not match the selected model")
        if not isinstance(report.get("summary"), dict):
            raise ValueError("validation summary is missing")
    except (KeyError, TypeError, ValueError) as error:
        raise ModelPackageError("validate validation report", path, error) from error


def _file_entry(data_or_path, role: str) -> dict:
    if isinstance(data_or_path, bytes):
        return {
            "role": role,
            "sha256": _sha256_bytes(data_or_path),
            "size_bytes": len(data_or_path),
        }
    path = Path(data_or_path)
    return {
        "role": role,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def export_model_package(
    model_record,
    output_path,
    *,
    validation_report=None,
    overwrite: bool = False,
    checkpoint_loader=None,
) -> ExportedModelPackage:
    """Bundle one completed run's best checkpoint and provenance into a ZIP."""
    record_path = Path(model_record).expanduser().resolve()
    if record_path.is_dir():
        record_path = record_path / RUN_RECORD
    target = Path(output_path).expanduser().resolve()
    temporary = None
    try:
        record, record_bytes = _read_json(record_path, "model record")
        best, checkpoint_path = _checkpoint_reference(record, record_path)
        if not checkpoint_path.is_file():
            raise ModelPackageError(
                "read checkpoint", checkpoint_path, "required checkpoint file is missing"
            )
        dataset = record.get("dataset")
        if not isinstance(dataset, dict):
            raise ModelPackageError(
                "validate model record", record_path, "dataset provenance is missing"
            )
        try:
            model_id = _nonblank(record.get("run_id"), "run_id")
            model_version = _nonblank(
                record.get("model_version", model_id), "model_version"
            )
            variant = _nonblank(record.get("variant"), "variant")
            class_map = _class_map(dataset.get("class_map"))
            expected_digest = _nonblank(best.get("sha256"), "checkpoints.best.sha256")
        except (TypeError, ValueError) as error:
            raise ModelPackageError("validate model record", record_path, error) from error

        try:
            checkpoint = read_checkpoint(checkpoint_path, loader=checkpoint_loader)
            check_class_map(checkpoint, class_map)
        except CheckpointError as error:
            raise ModelPackageError("validate checkpoint", checkpoint_path, error) from error
        if checkpoint.sha256 != expected_digest:
            raise ModelPackageError(
                "validate checkpoint", checkpoint_path,
                "file SHA-256 does not match the model record",
            )
        if best.get("size_bytes") is not None and best["size_bytes"] != checkpoint.size_bytes:
            raise ModelPackageError(
                "validate checkpoint", checkpoint_path,
                "file size does not match the model record",
            )

        validation_document = None
        validation_bytes = None
        validation_path = None
        if validation_report is not None:
            validation_path = Path(validation_report).expanduser().resolve()
            validation_document, validation_bytes = _read_json(
                validation_path, "validation report"
            )
            _validate_evaluation(
                validation_document,
                validation_path,
                checkpoint_sha256=checkpoint.sha256,
                dataset=dataset,
                class_map=class_map,
            )

        files = {
            CHECKPOINT_PATH: _file_entry(checkpoint_path, "checkpoint"),
            SOURCE_RECORD_PATH: _file_entry(record_bytes, "source_model_record"),
        }
        if validation_bytes is not None:
            files[VALIDATION_PATH] = _file_entry(validation_bytes, "validation_report")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "package_type": PACKAGE_TYPE,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": {
                "model_record": SOURCE_RECORD_PATH,
                "model_record_sha256": files[SOURCE_RECORD_PATH]["sha256"],
                "run_id": model_id,
            },
            "model": {
                "model_id": model_id,
                "version": model_version,
                "variant": variant,
                "checkpoint": CHECKPOINT_PATH,
                "checkpoint_sha256": checkpoint.sha256,
                "class_map": _class_rows(class_map),
            },
            "provenance": {
                "dataset": dataset,
                "training": _training_provenance(record),
            },
            "validation": _validation_metadata(record, validation_document),
            "files": files,
        }
        manifest_bytes = _json_bytes(manifest)

        if target.exists() and not overwrite:
            raise ModelPackageError("publish package", target, "output already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w+b", dir=target.parent, prefix=f".{target.name}-",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            archive.writestr(MANIFEST_PATH, manifest_bytes)
            archive.write(checkpoint_path, CHECKPOINT_PATH)
            archive.writestr(SOURCE_RECORD_PATH, record_bytes)
            if validation_bytes is not None:
                archive.writestr(VALIDATION_PATH, validation_bytes)
        with open(temporary, "rb+") as handle:
            os.fsync(handle.fileno())
        package_digest = sha256_file(temporary)
        if overwrite:
            os.replace(temporary, target)
            temporary = None
        else:
            os.link(temporary, target)
        return ExportedModelPackage(
            path=target,
            sha256=package_digest,
            model_id=model_id,
            model_version=model_version,
            checkpoint_sha256=checkpoint.sha256,
        )
    except ModelPackageError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, zipfile.BadZipFile) as error:
        raise ModelPackageError("export package", target, error) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and not name.endswith("/")
    )


def _manifest_file_roles(files) -> dict[str, str]:
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest files must be a nonempty object")
    roles = {}
    for name, entry in files.items():
        if not _safe_member(name) or not isinstance(entry, dict):
            raise ValueError(f"invalid package file entry: {name!r}")
        if set(entry) != {"role", "sha256", "size_bytes"}:
            raise ValueError(f"invalid integrity metadata for {name}")
        role, digest, size = entry["role"], entry["sha256"], entry["size_bytes"]
        if not isinstance(role, str) or role in roles:
            raise ValueError(f"invalid or duplicate file role for {name}")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"invalid SHA-256 for {name}")
        if type(size) is not int or size < 0:
            raise ValueError(f"invalid size for {name}")
        roles[role] = name
    if roles.get("checkpoint") is None or roles.get("source_model_record") is None:
        raise ValueError("package is missing a required checkpoint or model record")
    if roles["checkpoint"] != CHECKPOINT_PATH:
        raise ValueError("checkpoint is not stored at the package checkpoint path")
    if roles["source_model_record"] != SOURCE_RECORD_PATH:
        raise ValueError("model record is not stored at the package metadata path")
    if "validation_report" in roles and roles["validation_report"] != VALIDATION_PATH:
        raise ValueError("validation report is not stored at the package metadata path")
    return roles


def _load_manifest(archive: zipfile.ZipFile, package_path: Path) -> tuple[dict, bytes]:
    try:
        raw = archive.read(MANIFEST_PATH)
        manifest = json.loads(raw.decode("utf-8-sig"))
    except (KeyError, UnicodeError, ValueError, zipfile.BadZipFile) as error:
        raise ModelPackageError("read package manifest", package_path, error) from error
    if not isinstance(manifest, dict):
        raise ModelPackageError("read package manifest", package_path, "expected a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ModelPackageError("read package manifest", package_path, "unsupported schema version")
    if manifest.get("package_type") != PACKAGE_TYPE:
        raise ModelPackageError("read package manifest", package_path, "unexpected package type")
    return manifest, raw


def _extract_and_verify(
    archive: zipfile.ZipFile,
    stage: Path,
    manifest: dict,
    manifest_bytes: bytes,
    package_path: Path,
) -> dict[str, Path]:
    try:
        roles = _manifest_file_roles(manifest.get("files"))
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("archive contains duplicate file names")
        if any(not _safe_member(name) for name in names):
            raise ValueError("archive contains an unsafe file path")
        expected = {MANIFEST_PATH, *manifest["files"]}
        if set(names) != expected:
            raise ValueError("archive contents do not match the manifest")
        manifest_target = stage / MANIFEST_PATH
        manifest_target.write_bytes(manifest_bytes)
        extracted = {}
        for name, integrity in manifest["files"].items():
            destination = stage.joinpath(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with archive.open(name, "r") as source, open(destination, "wb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                output.flush()
                os.fsync(output.fileno())
            if digest.hexdigest() != integrity["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            if size != integrity["size_bytes"]:
                raise ValueError(f"size mismatch for {name}")
            extracted[integrity["role"]] = destination
        return {**roles, **{f"path:{role}": path for role, path in extracted.items()}}
    except (OSError, RuntimeError, TypeError, ValueError, zipfile.BadZipFile) as error:
        raise ModelPackageError("verify package files", package_path, error) from error


def _verify_package_metadata(
    manifest: dict,
    paths: dict[str, Path],
    package_path: Path,
) -> tuple[dict, dict[int, str]]:
    record_path = paths["path:source_model_record"]
    record, record_bytes = _read_json(record_path, "packaged model record")
    try:
        model = manifest["model"]
        source = manifest["source"]
        dataset = record["dataset"]
        best = record["checkpoints"]["best"]
        class_map = _rows_class_map(model["class_map"])
        if record.get("status") != "completed":
            raise ValueError("packaged source record is not a completed run")
        if source["run_id"] != record["run_id"] or model["model_id"] != record["run_id"]:
            raise ValueError("model ID differs from the packaged source record")
        if model["version"] != record.get("model_version", record["run_id"]):
            raise ValueError("model version differs from the packaged source record")
        if source["model_record"] != paths["source_model_record"]:
            raise ValueError("model-record path differs from the file manifest")
        if source["model_record_sha256"] != _sha256_bytes(record_bytes):
            raise ValueError("source model-record hash does not match")
        if model["variant"] != record["variant"]:
            raise ValueError("model variant differs from the packaged source record")
        if class_map != _class_map(dataset["class_map"]):
            raise ValueError("class map differs from the packaged source record")
        if model["checkpoint_sha256"] != best["sha256"]:
            raise ValueError("checkpoint identity differs from the packaged source record")
        if model["checkpoint"] != paths["checkpoint"]:
            raise ValueError("checkpoint path differs from the file manifest")
        if manifest["provenance"]["dataset"] != dataset:
            raise ValueError("dataset provenance differs from the packaged source record")
        if manifest["provenance"]["training"] != _training_provenance(record):
            raise ValueError("training provenance differs from the packaged source record")
        if manifest["validation"]["training_selection"] != best.get("selected_by"):
            raise ValueError("training validation summary differs from the source record")
    except (KeyError, TypeError, ValueError) as error:
        raise ModelPackageError("validate package metadata", package_path, error) from error
    evaluation_path = paths.get("path:validation_report")
    if evaluation_path is None:
        if manifest["validation"].get("evaluation") is not None:
            raise ModelPackageError(
                "validate package metadata", package_path,
                "validation metadata has no packaged report",
            )
    else:
        report, _ = _read_json(evaluation_path, "packaged validation report")
        _validate_evaluation(
            report,
            evaluation_path,
            checkpoint_sha256=best["sha256"],
            dataset=record["dataset"],
            class_map=class_map,
        )
        if manifest["validation"] != _validation_metadata(record, report):
            raise ModelPackageError(
                "validate package metadata", package_path,
                "validation metadata differs from the packaged report",
            )
    return record, class_map


def import_model_package(
    package_path,
    destination,
    *,
    checkpoint_loader=None,
) -> ImportedModelPackage:
    """Verify and atomically extract a model package for normal loading."""
    package = Path(package_path).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    stage = None
    try:
        if not package.is_file():
            raise ModelPackageError("read package", package, "package file is missing")
        if target.exists():
            raise ModelPackageError("publish imported package", target, "destination already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        with zipfile.ZipFile(package, "r") as archive:
            manifest, manifest_bytes = _load_manifest(archive, package)
            paths = _extract_and_verify(
                archive, stage, manifest, manifest_bytes, package
            )
        record, class_map = _verify_package_metadata(manifest, paths, package)
        checkpoint_path = paths["path:checkpoint"]
        try:
            checkpoint = read_checkpoint(checkpoint_path, loader=checkpoint_loader)
            check_class_map(checkpoint, class_map)
        except CheckpointError as error:
            raise ModelPackageError("validate packaged checkpoint", package, error) from error
        expected_digest = manifest["model"]["checkpoint_sha256"]
        if checkpoint.sha256 != expected_digest:
            raise ModelPackageError(
                "validate packaged checkpoint", package,
                "checkpoint SHA-256 differs from package metadata",
            )

        os.replace(stage, target)
        stage = None
        checkpoint_final = target.joinpath(*PurePosixPath(CHECKPOINT_PATH).parts)
        source_final = target.joinpath(*PurePosixPath(SOURCE_RECORD_PATH).parts)
        model = manifest["model"]
        return ImportedModelPackage(
            root=target,
            checkpoint=checkpoint_final,
            checkpoint_sha256=checkpoint.sha256,
            model_id=model["model_id"],
            model_version=model["version"],
            variant=model["variant"],
            class_map=MappingProxyType(class_map),
            training_provenance=MappingProxyType(manifest["provenance"]),
            validation=MappingProxyType(manifest["validation"]),
            source_record=source_final,
            manifest=MappingProxyType(manifest),
        )
    except ModelPackageError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, zipfile.BadZipFile) as error:
        raise ModelPackageError("import package", package, error) from error
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export a completed run")
    export.add_argument("model_record", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--validation-report", type=Path)
    export.add_argument("--overwrite", action="store_true")
    restore = commands.add_parser("import", help="verify and extract a package")
    restore.add_argument("package", type=Path)
    restore.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_model_package(
                args.model_record,
                args.output,
                validation_report=args.validation_report,
                overwrite=args.overwrite,
            )
            print(json.dumps({
                "package": str(result.path), "sha256": result.sha256,
                "model_id": result.model_id, "model_version": result.model_version,
                "checkpoint_sha256": result.checkpoint_sha256,
            }, indent=2))
        else:
            result = import_model_package(args.package, args.destination)
            print(json.dumps({
                "root": str(result.root), "checkpoint": str(result.checkpoint),
                "checkpoint_sha256": result.checkpoint_sha256,
                "model_id": result.model_id, "model_version": result.model_version,
                "variant": result.variant,
            }, indent=2))
        return 0
    except ModelPackageError as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
