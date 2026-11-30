# Portable RF-DETR model packages

Export a completed training run's registered best model with:

```powershell
python -m app.model_package export RUN_DIRECTORY\run.json MODEL.zip `
  --validation-report EVALUATION.json
```

The validation report is optional. When supplied, its checkpoint SHA-256,
dataset identity, and class map must match the selected run. The package always
contains the training-time validation selection recorded for the best
checkpoint.

The ZIP contains:

```text
model-package.json          model identity, variant, class map, provenance,
                            validation summary, and payload integrity hashes
weights/checkpoint.pth      exact registered best checkpoint
metadata/run.json           exact source model record
metadata/validation.json    optional exact evaluation report
```

Every payload entry has a SHA-256 and byte size in `model-package.json`. The
manifest identifies the originating run ID and hashes the exact packaged
`run.json`. Export validates the checkpoint against the record and class map,
then publishes the completed ZIP atomically. Existing outputs are retained
unless `--overwrite` is explicitly supplied.

Verify and extract a package with:

```powershell
python -m app.model_package import MODEL.zip IMPORT_DIRECTORY
```

Import rejects unexpected or unsafe archive paths, missing payloads, duplicate
names, hash or size mismatches, inconsistent provenance, and incompatible
checkpoint classes. Files are staged outside the destination and the normal
checkpoint/class-map validator runs before the completed directory is
published. The returned checkpoint path, variant, and class map can then be
passed directly to `app.rfdetr_adapter.load_detector`.
