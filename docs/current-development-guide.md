# Current development guide

This guide preserves the verified setup and technical workflow that was in the root README. It is a current-development guide, not a CSC 191 deployment guide.

## Environment setup

The project targets Python 3.12. Create and activate a virtual environment, install the standard desktop dependencies, and start the app as follows.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m app
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m app
```

`requirements.txt` contains direct desktop and dataset-tool pins. For the full desktop RF-DETR model workflow, use `requirements-models.txt` instead of `requirements.txt` in a fresh environment. It includes `requirements-training.txt` plus PySide6 Essentials and Pillow; using the model requirements avoids the NumPy 2.x versus 1.x pin conflict. The training-only environment uses `requirements-training.txt` separately. `versions.md` records the supported Python/platform information and installation limitations.

## Desktop workflow

1. Open a JPG/JPEG/PNG file or load `media/Almond sample.jpg`.
2. Preview an image without a configured detector.
3. Configure an inference JSON file and start the app, for example:

   ```powershell
   python -m app --inference-config configs/inference.example.json
   ```

4. Run **Run Analysis** to process the selected image in a background worker.
5. Review rendered boxes, class labels, and confidence values.
6. Save successful analysis results as JSON or export detections as CSV.
7. Reopen JSON results without running inference again.
8. Open **Saved models** to inspect registered models, import or export a package, and explicitly activate a model. See [Active model selection](#active-model-selection) and [Portable model packages](#portable-model-packages).

The default input limit is 20 MiB and 40 megapixels. MainWindow can receive different limits in code. JPG/PNG content is verified rather than accepted only by filename.

A preview cannot be saved as a completed analysis. A successful inference with zero detections can be saved and exported.

Changing the preview while analysis runs does not retarget that worker result. Each request captures the source image path and SHA-256, model label, application session ID, class map, and confidence floor.

Confidence and class-visibility controls filter the displayed predictions; they do not modify the saved analysis. View preferences can be restored for a saved analysis.

## Active model selection

Use **Switch model** to choose an inference JSON configuration. The app loads and compatibility-checks the replacement checkpoint and class map before changing the active model. The selection is saved atomically to per-user settings and restored on the next launch. A load or save failure leaves the previous model active and reports the error.

Open **Saved models** to browse the local registry. Selecting a row only displays its details; it does not change the active model. The details include model versions, classes, dataset provenance, checkpoint availability, and validation summaries. See [saved model registry format](model_registry.md) for the registry record and package requirements.

- **Import package** accepts a compatible model ZIP. The app validates its metadata and checkpoint before publishing the model. Import does not activate it.
- **Use selected model** explicitly activates a saved model. The candidate is loaded and compatibility-checked before the app switches to it. If loading or saving the selection fails, the previous active model remains in use.
- **Export selected model** creates a ZIP for the selected registry model. Choose a new filename; existing outputs are not overwritten.

An inference configuration supplied with `--inference-config` takes precedence at startup and is saved as the current inference selection. Otherwise, the app restores the last saved inference selection; if none exists, it restores the last successfully activated registry model. The default registry is `models/` at the project root, with its active selection recorded in `models/active_model.json`. If a registry model is missing or changed, the app reports the error and does not silently substitute another model.

Each analysis captures its detector, class map, confidence floor, model identity, image, and session ID when it starts. Switching models does not retarget an analysis already in progress. Existing saved analyses retain their original model details and can be reopened without running inference.

## Portable model packages

The **Export selected model** action in **Saved models** creates a registry ZIP containing the model record and its checkpoint. The import action validates a compatible registry ZIP before adding it; imported models must still be explicitly activated.

For the registry ZIP contract and desktop import/export behavior, see [saved model registry format](model_registry.md).

For sharing a completed training run and its provenance, export a portable run package from the command line:

```powershell
python -m app.model_package export RUN_DIRECTORY\run.json MODEL.zip `
  --validation-report EVALUATION.json
```

The validation report is optional. When supplied, its checkpoint hash, dataset identity, and class map must match the selected run. The exported ZIP contains a package manifest, the registered best checkpoint, the source model record, and optional validation metadata, with integrity hashes for each payload. Existing output files are not overwritten unless `--overwrite` is supplied.

Verify and extract a run package with:

```powershell
python -m app.model_package import MODEL.zip IMPORT_DIRECTORY
```

The CLI run-package format is distinct from the registry ZIP used by the desktop **Saved models** view. See [portable RF-DETR model packages](model-packages.md), [configured RF-DETR training](rfdetr-training.md) for run artifacts, and [validation and benchmarking](rfdetr-evaluation.md) for evaluation reports.

## Saved results

The JSON record contains:

- Schema version and creation time
- Source-image relative or absolute path reference
- Source-image SHA-256
- Original width and height
- Model label when available
- Class map
- Confidence floor
- Detection category IDs, confidence scores, and original-pixel `xyxy` boxes

The source image is referenced, not embedded. Reopening validates the JSON, source dimensions, and source SHA-256. Keep the image beside or otherwise identifiable by the saved JSON. CSV is intended for analysis and sharing, not reopening. Confidence and class-visibility filters affect only the displayed view; they do not change the stored predictions.

## RF-DETR inference

Copy `configs/inference.example.json` and supply a trusted compatible checkpoint and class map. Install the desktop model dependencies described in [Environment setup](#environment-setup); details of the adapter are in [RF-DETR inference](rfdetr-inference.md).

```powershell
python -m app --inference-config configs/inference.example.json
```

The adapter validates checkpoint structure, tensor names/shapes, class names, variants, devices, and input/output constraints. Details are in [RF-DETR inference](rfdetr-inference.md).

## Dataset preparation

The labeled dataset workflow includes import, class mapping, grouping, split manifests, audit checks, and RF-DETR COCO train/validation export.

Raw local demo images can be split without claiming that they are independent real data sources:

```powershell
python scripts/create_demo_data.py data/source_data
python -m app.split_dataset data/source_data data/dataset --seed 1
python -m app.audit_dataset data/dataset
```

The audit is not a substitute for real labels or provenance. The raw splitter copies images only and does not produce the labeled RF-DETR COCO exporter. Frozen test images must remain excluded from training, validation, confidence tuning, and model selection.

Dataset exporter details:

- [RF-DETR dataset export](rfdetr-dataset-export.md)
- [Run artifacts](run-artifacts.md)

The repository does not currently contain the older `local_files.md`, `dataset_import.md`, `dataset_grouping.md`, or `sprint_3.md` paths referenced by previous README text.

## Training

Training uses a separate Python 3.11 or 3.12 environment and a pinned stack:

```powershell
py -3.12 -m venv .venv-training
.\.venv-training\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-training\Scripts\python.exe -m pip check
.\.venv-training\Scripts\python.exe -m app.train_rfdetr configs/training.example.json --dry-run
.\.venv-training\Scripts\python.exe -m app.train_rfdetr configs/training.example.json
```

Training configuration validates variants, devices, source paths, typed parameters, dataset structure, and output destinations. A real launch records a run ID, resolved configuration, checkpoints, logs, and optional lineage. Full details and experiment relaunch commands are in [Configured RF-DETR training](rfdetr-training.md).

For the experiment relaunch workflow, see [experiments derived from a previous run](rfdetr-training.md#experiments-derived-from-a-previous-run-scrum-68).

The pinned training dependencies are RF-DETR 1.3.0, PyTorch 2.8.0, torchvision 0.23.0, NumPy 1.26.4, Transformers 4.51.3, and PEFT 0.15.2. The direct pins do not constitute a complete platform lock file.

## Evaluation

Validation evaluation requires a trusted compatible checkpoint, approved class map, versioned dataset manifest, split manifest, and frozen-test lock:

```powershell
python -m app.evaluate DATASET_ROOT MANIFEST SPLIT_MANIFEST TEST_LOCK `
  CHECKPOINT CLASS_MAP results/evaluation.json --variant nano --device cpu `
  --confidence-floor 0.5 --iou-threshold 0.5
```

Evaluation reports validation-only metrics and operating thresholds. It never selects or reads frozen test images.

Optional benchmark and report commands use:

```powershell
python -m app.evaluate DATASET_ROOT MANIFEST SPLIT_MANIFEST TEST_LOCK `
  CHECKPOINT CLASS_MAP results/evaluation.json --variant nano --device cpu `
  --confidence-floor 0.5 --iou-threshold 0.5 `
  --benchmark-output results/benchmark.json --warmup-runs 5 `
  --report-output results/report.md
```

The benchmark is implementation evidence and hardware-labeled timing, not a guarantee of workstation performance. See [validation and benchmarking](rfdetr-evaluation.md).

## Testing

Run the existing suite from the desktop environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Desktop tests use Qt offscreen mode. Dataset/result tests run headlessly. Training, real-inference, benchmark, and GPU checks use fixtures or explicit environments as documented in the supporting RF-DETR guides.

## Code and documentation map

- `app/__main__.py`: desktop startup
- `app/ui/`: Qt presentation and worker code
- `app/dataset/`: dataset import, splitting, auditing, and export
- `app/results.py`: JSON/CSV result persistence
- `app/train_rfdetr.py`: training launcher
- `app/evaluate.py` and `app/threshold_sweep.py`: evaluation and threshold analysis
- [Versions](../versions.md)
- [RF-DETR inference](rfdetr-inference.md)
- [RF-DETR training](rfdetr-training.md)
- [Dataset export](rfdetr-dataset-export.md)
- [Validation and benchmarking](rfdetr-evaluation.md)
- [Run artifacts](run-artifacts.md)
