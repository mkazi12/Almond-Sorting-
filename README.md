# Camera Based Almond Detection

A local desktop application for inspecting almond images with RF-DETR.
The application uses PySide6 for the UI and regular files for models, results and
training artifacts. Start it from the project root with Python 3.12.

## Setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install -r requirements.txt
python -m app
```

On macOS/Linux, activate with `source .venv/bin/activate`.
`requirements.txt` installs the application and dataset tools. The supplied direct dependency pins are retained; see [versions.md](versions.md)
for the selected versions and installation verification limits.

## Desktop workflow

- Open a JPG/PNG or load the included sample image. The picker accepts JPEG/PNG
  content only and rejects files larger than 20 MiB or images larger than 40
  megapixels before analysis. Applications embedding `MainWindow` can override
  these defaults with `max_image_file_size_bytes` and `max_image_pixels`.
- Start **Run Analysis** to invoke the configured RF-DETR adapter in a worker.
  The request snapshots the image SHA-256/path, model label and app-session ID;
  changing the preview while it runs does not retarget its result.
- To configure the desktop model, pass an inference JSON such as
  `configs/inference.example.json` with `python -m app --inference-config PATH`.
- Inspect successful rendered boxes, labels and confidence values.
- Save successful analysis as JSON, or export its detections as CSV.
- Open a saved JSON result to restore its image and overlays without running inference.
- Browse **Saved models** to inspect saved versions, classes, dataset provenance,
  checkpoint availability and validation summaries. See [registry format](docs/model_registry.md).
- Import compatible ZIP packages, explicitly activate a saved model, and export
  reusable packages from that view. Install `requirements-models.txt` for this workflow.

The desktop previews images immediately. **Run Analysis** performs inference in a
background worker using a snapshot of the selected model, image and session.
An explicit inference configuration loads the shared RF-DETR adapter at startup;
otherwise the desktop restores the last successfully activated registry model.
Without a valid model it remains in preview mode. Registry models use the pinned
RF-DETR CPU adapter. A preview alone cannot be saved as a successful analysis;
a completed inference with zero detections can be saved and exported.

JSON contains the source-image reference and SHA-256, model label when available, class
map, original image dimensions, prediction confidence floor and detections. Reopening
validates the saved record and the source image before displaying it. Keep the source
image with your saved results; it is referenced rather than embedded. CSV is for analysis
and sharing; reopen results through JSON. See [local_files.md](docs/local_files.md).

## Code layout

| Location | Responsibility |
| --- | --- |
| `app/__main__.py` | Desktop startup |
| `app/ui/` | Image/result dialogs, preview, overlays and background analysis worker |
| `app/inference.py` | Validated RGB inputs, detector protocol and prediction records |
| `app/rfdetr_adapter.py` | RF-DETR checkpoint loading and prediction; see [rfdetr-inference.md](docs/rfdetr-inference.md) |
| `app/results.py` | Validated local JSON save/reopen and CSV export |
| `app/image_loader.py` | Qt image loading and actionable errors |
| `app/dataset/` | Headless import, labels, grouping, split manifests, audit and frozen-test guards; separate Qt ground-truth preview |
| `scripts/create_demo_data.py` | Explicit local synthetic image generator |
| `tests/` | Regression checks and authored fixtures |

The detector accepts RGB pixels and returns category IDs, confidence scores and original
pixel `xyxy` boxes. Model preprocessing and output-index/category mapping belong in the
RF-DETR adapter. Keep training, metrics and filesystem operations outside Qt widgets.

## Dataset tools

Use the labeled importer with the approved production class mapping and real provenance.
Read [dataset_import.md](docs/dataset_import.md), [dataset_grouping.md](docs/dataset_grouping.md)
and [sprint_3.md](docs/sprint_3.md) for the checked labeled handoff.

To exercise raw image preparation locally:

```bash
python scripts/create_demo_data.py data/source_data
python -m app.split_dataset data/source_data data/dataset --seed 1
python -m app.audit_dataset data/dataset
```

The unlabeled demo audit reports pending labels and exits nonzero. Artificial group
names do not establish independent real sources. The raw splitter copies images only;
its output is not the labeled RF-DETR COCO exporter.

Keep frozen test images out of fitting, validation, confidence tuning and model selection;
see [frozen_test_set.md](docs/frozen_test_set.md). Final locked testing belongs to Sprint 8.

Evaluate a checkpoint against validation with a versioned manifest, split manifest,
frozen test lock, and approved class map. The lock is mandatory; confidence and IoU
thresholds must be supplied explicitly:

```powershell
python -m app.evaluate DATASET_ROOT MANIFEST SPLIT_MANIFEST TEST_LOCK `
	CHECKPOINT CLASS_MAP OUTPUT --variant nano --confidence-floor 0.5 --iou-threshold 0.5
```

The JSON report records checkpoint and dataset identity, validation image IDs, per-image
predictions and labels, mAP@0.50, mAP@0.50:0.95, per-class AP, operating precision/recall,
supporting object counts, and the evaluation settings. It is written only after all selected
validation images complete successfully.

For optional streaming workstation timings, add `--benchmark-output PATH`
and optionally `--warmup-runs N`. See [validation benchmarking](docs/rfdetr-evaluation.md)
for the real-checkpoint command, timing definition and artifact failure behavior.
Add `--report-output PATH.md` alongside `--benchmark-output` for a Markdown report
verified against both saved JSON artifacts. Existing artifacts can also be rendered
with `python -m app.evaluation_report EVALUATION_JSON BENCHMARK_JSON REPORT.md`.

To compare operating confidence thresholds on validation, sweep a saved evaluation with
`python -m app.threshold_sweep EVALUATION_JSON SWEEP.json --min-confidence 0.5 --max-confidence 0.95`.
See [confidence threshold sweep](docs/rfdetr-evaluation.md#confidence-threshold-sweep-scrum-67).

## Tests and Sprint 3

```bash
python -m pytest -q
```

Desktop tests use Qt's offscreen platform. Install the declared dependencies before
running the complete suite. Source image/result tests and dataset checks run headlessly.
The earlier database services, database tests, migrations and server setup were removed.

## Active model selection

Use **Switch model** in the desktop app to choose an inference configuration.
The replacement checkpoint and class map are fully loaded and compatibility
checked before the active model changes. The selection is then written
atomically to the per-user active-model settings and restored on the next
application start.

If loading, compatibility validation, or settings persistence fails, the
previous detector remains active and the status message reports the failure.
An analysis already running keeps the detector, class map, confidence floor,
and model version captured when it started; its result remains identified with
that original model even if the active selection changes meanwhile.

## Portable model packages

Export a completed run's registered best RF-DETR checkpoint, source model
record, class map, training/dataset provenance, validation metadata, and file
integrity hashes with `python -m app.model_package export`. Reimport verifies
every payload and applies the normal checkpoint compatibility validator before
publishing an extracted model. See [portable model packages](docs/model-packages.md).

See [RF-DETR dataset export](docs/rfdetr-dataset-export.md) for converting the
versioned manifests and approved splits into validated COCO train/valid inputs.

See [Configured RF-DETR training](docs/rfdetr-training.md) for pinned training
dependencies, JSON configuration, validation and the launch command.
To change parameters of a completed run and relaunch it as a linked run, see
[experiments derived from a previous run](docs/rfdetr-training.md#experiments-derived-from-a-previous-run-scrum-68).
