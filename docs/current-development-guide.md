# Current development guide

This guide preserves the verified setup and technical workflow that was in the root README. It is a current-development guide, not a CSC 191 deployment guide.

## Environment setup

The project targets Python 3.12. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m app
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

`requirements.txt` contains direct desktop and dataset-tool pins. `versions.md` records the supported Python/platform information and installation limitations. The training stack is intentionally separate.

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

The default input limit is 20 MiB and 40 megapixels. MainWindow can receive different limits in code. JPG/PNG content is verified rather than accepted only by filename.

A preview cannot be saved as a completed analysis. A successful inference with zero detections can be saved and exported.

Changing the preview while analysis runs does not retarget that worker result. Each request captures the source image path and SHA-256, model label, application session ID, class map, and confidence floor.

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

The source image is referenced, not embedded. Reopening validates the JSON, source dimensions, and source SHA-256. Keep the image beside or otherwise identifiable by the saved JSON. CSV is intended for analysis and sharing, not reopening.

## RF-DETR inference

Copy `configs/inference.example.json` and supply a trusted compatible checkpoint and class map. Use the pinned training environment described in [RF-DETR training](rfdetr-training.md).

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
