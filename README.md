# Camera Based Almond Detection

**Team DINOS | California State University, Sacramento**  
CSC 190 / CSC 191 | Client: Key Technology

AI-assisted image inspection for engineers and quality-control operators reviewing almonds and possible foreign material.

## Contents

- [Project overview](#project-overview)
- [Current capabilities and status](#current-capabilities-and-status-through-sprint-4)
  - [Desktop workflow](#desktop-workflow)
- [Visual overview](#visual-overview)
  - [Entity relationship diagram](#entity-relationship-diagram)
- [Technology stack](#technology-stack)
- [Code layout](#code-layout)
- [CSC 191 roadmap](#csc-191-roadmap)
- [Testing](#testing)
- [Deployment](#deployment)
- [Developer Instructions](#developer-instructions)
- [Team and client](#team-and-client)

## Project overview

Key Technology develops optical sorting and inspection systems for food processors. Almond inspection must distinguish good product from defects and foreign material such as rocks, sticks, shells, and hulls. Missed defects can affect product quality, false detections can cause good almonds to be discarded, and manual review requires time.

**Camera Based Almond Detection** combines an RF-DETR transformer-based object detector with a local PySide6 desktop application. Engineers can open an image, run configured inference, review rendered bounding boxes and confidence values, and save or reopen an analysis. Separate tools support labeled-dataset preparation, training, validation, benchmarking, and threshold sweeps.

The intended benefits are fewer missed defects, fewer unnecessary rejections, faster and easier review, and a reproducible workflow for model improvement. These are project goals, not verified production outcomes. The application is an inspection aid and does not currently control physical sorting machinery.

Primary users are Key Technology engineers and quality-control operators working on a local workstation.

## Current capabilities and status through Sprint 4

The repository includes desktop inspection, saved-model management, dataset preparation, training, and evaluation workflows. Some capabilities remain limited or planned for CSC 191.

### Implemented

- **Desktop image review:** open JPG/JPEG/PNG files or load the included sample image, with preview support when no detector is configured.
- **Snapshot inference:** invoke a configured RF-DETR checkpoint in a background Qt worker. The analysis request records the source path and SHA-256, model label, class map, confidence floor, and application session ID.
- **Detection overlays:** display original-pixel bounding boxes, class labels, and confidence values. Successful results with zero detections are valid.
- **Saved-model management:** browse registered models, inspect their metadata, import compatible ZIP packages, explicitly activate a model, and export a reusable package. At startup, a command-line inference configuration takes precedence; otherwise, the app restores the saved inference selection or, if none exists, the last activated registry model. See [active model selection](docs/current-development-guide.md#active-model-selection) and [portable model packages](docs/current-development-guide.md#portable-model-packages) in the development guide.
- **Review controls:** filter displayed detections by confidence and class visibility without changing the saved analysis.
- **Local result workflow:** save successful analyses as JSON and export detections as CSV; reopen JSON results to restore the source image and overlays without rerunning inference.
- **Dataset tools:** labeled-image import, approved class mapping, grouping and split manifests, dataset auditing, and train/validation COCO export.
- **Training support:** JSON-validated RF-DETR configuration, pinned training dependencies, run/lineage artifacts, latest/best checkpoints, and experiment relaunch from a previous run.
- **Evaluation support:** validation evaluation, frozen-test membership guards, optional hardware-labeled benchmarking, Markdown reporting, and confidence-threshold sweeps.
- **Regression tests:** automated tests cover desktop behavior, result files, dataset operations, training configuration, evaluation, benchmarking, and reporting.

JSON analysis files reference the source image and store its SHA-256. They do not embed the image; reopening validates the saved dimensions and source image. CSV is suitable for sharing and analysis, while JSON is the portable reopen format.

### Partial or limited

- Real model weights and a production class map are not included or confirmed in the repository.
- The standard desktop dependency set does not include RF-DETR. Use `requirements-models.txt` for the desktop model workflow or `requirements-training.txt` for the separate training environment.
- GPU support, real model accuracy, and inference speed are not established by repository checks; benchmark tests use fixtures and fake detectors.
- The desktop currently supports snapshot-oriented workflows. It does not provide a live camera feed, saved multi-frame sessions, replay, or database-backed session storage.
- A completed desktop retraining interface is not present as a complete workflow.

### Planned for CSC 191

- Complete retraining jobs and validation-based candidate comparison.
- Add approved camera/video feed capture, bounded processing, replay, and session exports.
- Add the agreed authentication model, role permissions, operational recovery, and workstation deployment.
- Complete frozen-test final evaluation, regression coverage, release packaging, and handoff.

## Visual overview

### Application architecture

```mermaid
flowchart LR
    U[Desktop operator] --> UI[PySide6 UI]
    UI --> W[Background analysis worker]
    W --> A[RF-DETR adapter]
    A --> C[Local checkpoint and class map]
    W --> R[Validated JSON results]
    UI --> E[CSV export]
    R --> MF[Referenced source media]
    E --> MF

    D[Dataset tools] --> X[RF-DETR COCO export]
    X --> T[Training runner]
    T --> O[Checkpoints and run artifacts]
    O --> V[Validation evaluation]
    V --> B[Benchmark and report artifacts]
```

The diagram reflects implemented file-based components and local artifacts. Live feed capture, session replay, authentication, backup services, and database storage are not currently implemented.

### Desktop workflow

Open an image or the included sample, configure an inference JSON file if needed, and run **Run Analysis** to process an image in a background worker. The request keeps a snapshot of the image and model while it runs. Review detections, save results as JSON or CSV, and reopen saved JSON without rerunning inference. Image inputs are limited to 20 MiB and 40 megapixels by default.

Use **Saved models** to inspect saved model versions, import compatible ZIP packages, explicitly activate a model, and export a reusable package. A command-line inference configuration takes precedence at startup; otherwise, the app restores the saved inference selection or, if none exists, the last activated registry model. Without a valid model, it remains in preview mode. See the [current development guide](docs/current-development-guide.md#desktop-workflow), [active model selection](docs/current-development-guide.md#active-model-selection), [registry format](docs/model_registry.md), and [portable model packages](docs/model-packages.md) for details.

### Entity relationship diagram

The planned database schema for model versions, recordings, inspection sessions, frames, detections, categories, and media files is shown below. It is not the current persistence layer: the application currently stores results, model records, checkpoints, and related artifacts in local files.

![Entity relationship diagram](docs/images/erdCSUS190.png)

## Technology stack

| Technology | Repository evidence and purpose |
| --- | --- |
| Python 3.12 | Target documented in `versions.md`; PowerShell setup uses 3.12 where available |
| PySide6 6.12.0 | Desktop interface, pinned in `requirements.txt` |
| Pillow 13.0.0 | Image verification and result/preview handling |
| NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 | Desktop/dataset numerical dependencies, pinned in `requirements.txt` |
| pytest 9.1.1 | Regression test runner, pinned in `requirements.txt` |
| RF-DETR 1.3.0 | Pinned in `requirements-training.txt`; `requirements-models.txt` combines that runtime with desktop dependencies for model loading |
| PyTorch 2.8.0 and torchvision 0.23.0 | Pinned model runtime dependencies in `requirements-training.txt` |
| Local files | JSON/CSV results, source media, model registry records, checkpoints, datasets, run records, and evaluation artifacts |
| GitHub and pull requests | Repository and team review workflow; JIRA integration could not be verified |

`requirements-models.txt` includes `requirements-training.txt` plus PySide6 Essentials and Pillow; use it instead of `requirements.txt` for the full desktop model workflow because the NumPy pins differ. PostgreSQL, SQLAlchemy, and Alembic are not the current persistence technologies; the ERD above is planned.

## Code layout

| Location | Responsibility |
| --- | --- |
| `app/__main__.py` | Desktop startup and inference configuration |
| `app/ui/` | Qt windows, background analysis worker, assets, and detection overlays |
| `app/inference.py` | Detector protocol and prediction/result validation |
| `app/rfdetr_adapter.py` | RF-DETR checkpoint compatibility and inference |
| `app/results.py` | Verified JSON save/reopen and CSV export |
| `app/image_loader.py` | JPG/PNG loading and input limits |
| `app/dataset/` | Import, grouping, splitting, auditing, export, and frozen-test guards |
| `app/train_rfdetr.py` | Configured RF-DETR training launcher and run safety checks |
| `app/evaluate.py` | Validation evaluation and optional benchmarking |
| `app/threshold_sweep.py` | Validation confidence-threshold analysis |
| `tests/` | Desktop, dataset, training, evaluation, and artifact regression tests |
| `docs/` | Detailed implementation and usage documentation |

## CSC 191 roadmap


| Sprint | Key milestone | Planned deliverables | Backlog references | Estimate (story points) |
| --- | --- | --- | --- | --- |
| 5 | Complete retraining and validation-based candidate comparison | Training preflight and typed settings; background jobs, progress, logs, cancellation, and restart-safe run states; candidate comparison on consistent validation data; saved candidate/checkpoint/threshold selection while keeping frozen test data excluded. | ST-09, ST-21, ST-10 | 26 |
| 6 | Complete feed inspection, exports, and saved-session replay | Timestamped camera/video capture with bounded buffering; Start/Stop/reconnect and exact frame/result association; consistent CSV/JSON session exports; filtering, replay, seeking, missing-media handling, and clear frame-summed versus unique-object counts. | ST-11, ST-12, ST-22 | 26 |
| 7 | Complete access control, recovery, and workstation deployment | Approved authentication and role permissions; service-level enforcement and safe access logging; startup/health diagnostics; file/media backup and restore; installer, configuration validation, smoke checks, and recoverable updates adapted to the local-file architecture. | ST-13, ST-14, ST-23 | 29 |
| 8 | Complete final evaluation, regression checks, and release handoff | Lock model, threshold, class map, evaluator, and frozen-test settings; evaluate the frozen set and report metrics/error examples; automate key operator workflows; build and checksum a versioned release bundle with help and diagnostics. | ST-15, ST-24, ST-16 | 29 |

## Testing

**To be completed in CSC 191: consolidated test instructions, operator-workflow regression procedures, and final acceptance evaluation.**

Current test setup and commands are documented in [the current development guide](docs/current-development-guide.md#testing).

## Deployment

**To be completed in CSC 191: supported workstation installation, release configuration, backup and recovery, and update procedures.**

The repository can be run from source for development, but it does not yet provide a completed workstation release or installation process.

## Developer Instructions

**To be completed in CSC 191: consolidated contributor onboarding, local configuration, and development workflow.**

Current setup, desktop workflow, saved-model management, dataset, training, evaluation, and testing instructions are in [the current development guide](docs/current-development-guide.md).

Additional references: [RF-DETR dataset export](docs/rfdetr-dataset-export.md), [configured training](docs/rfdetr-training.md), and [experiment relaunch](docs/rfdetr-training.md#experiments-derived-from-a-previous-run-scrum-68).

## Team and client

### Team DINOS

- Maroof Kazi
- Umang Vadhar
- Ayomikun Oyeyemi
- Zakari Bautista
- Vincent Nguyen
- Rajan Bains

### Client

**Key Technology**  
Client contact: Kazi Mahmood, Applications Engineering Manager
