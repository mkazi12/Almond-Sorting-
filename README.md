# Camera Based Almond Detection

**Team DINOS | California State University, Sacramento**  
CSC 190 / CSC 191 | Client: Key Technology

AI-assisted image inspection for engineers and quality-control operators reviewing almonds and possible foreign material.

## Contents

- [Project overview](#project-overview)
- [Current capabilities and status](#current-capabilities-and-status-through-sprint-4)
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

The repository contains working and partial implementations. The following sections distinguish them from future plans.

### Implemented

- **Desktop image review:** open JPG/JPEG/PNG files or load the included sample image, with preview support when no detector is configured.
- **Snapshot inference:** invoke a configured RF-DETR checkpoint in a background Qt worker. The analysis request records the source path and SHA-256, model label, class map, confidence floor, and application session ID.
- **Detection overlays:** display original-pixel bounding boxes, class labels, and confidence values. Successful results with zero detections are valid.
- **Local result workflow:** save successful analyses as JSON and export detections as CSV; reopen JSON results to restore the source image and overlays without rerunning inference.
- **Dataset tools:** labeled-image import, approved class mapping, grouping and split manifests, dataset auditing, and train/validation COCO export.
- **Training support:** JSON-validated RF-DETR configuration, pinned training dependencies, run/lineage artifacts, latest/best checkpoints, and experiment relaunch from a previous run.
- **Evaluation support:** validation evaluation, frozen-test membership guards, optional hardware-labeled benchmarking, Markdown reporting, and confidence-threshold sweeps.
- **Regression tests:** automated tests cover desktop behavior, result files, dataset operations, training configuration, evaluation, benchmarking, and reporting.

JSON analysis files reference the source image and store its SHA-256. They do not embed the image; reopening validates the saved dimensions and source image. CSV is suitable for sharing and analysis, while JSON is the portable reopen format.

### Partial or limited

- Real model weights and a production class map are not included or confirmed in the repository.
- RF-DETR and PyTorch must be installed in a separate training environment; this is not part of the normal desktop dependency set.
- GPU support, real model accuracy, and inference speed are not established by repository checks; benchmark tests use fixtures and fake detectors.
- The desktop currently supports snapshot-oriented workflows. It does not provide a live camera feed, saved multi-frame sessions, replay, or database-backed session storage.
- Model browsing/import/export and a completed desktop retraining interface are not present as a complete workflow.
- Confidence/class controls may exist at result-validation and adapter boundaries, but the README does not claim a complete operator UI control set unless the UI implements it.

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

### Entity relationship diagram

The planned database schema for model versions, recordings, inspection sessions, frames, detections, categories, and media files is shown below.

![Entity relationship diagram](docs/images/erdCSUS190.png)

## Technology stack

| Technology | Repository evidence and purpose |
| --- | --- |
| Python 3.12 | Target documented in `versions.md`; PowerShell setup uses 3.12 where available |
| PySide6 6.12.0 | Desktop interface, pinned in `requirements.txt` |
| Pillow 13.0.0 | Image verification and result/preview handling |
| NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 | Desktop/dataset numerical dependencies, pinned in `requirements.txt` |
| pytest 9.1.1 | Regression test runner, pinned in `requirements.txt` |
| RF-DETR 1.3.0 | Pinned training/inference implementation in `requirements-training.txt` |
| PyTorch 2.8.0 and torchvision 0.23.0 | Pinned model runtime dependencies for the separate training environment |
| Local files | JSON/CSV results, source media, datasets, checkpoints, run records, and evaluation artifacts |
| GitHub and pull requests | Repository and team review workflow; JIRA integration could not be verified |

OpenCV is mentioned in planning context but is not listed in the current dependencies. PostgreSQL, SQLAlchemy, and Alembic are not established in the inspected codebase and should not be considered current persistence technologies.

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


| Sprint | Key milestone | Planned deliverables | Backlog references | Estimate |
| --- | --- | --- | --- | --- |
| 5 | Complete retraining and validation-based candidate comparison | Training preflight and typed settings; background jobs, progress, logs, cancellation, and restart-safe run states; candidate comparison on consistent validation data; saved candidate/checkpoint/threshold selection while keeping frozen test data excluded. | ST-09, ST-21, ST-10 |26|
| 6 | Complete feed inspection, exports, and saved-session replay | Timestamped camera/video capture with bounded buffering; Start/Stop/reconnect and exact frame/result association; consistent CSV/JSON session exports; filtering, replay, seeking, missing-media handling, and clear frame-summed versus unique-object counts. | ST-11, ST-12, ST-22 |26|
| 7 | Complete access control, recovery, and workstation deployment | Approved authentication and role permissions; service-level enforcement and safe access logging; startup/health diagnostics; file/media backup and restore; installer, configuration validation, smoke checks, and recoverable updates adapted to the local-file architecture. | ST-13, ST-14, ST-23 |29|
| 8 | Complete final evaluation, regression checks, and release handoff | Lock model, threshold, class map, evaluator, and frozen-test settings; evaluate the frozen set and report metrics/error examples; automate key operator workflows; build and checksum a versioned release bundle with help and diagnostics. | ST-15, ST-24, ST-16 |29|

## Testing

**To be completed in CSC 191: consolidated test instructions, operator-workflow regression procedures, and final acceptance evaluation.**

Current test setup and commands are documented in [the current development guide](docs/current-development-guide.md#testing).

## Deployment

**To be completed in CSC 191: supported workstation installation, release configuration, backup and recovery, and update procedures.**

The repository can be run from source for development, but it does not yet provide a completed workstation release or installation process.

## Developer Instructions

**To be completed in CSC 191: consolidated contributor onboarding, local configuration, and development workflow.**

Current setup, inference, dataset, training, evaluation, and documentation links are preserved in [the current development guide](docs/current-development-guide.md).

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
