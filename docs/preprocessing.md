
# SATYAMLENS — Preprocessing Guide

## 1. Purpose

This guide explains how to reproduce the text
and video preprocessing pipelines implemented
during Phase 2.

## 2. Environment Setup

Create a virtual environment if one is not
already available:

    python3 -m venv .venv
    source .venv/bin/activate

Install project dependencies:

    python -m pip install -r requirements.txt

Verify dependencies:

    python -m pip check

All commands should be executed from the
project root directory.

## 3. Dataset Requirements

Obtain datasets according to their respective
access conditions and official documentation.

Required local files:

    data/raw/liar/train.tsv
    data/raw/liar/valid.tsv
    data/raw/liar/test.tsv

    data/raw/fever/train.jsonl
    data/raw/fever/dev.jsonl
    data/raw/fever/test.jsonl

FaceForensics++ Phase 1 sample videos:

    original_sequences/youtube/c23/videos/585.mp4
    original_sequences/youtube/c23/videos/599.mp4

    manipulated_sequences/Deepfakes/c23/videos/585_599.mp4
    manipulated_sequences/Deepfakes/c23/videos/599_585.mp4

The FaceForensics++ paths are relative to:

    data/raw/faceforensics/

Raw datasets are not distributed through this
GitHub repository.

## 4. Dataset Ingestion

Run the LIAR loader:

    python -m src.preprocessing.liar_loader

Run the FEVER loader:

    python -m src.preprocessing.fever_loader

Expected dataset snapshot:

- LIAR: 12,836 records.
- FEVER: 165,447 records.

## 5. Text Cleaning and Validation

    python -m scripts.verify_text_cleaning

Operations include Unicode normalization,
whitespace normalization, and schema validation.

Original text is preserved in raw_claim.

## 6. Label Encoding and Duplicate Auditing

    python -m scripts.verify_label_dedup

Audit reports are generated in:

    artifacts/reports/

No records are removed during this audit.

## 7. Exploratory Data Analysis

    python -m scripts.run_eda

Charts are generated in:

    artifacts/eda/

Statistical report:

    artifacts/reports/eda_summary.json

## 8. Text Dataset Export

    python -m scripts.run_text_pipeline

Processed datasets are generated in:

    data/processed/text/liar/
    data/processed/text/fever/

For future model development, use:

    data/processed/text/liar/training_ready/train.parquet

    data/processed/text/fever/training_ready/train.parquet

Use the preserved validation and test files
for their intended evaluation roles.

Do not train on validation or test data.

The original benchmark training files and
quarantine records remain available for auditing.

## 9. Model Input Restrictions

For the initial LIAR text-only classifier:

- Input feature: clean_claim
- Classification target: label_id

Do not use claim IDs, audit flags, original
labels, split indicators, or historical speaker
truthfulness counts as predictive features.

FEVER requires evidence-based verification.
Gold evidence availability must not be used as
a shortcut for predicting verification labels.

## 10. Video Manifest Generation

    python -m src.preprocessing.video_manifest

Generated manifest:

    data/processed/video/video_manifest.parquet

The current video manifest is specifically
restricted to the Phase 1 sample dataset.

## 11. Video Frame Extraction

    python -m scripts.run_video_pipeline

Video settings are read from:

    configs/preprocessing.yaml

Default settings:

- Maximum frames per video: 16
- Image dimensions: 224 x 224
- Image format: JPEG
- JPEG quality: 95

Generated outputs:

    data/processed/video/frames/
    data/processed/video/frame_manifest.parquet

All extracted images are sample-only and must
not be used for model training or evaluation.

## 12. Dataset Split Validation

    python -m scripts.verify_dataset_splits

Generated report:

    artifacts/reports/leakage_report.json

Expected results:

- Zero exact cross-split claim overlaps.
- Zero case-insensitive claim overlaps.
- Zero cross-split claim ID overlaps.
- Zero conflicting filtered training groups.
- Zero orphan video frames.
- Zero training-eligible sample frames.

These results apply to the current snapshot.
Semantic near-duplicates remain unaudited.

## 13. Automated Testing

Run the complete test suite:

    python -m pytest -v

Generate an XML test report:

    python -m pytest -v --junitxml=artifacts/reports/pytest_results.xml

Expected Phase 2 snapshot result:

    72 passed

Synthetic unit tests do not require the full
restricted video dataset.

## 14. Generated Files and Git Protection

Raw datasets, processed datasets, video frames,
and generated audit reports are excluded from Git.

Source code, configuration, tests, and project
documentation are tracked.

Do not commit API keys, credentials, restricted
dataset files, or large model weights.

## 15. Reproducibility Limitations

Some preprocessing paths, sample video IDs,
and expected dataset counts are fixed to the
current Phase 1 dataset snapshot.

Video extraction parameters are configurable
through the preprocessing YAML file.

A changed dataset snapshot requires corresponding
configuration and validation updates.
