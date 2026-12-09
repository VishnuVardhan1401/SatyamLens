
# SATYAMLENS — Phase 2 Technical Report

## 1. Executive Summary

Phase 2 establishes a reproducible data preprocessing,
exploratory analysis, validation, and export pipeline
for an AI-powered misinformation and deepfake
investigation system.

The implementation supports text datasets and a
small computer vision sample dataset.

All original benchmark text records are preserved.
A separate filtered training dataset is generated
to address exact duplication, conflicting labels,
and evaluation overlap.

The preprocessing implementation passed all 72
automated tests.

## 2. Project Objectives

- Implement reusable dataset ingestion modules.
- Preserve original data and annotations.
- Normalize text without changing claim meaning.
- Encode dataset-specific classification labels.
- Detect duplicate and conflicting claims.
- Perform exploratory data analysis.
- Generate reproducible Parquet datasets.
- Validate videos and extract representative frames.
- Prevent exact cross-split leakage.
- Establish automated regression testing.

## 3. Dataset Inventory

| Dataset | Records | Purpose |
|---|---:|---|
| LIAR | 12,836 | Claim truthfulness classification |
| FEVER | 165,447 | Evidence-based fact verification |
| FaceForensics++ | 4 videos | Video pipeline testing |

Total original text records: 178,283.

LIAR and FEVER are maintained as separate tasks
with independent label spaces.

The locally available FEVER test split contains
labels. Its official benchmark provenance has not
yet been verified.

## 4. Text Dataset Preprocessing

Implemented operations:

- UTF-8 dataset ingestion.
- Required field and schema validation.
- Unicode NFC normalization.
- Whitespace normalization.
- Original claim preservation.
- Dataset-specific label encoding.
- Word and character count calculation.
- SHA-256 claim fingerprinting.
- Exact duplicate detection.
- Conflicting label detection.
- Cross-split overlap analysis.

Negation, punctuation, capitalization, dates,
numbers, and multilingual characters are preserved.

### Text Cleaning Results

| Metric | Value |
|---|---:|
| Total processed records | 178,283 |
| Modified claims | 124 |
| Unchanged claims | 178,159 |
| Validated splits | 6 |
| Missing labels | 0 |
| Records lost during cleaning | 0 |

## 5. Label Encoding

### LIAR

| Original label | Class ID |
|---|---:|
| pants-fire | 0 |
| false | 1 |
| barely-true | 2 |
| half-true | 3 |
| mostly-true | 4 |
| true | 5 |

### FEVER

| Original label | Class ID |
|---|---:|
| SUPPORTS | 0 |
| REFUTES | 1 |
| NOT ENOUGH INFO | 2 |

Class IDs are categorical identifiers rather than
truthfulness probabilities or confidence scores.

## 6. Exploratory Data Analysis

Eight visualizations were generated using
Pandas and Matplotlib.

| Metric | LIAR | FEVER |
|---|---:|---:|
| Training records before filtering | 10,269 | 145,449 |
| Average claim length | 17.91 | 8.10 |
| Median claim length | 17 | 8 |
| 95th percentile word count | 33 | 14 |
| Maximum word count | 66 | 65 |
| Class imbalance ratio | 2.5214 | 2.6880 |

LIAR contains missing optional metadata:

- Speaker job: 2,901 training records.
- State: 2,208 training records.
- Context: 100 training records.

These optional missing values do not require
discarding otherwise valid text claims.

FEVER training evidence-reference analysis:

- SUPPORTS: 80,035 records with references.
- REFUTES: 29,775 records with references.
- NOT ENOUGH INFO: 35,639 records without
  usable evidence references.

Evidence references are not equivalent to
retrieved evidence sentences.

Training data was used for descriptive analysis.
All splits were used for structural validation
and leakage auditing.

## 7. Duplicate and Data Quality Audit

| Metric | LIAR | FEVER | Total |
|---|---:|---:|---:|
| Repeated within-split occurrences | 17 | 10,306 | 10,323 |
| Conflicting label rows | 12 | 2,681 | 2,693 |
| Conflicting claim groups | 6 | 807 | 813 |
| Cross-split duplicate rows | 19 | 6 | 25 |
| Cross-split claim groups | 9 | 3 | 12 |
| Unique flagged rows | 50 | 16,542 | 16,592 |

Audit categories overlap and must not be summed
to calculate the number of affected records.

The duplicate audit was non-destructive.

## 8. Training Dataset Preparation

Original benchmark datasets remain preserved.
Separate training-ready datasets exclude records
according to the documented filtering policy.

| Metric | LIAR | FEVER | Total |
|---|---:|---:|---:|
| Original training records | 10,269 | 145,449 | 155,718 |
| Retained training records | 10,237 | 142,889 | 153,126 |
| Excluded training records | 32 | 2,560 | 2,592 |

### Exclusion Reasons

| Reason | Records |
|---|---:|
| Conflicting training labels | 2,569 |
| Compatible duplicates | 10 |
| Evaluation overlap | 13 |
| Total | 2,592 |

Repeated FEVER claims with distinct serialized
evidence annotations are preserved.

No evaluation labels are used to resolve
conflicting training labels.

FEVER evidence deduplication currently relies
on exact serialized annotation equality.
Equivalent evidence references with different
annotation IDs may remain duplicated.

## 9. Final Text Dataset Partitions

| Partition | LIAR | FEVER |
|---|---:|---:|
| Training-ready | 10,237 | 142,889 |
| Validation | 1,284 | 9,999 |
| Test | 1,283 | 9,999 |
| Excluded training | 32 | 2,560 |
| Total accounted | 12,836 | 165,447 |

Ten text Parquet files were generated:

- Six preserved benchmark split files.
- Two filtered training files.
- Two training exclusion files.

Processed text storage: approximately 63 MB.

Nested FEVER evidence annotations are stored as
JSON strings to maintain Parquet compatibility.

## 10. Computer Vision Pipeline

FaceForensics++ sample data consists of two
original videos and two manipulated derivatives.

All four videos share one related source group.

| Metric | Value |
|---|---:|
| Original videos | 2 |
| Manipulated videos | 2 |
| Validated videos | 4 |
| Fully decoded frames | 1,514 |
| Extracted frames | 64 |
| Real-labelled frames | 32 |
| Fake-labelled frames | 32 |
| Maximum samples per video | 16 |
| Output image dimensions | 224 x 224 |
| JPEG quality | 95 |
| Compression of source videos | c23 |
| Related source groups | 1 |

Implemented operations:

- Video metadata extraction.
- Path-based dataset label identification.
- SHA-256 file integrity checks.
- Sequential video decoding.
- Uniform temporal frame sampling.
- Aspect-ratio-preserving resizing.
- Frame manifest generation.
- Parent video relationship validation.

Extracted image storage: approximately 0.894 MiB.

Total processed video directory:
approximately 1 MB.

These videos and frames are exclusively for
pipeline testing and are not training eligible.

## 11. Data Leakage Validation

| Validation check | Result |
|---|---:|
| Exact cross-split claim overlap | 0 |
| Case-insensitive pairwise overlap | 0 |
| Cross-split claim ID overlap | 0 |
| Conflicting filtered training claim groups | 0 |
| Related video groups crossing splits | 0 |
| Orphan video frames | 0 |
| Training-eligible sample frames | 0 |

All 178,283 benchmark text records are accounted
for, including excluded training records.

Exact split validation passed for both text
datasets.

Semantic near-duplicate detection has not yet
been performed.

## 12. Automated Testing

Testing framework: Pytest.

| Metric | Result |
|---|---:|
| Total tests | 72 |
| Passed | 72 |
| Failures | 0 |
| Errors | 0 |
| Skipped | 0 |
| Test pass rate | 100% |

Test modules:

- tests/test_phase2_text.py
- tests/test_phase2_training.py
- tests/test_phase2_video.py

The suite uses synthetic records, temporary files,
synthetic images, and simulated video decoding.

Real-dataset integration validation complements
the automated unit tests.

Test pass rate is not AI model accuracy.

## 13. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- PyArrow
- OpenCV
- PyYAML
- Pytest
- Git
- GitHub

No paid API or GPU training was required for
the implemented preprocessing pipeline.

## 14. Known Limitations

- Semantic near-duplicate auditing is pending.
- FEVER test dataset provenance is unverified.
- The underlying FEVER evidence corpus has not
  yet been integrated.
- Official FaceForensics++ split assignments
  have not been verified.
- The four sample videos share one source group.
- Deepfake samples are not training eligible.
- Face detection and face cropping are pending.
- Resizing and JPEG encoding may remove subtle
  forensic information.
- Some paths and expected dataset counts remain
  specific to the current dataset snapshot.
- No machine learning models have been trained.
- Real-world misinformation detection accuracy
  has not yet been established.

## 15. Future Work

Phase 3 will focus on NLP model development:

- Establish simple classification baselines.
- Implement TF-IDF feature extraction.
- Train and evaluate traditional ML classifiers.
- Evaluate class weighting.
- Measure macro F1-score and per-class metrics.
- Perform error analysis.
- Investigate transformer-based models.

Future phases will address evidence retrieval,
semantic verification, deepfake model training,
multimodal integration, and application deployment.

## 16. Reproducibility

See preprocessing.md for execution instructions.

Generated datasets, videos, images, and audit
reports remain local and are excluded from Git.

## 17. Implementation Status

The Phase 2 preprocessing implementation,
data auditing, export pipelines, leakage checks,
and automated testing have passed their reported
verification runs.

Documentation and final release preparation
complete the remaining Phase 2 milestones.

Planned release: v0.2.0.
