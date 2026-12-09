
## Phase 2 — Dataset Quality and Preparation

### Verified Dataset Snapshot

| Dataset | Original records |
|---|---:|
| LIAR | 12,836 |
| FEVER | 165,447 |
| Total text records | 178,283 |
| FaceForensics++ | 4 sample videos |

### Prepared Text Datasets

| Dataset | Training-ready | Validation | Test | Excluded |
|---|---:|---:|---:|---:|
| LIAR | 10,237 | 1,284 | 1,283 | 32 |
| FEVER | 142,889 | 9,999 | 9,999 | 2,560 |

All original benchmark records are preserved.

### Data Quality Findings

- 124 claims required text normalization.
- No missing labels were detected.
- 10,323 repeated within-split occurrences.
- 2,693 rows with conflicting labels.
- 25 cross-split duplicate rows.
- 16,592 unique rows flagged for review.
- 2,592 training records excluded.
- 153,126 training-ready records retained.

### Leakage Validation

The filtered training datasets and preserved
evaluation datasets passed exact and
case-insensitive cross-split overlap checks.

Semantic duplication remains unaudited.

### Dataset Bias and Intended Use

LIAR predominantly represents political claims
and may not generalize to every misinformation
domain.

FEVER uses Wikipedia-based fact-verification
claims and requires an appropriate evidence
corpus for evidence-based verification.

The two datasets must not be combined into a
single shared truthfulness label space.

The provenance of the locally labelled FEVER
test split requires further verification.

### Deepfake Dataset Restrictions

The four FaceForensics++ videos contain:

- Two original videos.
- Two manipulated derivatives.
- One related source-video group.
- 64 extracted sample images.

These samples are not suitable for independent
model training or evaluation.

Celeb-DF acquisition and larger deepfake
dataset preparation remain future work.

### Dataset Distribution

Raw datasets, processed datasets, and extracted
facial images are not committed to GitHub.

Dataset users must comply with the respective
dataset access and redistribution conditions.

For detailed results, see phase2_report.md.
