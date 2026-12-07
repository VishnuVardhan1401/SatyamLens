
# SATYAMLENS - Dataset Access and Acquisition

## 1. Objective

Acquire authorized research datasets for text
misinformation classification, evidence-based claim
verification, facial manipulation detection, and
cross-dataset evaluation.

All datasets are obtained without mandatory payment.

Acquisition date: 2026-12-07

## 2. Dataset Summary

| Dataset | Acquired records | Status |
|---|---:|---|
| LIAR | 12,836 claims | Verified |
| FEVER | 165,447 claims | Verified |
| FaceForensics++ | 4 videos | Initial acquisition |
| Celeb-DF v2 | 0 videos | Download deferred |

## 3. LIAR Dataset

Research paper:
https://aclanthology.org/P17-2067/

Download source:
https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

Dataset version:
1.0, April 23, 2017.

Purpose:
Text misinformation classification.

Local directory:
data/raw/liar/

### Acquired Files

- train.tsv
- valid.tsv
- test.tsv
- README
- liar_dataset.zip

### Dataset Splits

- Training: 10,269
- Validation: 1,284
- Testing: 1,283
- Total: 12,836

### Classification Labels

- true
- mostly-true
- half-true
- barely-true
- false
- pants-fire

### Integrity Verification

ZIP archive validation: PASSED.

Dataset row counts: PASSED.

SHA-256:

611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7

Checksum verification: PASSED.

### Usage Restrictions

The original dataset README permits research
purposes only.

Original sources retain their copyright.

The dataset must not be redistributed through
the public project repository.

### Data Leakage Considerations

Speaker credit history columns include the
current statement.

These features will be excluded from the initial
text classification models to reduce target leakage.

### Acquisition Status

Successfully downloaded and verified.

Dataset cost: INR 0.

## 4. FEVER Dataset

Official website:
https://fever.ai/dataset/fever.html

License information:
https://fever.ai/download/fever/license.html

Purpose:
Evidence-based factual claim verification.

Local directory:
data/raw/fever/

### Download Sources

Training:
https://fever.ai/download/fever/train.jsonl

Validation:
https://fever.ai/download/fever/paper_dev.jsonl

Testing:
https://fever.ai/download/fever/paper_test.jsonl

### Acquired Files

- train.jsonl
- dev.jsonl
- test.jsonl

### Dataset Splits

- Training: 145,449
- Validation: 9,999
- Testing: 9,999
- Total: 165,447

The acquired files represent the selected labelled
splits of the FEVER benchmark.

### Training Label Distribution

- SUPPORTS: 80,035
- REFUTES: 29,775
- NOT ENOUGH INFO: 35,639

### Validation Label Distribution

- SUPPORTS: 3,333
- REFUTES: 3,333
- NOT ENOUGH INFO: 3,333

### Testing Label Distribution

- SUPPORTS: 3,333
- REFUTES: 3,333
- NOT ENOUGH INFO: 3,333

### Integrity Verification

JSON parsing: PASSED.

Required fields: PASSED.

Dataset row counts: PASSED.

Label distribution verification: PASSED.

### SHA-256 Checksums

train.jsonl:

eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6

dev.jsonl:

41158707810008747946bf23471e82df53e77a513524b9e3ec1c2e674ef5ef8c

test.jsonl:

fb7b0280a0adc2302bbb29bfb7af37274fa585de3171bcf908f180642d11d88e

All checksums match the expected reference values.

### Observations

The training dataset has an imbalanced label
distribution.

Validation and testing datasets are balanced.

The original benchmark splits will be preserved.

The acquired claim files contain evidence references,
not the complete Wikipedia evidence corpus.

The evidence corpus will be acquired separately
during evidence retrieval development.

### Acquisition Status

Selected claim files successfully downloaded
and verified.

Dataset cost: INR 0.

## 5. FaceForensics++

Official repository:
https://github.com/ondyari/FaceForensics

Purpose:
Facial manipulation detection model training.

Local directory:
data/raw/faceforensics/

Application date:
2026-12-07

Access status:
Download instructions received.

Download script:
faceforensics_download_v4.py

Download server:
EU2

Compression:
c23

### Initial Acquired Videos

Original:

- 585.mp4
- 599.mp4

Manipulated:

- 585_599.mp4
- 599_585.mp4

Total original videos: 2.

Total manipulated videos: 2.

Total videos: 4.

Initial directory storage: 8.3M as reported by du.

### Verification

Download completion: PASSED.

MP4 container identification: PASSED.

Git ignore verification: PASSED.

Full video decoding:
Pending during preprocessing.

### Data Leakage Considerations

Related original and manipulated videos must
remain within the same dataset split.

The initial four videos are acquisition and
pipeline-testing samples, not a sufficient
training dataset.

### Usage Restrictions

Subject to the FaceForensics terms of use.

Restricted videos and authorized download scripts
must not be redistributed.

### Acquisition Status

Initial sample acquisition completed.

Controlled training subset acquisition is pending.

Dataset cost: INR 0.

## 6. Celeb-DF v2

Official repository:
https://github.com/yuezunli/celeb-deepfakeforensics

Purpose:
Independent cross-dataset deepfake evaluation.

Local directory:
data/raw/celeb_df/

Access status:
Download link received on 2026-12-07.

Archive size:
9.3 GB as displayed by Google Drive.

Download status:
Deferred until the evaluation phase.

Reason:
Avoid unnecessary local storage consumption
during early development.

Usage:
Subject to applicable dataset usage terms.

Redistribution:
Restricted dataset files must not be uploaded
to public repositories.

## 7. Data Management

- Preserve original dataset files.
- Separate raw and processed data.
- Maintain dataset sources and versions.
- Preserve official benchmark splits.
- Prevent training and testing data leakage.
- Record dataset checksums.
- Exclude restricted files from GitHub.
- Protect local database files and API credentials.
- Do not publish restricted media.

## 8. Cost Policy

Total dataset acquisition expenditure: INR 0.

SATYAMLENS will use free embedding models,
local language models, free public APIs,
and free development frameworks.

No mandatory paid API services are permitted.

## 9. Remaining Dataset Work

- Perform full video decoding validation.
- Prepare FaceForensics++ dataset manifests.
- Acquire a controlled deepfake training subset.
- Establish leakage-safe video splits.
- Acquire permitted Wikipedia evidence data.
- Download Celeb-DF v2 during evaluation.
- Perform data preprocessing and exploratory analysis.

## 10. Current Status

Initial dataset acquisition and verification
completed for Phase 1.

Remaining dataset work will be performed in
the relevant implementation phases.

No machine learning models have been trained.

No model performance results are claimed.
