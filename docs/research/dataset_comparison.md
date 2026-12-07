
# SATYAMLENS - Dataset Research and Selection

## 1. Objective

Identify suitable datasets for misinformation detection,
evidence-based claim verification, and facial deepfake
detection.

Datasets are selected based on quality, accessibility,
label reliability, research relevance, computational
requirements, and usage restrictions.

## 2. Text Misinformation Dataset

### LIAR

- Published: 2017
- Size: Approximately 12,800 labeled statements
- Modality: Text
- Labels: Six truthfulness categories
- Purpose: Text classification baseline
- Status: Provisionally selected
- Limitation: Political-domain bias and limited context

Source:
https://aclanthology.org/P17-2067/

### ISOT

- Size: 44,898 news articles
- Modality: Text
- Purpose: Additional news classification experiments
- Status: Optional
- Limitation: Potential source and writing-style bias

## 3. Evidence-Based Claim Verification

### FEVER

- Published: 2018
- Size: 185,445 claims
- Modality: Text and evidence
- Labels:
  - Supported
  - Refuted
  - Not Enough Information
- Purpose: Evidence retrieval and claim verification
- Status: Provisionally selected
- Limitation: Wikipedia-based benchmark does not
  represent all real-world misinformation.

Source:
https://fever.ai/

## 4. Deepfake Detection

### FaceForensics++

- Published: 2019
- Original videos: 1,000
- Manipulated videos: 4,000
- Modality: Image frames and video
- Manipulation methods:
  - DeepFakes
  - Face2Face
  - FaceSwap
  - NeuralTextures
- Purpose: Training and in-domain evaluation
- Status: Pending dataset access approval

Source:
https://github.com/ondyari/FaceForensics

### Celeb-DF v2

- Published: 2020
- Celebrity real videos: 590
- Manipulated videos: 5,639
- Additional real YouTube videos exist in the release.
- Modality: Video
- Purpose: Cross-dataset evaluation
- Status: Pending dataset access approval

Source:
https://github.com/yuezunli/celeb-deepfakeforensics

## 5. Proposed Dataset Strategy

| Module | Dataset |
|---|---|
| Text classification | LIAR |
| Claim verification | FEVER |
| Deepfake training | FaceForensics++ |
| Cross-dataset testing | Celeb-DF v2 |

## 6. Data Management

- Store original datasets in data/raw/.
- Store processed datasets in data/processed/.
- Use Google Colab for GPU-intensive training.
- Do not upload restricted datasets to GitHub.
- Preserve dataset source references.
- Record dataset versions and preprocessing steps.
- Prevent training and testing data leakage.
- Split videos before extracting frames.
- Keep external evaluation data separate from training.

## 7. Ethical and Legal Considerations

- Review dataset licenses before downloading.
- Respect privacy and usage restrictions.
- Avoid unauthorized redistribution of media.
- Communicate model uncertainty.
- Do not treat AI predictions as definitive proof.
- Return insufficient evidence when appropriate.

## 8. Current Status

Dataset candidates have been identified.

License verification, access approval, dataset inspection,
and final selection are pending.
