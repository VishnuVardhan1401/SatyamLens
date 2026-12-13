<WritingBlock id="58202" variant="document"># SATYAMLENS
Beyond Detection. Towards the Truth.
An evidence- and provenance-aware multimodal misinformation and deepfake investigation system.
Overview
SATYAMLENS is an AI-assisted investigation platform designed to analyse suspicious text, images, videos and online claims using machine learning, natural language processing, computer vision and evidence-based retrieval.

The project distinguishes between media authenticity, contextual authenticity and factual verification.
Planned Features
- Multilingual claim extraction
- Evidence retrieval using semantic and hybrid search
- Image-text contextual consistency analysis
- Video deepfake detection
- Media provenance investigation
- Evidence-based claim verification
- Explainable investigation reports
- Confidence calibration and uncertainty estimation



## Phase 2 — Data Preprocessing and Validation

The SATYAMLENS preprocessing layer supports
reproducible text and video dataset preparation
for misinformation and deepfake investigation.

### Phase 2 Engineering Results

| Metric | Result |
|---|---:|
| Original text records preserved | 178,283 |
| Training-ready text records | 153,126 |
| Excluded training records | 2,592 |
| EDA visualizations | 8 |
| Text Parquet files | 10 |
| Validated sample videos | 4 |
| Successfully decoded video frames | 1,514 |
| Extracted sample images | 64 |
| Exact cross-split claim overlap | 0 |
| Case-insensitive cross-split overlap | 0 |
| Automated tests passed | 72/72 |

### Implemented Capabilities

- LIAR and FEVER dataset ingestion.
- Meaning-preserving text preprocessing.
- Dataset-specific label encoding.
- Duplicate and conflicting label detection.
- Exploratory data analysis.
- Training dataset filtering.
- Parquet dataset export.
- Video metadata and frame extraction.
- SHA-256 integrity verification.
- Exact dataset leakage validation.
- Automated regression testing.

### Preprocessing Technology Stack

Python, Pandas, NumPy, Matplotlib, PyArrow,
OpenCV, PyYAML, Pytest, Git, and GitHub.

### Quick Verification

Run automated tests:

    python -m pytest -v

Run text preprocessing:

    python -m scripts.run_text_pipeline

Generate the sample video manifest:

    python -m src.preprocessing.video_manifest

Run sample video preprocessing:

    python -m scripts.run_video_pipeline

Verify processed dataset splits:

    python -m scripts.verify_dataset_splits

Dataset-dependent commands require separately
obtained local dataset files.

### Documentation

- [Problem Statement](docs/problem_statement.md)
- [System Architecture](docs/architecture.md)
- [Dataset Card](docs/dataset_card.md)
- [EDA Findings](docs/eda_findings.md)
- [Preprocessing Guide](docs/preprocessing.md)
- [Phase 2 Technical Report](docs/phase2_report.md)

### Responsible AI and Current Limitations

SATYAMLENS is under active development.

The current implementation provides validated
data preprocessing infrastructure rather than
a deployed misinformation detection model.

Semantic near-duplicate detection, FEVER test
provenance verification, and larger deepfake
dataset preparation remain pending.

The 64 extracted images are pipeline-testing
samples and are not training eligible.

The project prioritizes free-to-use tools,
open-weight models, and local processing.

### Development Roadmap

- [x] Phase 0 — Project Setup
- [x] Phase 1 — Research and Dataset Acquisition
- [x] Phase 2 — Data Preprocessing and EDA
- [ ] Phase 3 — NLP Model Development
- [ ] Phase 4 — Evidence Retrieval and Verification
- [ ] Phase 5 — Deepfake Detection
- [ ] Phase 6 — Multimodal Integration
- [ ] Phase 7 — API, Frontend and Deployment

### Version

Current version: v0.2.0

Phase 2 preprocessing, exploratory data analysis,
dataset validation, automated testing, and technical
documentation are complete.

Next milestone: Phase 3 — NLP Model Development.


## Phase 3 — NLP Misinformation Detection

Implemented a leakage-aware, six-class NLP classification pipeline using classical machine learning and transformer-based models.

### Features

- Validated LIAR dataset ingestion
- TF-IDF feature extraction
- Logistic Regression, Naive Bayes and Linear SVM
- Hyperparameter tuning with GridSearchCV
- Class imbalance handling
- RoBERTa-base fine-tuning
- Validation-based model selection
- Independent held-out test evaluation
- Confusion matrix and error analysis
- Reusable inference interface
- Automated software testing

### Benchmark Results

| Model | Validation Macro F1 |
|---|---:|
| Linear SVM | 25.24% |
| RoBERTa-base | 28.53% |

**Selected model:** RoBERTa-base

- Relative validation Macro F1 improvement: 13.03%
- Held-out test accuracy: 30.24%
- Held-out test Macro F1: 29.54%
- Automated tests: 100 passing

### Execution

Validate processed data:

`python -m src.nlp.data`

Train classical models:

`python -m src.nlp.train_baselines`

Fine-tune RoBERTa in a configured transformer environment:

`python -m src.nlp.train_transformer`

Run automated tests:

`python -m pytest -q`

### Inference

With the trained model artifacts restored and inference dependencies installed:

`python -m src.nlp.predict --text "Your claim here"`

### Model Artifacts

Large trained model weights and datasets are excluded from Git. Restore the trained RoBERTa weights and tokenizer into `models/nlp/roberta_best/` before running transformer inference.

### Important Limitations

SATYAMLENS currently provides preliminary, unverified text classifications. Predictions must not be interpreted as factual verdicts.

Evidence retrieval and evidence-based claim verification will be implemented in Phase 4.

**Current version:** v0.3.0

**Phase 3:** NLP Model Development — Completed

**Next Phase:** Evidence Retrieval and Fact Verification
