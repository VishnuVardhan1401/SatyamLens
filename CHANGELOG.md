
# Changelog

All notable changes to SATYAMLENS are documented
in this file.

## [0.2.0] - Data Preprocessing and Validation

### Added

- LIAR dataset ingestion and validation.
- FEVER claim and evidence ingestion.
- Unicode and whitespace normalization.
- Dataset-specific label encoding.
- SHA-256 claim fingerprinting.
- Duplicate and conflicting label auditing.
- Exploratory data analysis with eight charts.
- Reproducible Parquet dataset export.
- Separate filtered training datasets.
- Training exclusion and quarantine records.
- FaceForensics++ video metadata manifest.
- Full sequential video decoding.
- Uniform temporal frame sampling.
- Aspect-ratio-preserving image resizing.
- Frame manifest generation.
- Exact and case-insensitive split validation.
- Video source-group leakage protection.
- Automated Pytest regression tests.
- Consolidated Phase 2 audit summary.
- Technical documentation and reproduction guide.

### Verified Results

- 178,283 original text records preserved.
- 153,126 training-ready text records.
- 2,592 training records excluded.
- Zero original benchmark records lost.
- Four sample videos fully validated.
- 1,514 video frames successfully decoded.
- 64 sample images extracted.
- Zero exact cross-split claim overlaps.
- Zero case-insensitive cross-split overlaps.
- 72 automated tests passed.

### Known Limitations

- Semantic near-duplicate auditing is pending.
- FEVER test provenance remains unverified.
- Official FaceForensics++ splits remain unverified.
- Sample video frames are not training eligible.
- Face detection and cropping are pending.
- Machine learning models have not been trained.

## [0.1.0] - Research and Dataset Acquisition

### Added

- Initial project repository and directory structure.
- Python development environment.
- Project problem statement.
- Initial system architecture.
- Dataset and model documentation.
- Research and dataset selection.
- Initial LIAR and FEVER dataset acquisition.
- FaceForensics++ sample acquisition.

## [0.3.0] - 2026-12-13

### Added
- Six-class NLP misinformation classification using the LIAR dataset.
- TF-IDF feature extraction and classical machine learning pipelines.
- Logistic Regression, Multinomial Naive Bayes and Linear SVM classifiers.
- Hyperparameter tuning and class imbalance handling.
- RoBERTa-base fine-tuning using Google Colab.
- Validation-based model selection and held-out test evaluation.
- Confusion matrices and classification reports.
- Reusable claim prediction interface with input validation.
- 28 new automated NLP tests.

### Performance
- Best classical validation Macro F1: 25.24%.
- RoBERTa validation accuracy: 29.52%.
- RoBERTa validation Macro F1: 28.53%.
- Relative validation Macro F1 improvement: 13.03%.
- Held-out test accuracy: 30.24%.
- Held-out test Macro F1: 29.54%.
- Total automated tests: 100 passing.

### Documentation
- Updated README, architecture, model card and NLP experiment report.
- Documented custom claim predictions and model limitations.

### Known Limitations
- Limited generalization beyond the LIAR dataset.
- Uncalibrated model probabilities.
- Predictions require external evidence and must not be treated as factual verdicts.

### Next Phase
- Evidence retrieval and evidence-based fact verification.