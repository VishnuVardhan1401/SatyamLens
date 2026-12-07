
# SATYAMLENS - Evaluation Strategy

## 1. Objective

Evaluate the reliability, accuracy, generalization,
explainability, retrieval quality, and computational
efficiency of the SATYAMLENS investigation system.

The evaluation will independently assess factual
claim verification and media manipulation detection.

## 2. Evaluation Principles

- Use reproducible experiments.
- Prevent training and testing data leakage.
- Compare baseline and advanced models.
- Preserve official dataset splits where available.
- Evaluate generalization on unseen datasets.
- Measure uncertainty and confidence calibration.
- Report limitations and failure cases.
- Use free models, APIs, and computational resources.
- Do not report fabricated performance metrics.

## 3. Dataset Splitting Strategy

Use official benchmark splits where available.

For datasets without official splits, use a proposed
70% training, 15% validation, and 15% testing split.

Random seed: 42

Requirements:

- Preserve class distributions where appropriate.
- Remove or group duplicate samples.
- Split videos before extracting frames.
- Group original videos with their manipulated versions.
- Prevent source-video overlap across splits.
- Check identity overlap where feasible.
- Keep external evaluation datasets independent.
- Fit preprocessing only on training data.
- Do not tune models using test datasets.

## 4. Text Misinformation Classification

Dataset:
LIAR

Models:

- TF-IDF with Logistic Regression
- TF-IDF with Linear SVM
- RoBERTa-base

Metrics:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Per-class precision
- Per-class recall
- Confusion matrix

Primary metric:
Macro F1-score.

Text classification results must not be interpreted
as definitive factual verification.

## 5. Evidence-Based Claim Verification

Dataset:
FEVER

Metrics:

- Label accuracy
- Macro F1-score
- Evidence precision
- Evidence recall
- FEVER score

Output categories:

- Supported
- Refuted
- Not Enough Information

Evaluate verification using both gold evidence
and automatically retrieved evidence.

## 6. Image Deepfake Detection

Dataset:
FaceForensics++ facial frames.

Models:

- ResNet18
- EfficientNet-B0

Metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- False positive rate
- Confusion matrix

Primary metric:
ROC-AUC.

Evaluate individual manipulation methods and
compression conditions where possible.

## 7. Video Deepfake Detection

Training dataset:
FaceForensics++

External evaluation dataset:
Celeb-DF v2

Evaluation:

- Frame-level classification
- Video-level classification
- Cross-dataset generalization
- Inference latency
- False positive rate
- Inconclusive result rate

Aggregate frame predictions using a documented
video-level scoring method.

Videos without suitable faces must return
an inconclusive result.

## 8. Embedding Model Evaluation

Free embedding models:

- sentence-transformers/all-MiniLM-L6-v2
- BAAI/bge-small-en-v1.5

Metrics:

- Recall@1
- Recall@5
- Recall@10
- Mean Reciprocal Rank
- Retrieval latency
- Memory consumption

Compare models using the same evidence corpus,
queries, and evaluation conditions.

## 9. Evidence Retrieval Evaluation

Compare:

- BM25 keyword retrieval
- MiniLM semantic retrieval
- BGE semantic retrieval
- Hybrid retrieval

Evaluate retrieval against known relevant evidence.

Measure:

- Recall@K
- Precision@K
- Mean Reciprocal Rank
- Retrieval latency

Record the evidence corpus version and indexing
configuration for reproducibility.

## 10. Confidence and Uncertainty

Evaluate predicted probabilities using:

- Brier score
- Expected Calibration Error
- Reliability diagrams

Select classification thresholds using validation
data rather than test data.

The system must support inconclusive findings
when evidence or media quality is insufficient.

Model confidence must not be represented as
absolute certainty.

## 11. Explainability Evaluation

Text classification:

- Inspect influential features.
- Review misclassified claims.

Deepfake detection:

- Generate Grad-CAM visualizations.
- Inspect incorrect predictions.

Evidence verification:

- Preserve evidence references.
- Verify that evidence supports reported conclusions.

Visual explanations do not independently prove
that media has been manipulated.

## 12. Investigation Report Evaluation

Evaluate:

- Factual consistency
- Evidence traceability
- Citation correctness
- Unsupported claim rate
- Appropriate uncertainty communication
- Separation of factuality and media authenticity

Compare deterministic report generation with
a free locally hosted language model.

Use a documented human-review rubric.

## 13. Multimodal Investigation Evaluation

Construct test cases containing:

- Authentic media with supported claims.
- Authentic media with refuted claims.
- Manipulated media with supported claims.
- Manipulated media with refuted claims.
- Claims with insufficient evidence.
- Media with insufficient visual quality.

Compare independent factuality and authenticity
findings against a combined decision baseline.

This experiment will evaluate the proposed
SATYAMLENS research hypothesis.

## 14. Application Performance

Measure:

- API response time
- Median and P95 inference latency
- Memory consumption
- Error handling
- Invalid input handling
- External API failure recovery
- Offline fallback behavior

Record hardware and software configurations.

## 15. Experiment Tracking

Each experiment must record:

- Experiment identifier
- Dataset and version
- Model and checkpoint
- Random seed
- Training configuration
- Evaluation metrics
- Hardware configuration
- Execution time
- Observed limitations

Store experiment summaries without committing
restricted datasets or large model weights.

## 16. Planned Experiments

EXP-01:
Logistic Regression vs Linear SVM.

EXP-02:
Classical text classification vs RoBERTa.

EXP-03:
ResNet18 vs EfficientNet-B0.

EXP-04:
In-domain vs cross-dataset deepfake evaluation.

EXP-05:
MiniLM vs BGE embedding retrieval.

EXP-06:
Keyword vs semantic vs hybrid retrieval.

EXP-07:
Claim verification with and without evidence.

EXP-08:
Combined vs independent investigation findings.

EXP-09:
Deterministic vs local LLM report generation.

## 17. Zero-Cost Evaluation Policy

All experiments will use free-to-use models,
open-source frameworks, local databases, and
Google Colab free-tier resources.

No paid embedding APIs or paid language model
APIs will be required.

External evidence APIs must remain within
verified free usage limits.

## 18. Current Status

Evaluation methodology has been proposed.

Experiments have not yet been executed.

Performance results will be documented only
after implementation, training, and testing.
