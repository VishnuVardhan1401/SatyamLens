
# SATYAMLENS - Literature Review

## 1. Research Objective

Review existing misinformation detection, deepfake
detection, evidence retrieval, and multimodal
fact-checking systems to identify relevant limitations
and establish the proposed project direction.

## 2. Existing Research

### 2.1 LIAR (2017)

Focus:
Text-based misinformation classification.

Limitation:
Text classification does not independently establish
the factual correctness of unseen claims.

Reference:
https://aclanthology.org/P17-2067/

### 2.2 FEVER (2018)

Focus:
Evidence-based factual claim verification.

Contribution:
Supports claim verification using evidence and
Supported, Refuted, and Not Enough Information labels.

Limitation:
The benchmark primarily relies on Wikipedia evidence.

Reference:
https://fever.ai/

### 2.3 FaceForensics++ (2019)

Focus:
Facial manipulation detection.

Contribution:
Provides a benchmark containing multiple facial
manipulation techniques.

Limitation:
Performance on known manipulation methods may not
generalize to unseen generation techniques.

Reference:
https://github.com/ondyari/FaceForensics

### 2.4 Celeb-DF (2020)

Focus:
High-quality facial deepfake detection.

Contribution:
Provides a challenging benchmark for evaluating
deepfake detection systems.

Limitation:
Celebrity-focused data does not represent every
real-world manipulation scenario.

Reference:
https://github.com/yuezunli/celeb-deepfakeforensics

### 2.5 MOCHEG (2023)

Focus:
Multimodal fact-checking and explanation generation.

Contribution:
Combines evidence retrieval, claim verification,
and explanation generation.

Reference:
https://doi.org/10.1145/3539618.3591879

Implementation:
https://github.com/VT-NLP/Mocheg

### 2.6 DEFAME (2025)

Focus:
Dynamic evidence-based multimodal fact-checking.

Contribution:
Uses multimodal experts and a structured
fact-checking workflow.

Reference:
https://github.com/multimodal-ai-lab/DEFAME

### 2.7 Fact or Fake? (2026)

Focus:
Evaluating deepfake detectors in multimodal
misinformation detection.

Key observation:
Media manipulation signals and factual correctness
should not be treated as equivalent.

Status:
Research preprint.

Reference:
https://arxiv.org/abs/2602.01854

## 3. Identified Research Challenges

- Generalization to unseen deepfake techniques.
- Dataset bias and data leakage.
- Misleading captions attached to authentic media.
- Insufficient or conflicting factual evidence.
- Unreliable model confidence.
- Explainability of investigation results.
- Reproducibility of evaluation results.

## 4. Proposed SATYAMLENS Approach

SATYAMLENS proposes an integrated investigation
application with separate media authenticity and
factual claim verification modules.

Planned capabilities:

- Text misinformation classification.
- Evidence-based claim verification.
- Facial image and video manipulation detection.
- Semantic evidence retrieval.
- Retrieval-augmented generation.
- Independent authenticity and factuality findings.
- Explainable investigation reports.
- Uncertainty-aware decision-making.
- Cross-dataset model evaluation.
- Investigation history and evidence tracking.

## 5. Proposed Differentiation

The project emphasizes independent assessment of
media manipulation and factual correctness.

The system will avoid treating a genuine image as
proof that an associated claim is true.

The proposed implementation will prioritize
reproducibility, modular architecture, evidence
traceability, and transparent evaluation.

## 6. Research Hypothesis

Separating media authenticity assessment from
evidence-based claim verification may reduce
incorrect conclusions caused by conflating
visual authenticity with factual correctness.

This hypothesis must be experimentally evaluated.

## 7. Novelty and Limitations

Existing research already addresses multimodal
fact-checking and deepfake detection.

SATYAMLENS does not claim to be the first system
to combine these technologies.

Its contribution will be evaluated through its
implementation, experimental comparisons,
investigation workflow, and usability.

## 8. Current Status

Preliminary literature review completed.

Further research, dataset access verification,
model selection, and experimental validation
are pending.
