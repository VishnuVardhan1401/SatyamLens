
# SATYAMLENS - Model and Technology Selection

## 1. Objective

Select suitable machine learning, deep learning,
natural language processing, computer vision,
embedding, and retrieval technologies for the
SATYAMLENS investigation system.

Model selection considers computational requirements,
accuracy, generalization, explainability, reproducibility,
and deployment feasibility.

## 2. Development Environment

- Operating system: macOS
- Architecture: Apple Silicon ARM64
- Python: 3.11
- Editor: Visual Studio Code
- Training platform: Google Colab
- Version control: Git and GitHub

## 3. Text Misinformation Classification

Dataset:
LIAR

Baseline models:
- TF-IDF with Logistic Regression
- TF-IDF with Linear SVM

Advanced model:
- RoBERTa-base

Evaluation:
- Accuracy
- Macro F1-score
- Precision
- Recall
- Confusion matrix

Limitation:
Text classification predictions must not be treated
as definitive factual verification.

## 4. Evidence-Based Claim Verification

Dataset:
FEVER

Proposed models:
- Pretrained Natural Language Inference model
- DeBERTa-v3-based NLI model

Output labels:
- Supported
- Refuted
- Not Enough Information

The verification module will compare claims against
retrieved evidence rather than rely solely on
linguistic patterns.

## 5. Facial Image Deepfake Detection

Training dataset:
FaceForensics++

Baseline:
ResNet18

Advanced model:
EfficientNet-B0

Framework:
PyTorch and Torchvision

Explainability:
Grad-CAM

Evaluation:
- ROC-AUC
- F1-score
- Precision
- Recall
- False positive rate

## 6. Video Deepfake Detection

Technologies:
- OpenCV
- MTCNN
- PyTorch
- EfficientNet-B0

Pipeline:
1. Validate video input.
2. Extract selected video frames.
3. Detect and crop facial regions.
4. Preprocess facial images.
5. Generate frame-level predictions.
6. Aggregate frame-level predictions.
7. Produce video-level findings.

External evaluation dataset:
Celeb-DF v2

Videos without suitable facial regions must return
an inconclusive result.

## 7. Embedding Model Selection

Baseline:
sentence-transformers/all-MiniLM-L6-v2

Proposed primary candidate:
BAAI/bge-small-en-v1.5

Embedding dimensions:
384 for both models.

Evaluation:
- Recall@K
- Mean Reciprocal Rank
- Retrieval latency

The final embedding model will be selected based
on experimental retrieval performance.

References:
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
https://huggingface.co/BAAI/bge-small-en-v1.5

## 8. Evidence Retrieval

Baseline:
BM25 keyword retrieval.

Semantic retrieval:
Sentence Transformers and ChromaDB.

Advanced retrieval:
Hybrid keyword and semantic search with optional
cross-encoder reranking.

Evidence records should preserve source URLs,
document identifiers, publication dates when
available, and relevant metadata.

## 9. Retrieval-Augmented Generation

Frameworks:
- LangChain
- LangGraph

Purpose:
Generate evidence-grounded investigation reports.

The initial implementation will use a deterministic
report generator.

LLM integration will be introduced after validating
the core investigation pipeline.

Generated reports must distinguish retrieved evidence
from model predictions and avoid unsupported claims.

## 10. Database Selection

### PostgreSQL

Purpose:
- Investigation records
- Claim verification results
- Media analysis results
- Evidence references
- Investigation history

ORM:
SQLAlchemy

### ChromaDB

Purpose:
- Store evidence embeddings
- Semantic similarity search
- Evidence retrieval
- Document metadata

## 11. Investigation Workflow

Framework:
LangGraph

Proposed workflow:
1. Validate input.
2. Identify content modality.
3. Route to relevant analysis modules.
4. Analyze factual claims.
5. Analyze media manipulation.
6. Retrieve supporting or conflicting evidence.
7. Assess uncertainty.
8. Generate investigation report.
9. Store investigation results.

Factual correctness and media manipulation must
remain separate findings.

## 12. Application Development

Backend:
- FastAPI
- Pydantic
- Uvicorn

Frontend:
- Streamlit

Testing:
- Pytest

Deployment:
- Docker
- Docker Compose

## 13. Explainable AI

Text classification:
Feature importance and optional SHAP.

Deepfake detection:
Grad-CAM visualizations.

Evidence verification:
Retrieved evidence and source references.

Explanations must not be represented as definitive
proof of authenticity or factual correctness.

## 14. Computational Strategy

- Use Google Colab for GPU-intensive training.
- Use transfer learning where appropriate.
- Begin with small, reproducible experiments.
- Use the local MacBook for development and testing.
- Record training parameters and random seeds.
- Avoid committing datasets and model weights to GitHub.

## 15. Model Selection Status

The models and technologies listed in this document
are proposed implementation candidates.

Final selection depends on dataset access, software
compatibility, computational resources, licensing,
and experimental evaluation.

No performance results are claimed before training
and evaluation are completed.



## 16. Zero-Cost Implementation Policy

SATYAMLENS will be developed without mandatory paid
APIs, subscriptions, or cloud infrastructure.

### Free Embedding Models

- sentence-transformers/all-MiniLM-L6-v2
- BAAI/bge-small-en-v1.5
- intfloat/e5-small-v2 (optional comparison)

All embedding models will run locally using
Sentence Transformers.

### Free Language Models

- Qwen2.5-1.5B-Instruct
- Qwen2.5-3B-Instruct
- Llama 3.2 3B (optional alternative)

Local inference will use Ollama, subject to hardware
compatibility and applicable model licenses.

A deterministic report generator will serve as
the offline baseline and fallback.

### Free Evidence Retrieval APIs

- Google Fact Check Tools API
- Wikipedia MediaWiki API
- Wikidata API
- GDELT API
- Crossref API
- OpenAlex API (optional)

External APIs will only be used within their
available free quotas and usage policies.

### Free Infrastructure

- ChromaDB (local)
- PostgreSQL (local)
- FastAPI
- Streamlit
- LangChain
- LangGraph
- Google Colab free tier
- GitHub
- Docker Engine or eligible free Docker Desktop use

### Cost and Reliability Constraints

- No mandatory paid API keys.
- No mandatory paid cloud services.
- No automatic paid usage or billing.
- No dependence on temporary promotional credits.
- Cache evidence where permitted.
- Handle API failures and rate limits gracefully.
- Provide offline functionality where possible.
- Verify licenses and API terms before integration.

Target software and API expenditure: INR 0.

