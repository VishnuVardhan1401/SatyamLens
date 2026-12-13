## NLP Misinformation Classifier — v0.3.0

### Model Details

- Model architecture: RoBERTa-base
- Base model: FacebookAI/roberta-base
- Frameworks: PyTorch and Hugging Face Transformers
- Task: Six-class text classification
- Training dataset: LIAR
- Primary language: English
- Random seed: 42
- Maximum token length: 128
- Training environment: Google Colab

### Classification Labels

| Label ID | Label |
|---|---|
| 0 | pants-fire |
| 1 | false |
| 2 | barely-true |
| 3 | half-true |
| 4 | mostly-true |
| 5 | true |

### Intended Use

- Experimental misinformation pattern classification
- Preliminary claim assessment
- Research and educational applications
- Integration into an evidence-based investigation pipeline

### Out-of-Scope Use

- Independent factual verification
- Automated censorship or content removal
- Medical, legal or financial decision-making
- High-stakes decisions based solely on predicted labels
- Classification of unsupported languages

### Performance

- Validation accuracy: 29.52%
- Validation Macro F1: 28.53%
- Test accuracy: 30.24%
- Test Macro F1: 29.54%
- Relative validation F1 improvement over Linear SVM: 13.03%

### Known Limitations

LIAR primarily represents American political claims. The model has limited generalization to scientific, medical, international and regional claims.

Custom inference testing produced the false label for all four example claims, including two factually true statements. This suggests possible domain mismatch and class prediction bias.

Model scores are uncalibrated class probabilities and must not be presented as verified factual confidence.

### Responsible AI Safeguards

Every prediction is marked as unverified and requires external evidence.

### Model Storage

Trained weights are excluded from Git version control. The expected local inference directory is `models/nlp/roberta_best/`.

A separately stored copy of the trained weights and tokenizer is required to reproduce inference.

### Future Improvements

- Evidence-based claim verification
- Semantic and lexical retrieval
- Natural language inference
- Multilingual evaluation
- Probability calibration
- Out-of-domain detection and abstention