clean_claim,label_id,predicted_label_id
We have less Americans working now than in the 70s.,2,4
Says Having organizations parading as being social welfare organizations and then being involved in the political combat harkens back to why the statute a hundred years ago said that they were prohibited.,1,2
Says nearly half of Oregons children are poor.,3,5
"Says when armed civilians stop mass shootings with guns, an average of 2.5 people die; otherwise, an average of 18 people die.",1,3
Says Tennessee is providing millions of dollars to virtual school company for results at the bottom of the bottom.,5,3

## Custom Claim Inference Verification

The fine-tuned RoBERTa model was evaluated using four manually selected claims outside the LIAR benchmark and one invalid input.

| Claim | Expected Label | Predicted Label | Model Score |
|---|---|---|---|
| The Earth revolves around the Sun. | true | false | 0.361771 |
| The Earth is completely flat. | false | false | 0.386313 |
| Drinking hot water can cure every viral infection. | false | false | 0.334478 |
| India's Chandrayaan-3 successfully landed on the Moon in August 2023. | true | false | 0.323868 |
| Empty input | Rejected | ValueError | N/A |

### Observations

- All four valid claims were successfully processed by the inference pipeline.
- Two of the four claims received correct labels.
- All four predictions were assigned the false class.
- Empty input was correctly rejected.
- Every prediction was marked as unverified and requiring external evidence.

### Limitations

The model demonstrates limited generalization to claims outside the LIAR dataset's primary political domain. The observed predictions suggest possible class bias and domain mismatch, although the small sample size prevents definitive conclusions.

The classifier's probabilities are uncalibrated and must not be interpreted as factual confidence scores.

Phase 4 will introduce evidence retrieval and natural language inference to support evidence-based claim verification.

## Phase 3 — Final Experiment Summary

### Objective

Develop a reproducible NLP classification pipeline for preliminary misinformation assessment using classical machine learning and transformer-based architectures.

### Models Evaluated

- Majority-class Dummy Classifier
- TF-IDF with Logistic Regression
- TF-IDF with Multinomial Naive Bayes
- TF-IDF with Linear SVM
- Fine-tuned RoBERTa-base

### Final Model Selection

RoBERTa-base was selected using validation Macro F1 before evaluating the held-out test dataset.

| Metric | Result |
|---|---:|
| Best classical model | Linear SVM |
| Classical validation Macro F1 | 0.252386 |
| RoBERTa validation accuracy | 0.295171 |
| RoBERTa validation Macro F1 | 0.285282 |
| RoBERTa validation weighted F1 | 0.289975 |
| RoBERTa test accuracy | 0.302416 |
| RoBERTa test Macro F1 | 0.295364 |
| Relative validation F1 improvement | 13.03% |

### Evaluation Artifacts

- `reports/nlp/classical_results.json`
- `reports/nlp/classical_confusion_matrix.png`
- `reports/nlp/transformer_results.json`
- `reports/nlp/selection.json`
- `reports/nlp/test_results.json`
- `reports/nlp/test_confusion_matrix.png`

### Software Testing

- Previous project tests: 72
- Phase 3 data and metric tests: 18
- Phase 3 inference tests: 10
- Total passing tests: 100
- Failed tests: 0

### Conclusion

RoBERTa demonstrated improved validation Macro F1 compared with the strongest classical model. However, the absolute classification performance and custom claim predictions indicate limited real-world generalization.

The classifier is suitable as an experimental component of SATYAMLENS, not as a standalone fact-checking system.

Future development will focus on evidence retrieval, semantic search, evidence reranking and claim-evidence verification.