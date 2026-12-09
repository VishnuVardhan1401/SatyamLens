# SATYAMLENS - Exploratory Data Analysis

## 1. Dataset Overview

- LIAR: 12,836 claims
- FEVER: 165,447 claims
- Total: 178,283 claims

## 2. Analysis Methodology

Descriptive analysis for model development is
restricted to training data.

All dataset splits are used for structural
validation and duplicate leakage auditing.

## 3. LIAR Findings

- Six truthfulness classes.
- Largest training class: half-true (2,123).
- Smallest training class: pants-fire (842).
- Class imbalance ratio: approximately 2.52:1.
- Average training claim length: 17.91 words.

## 4. FEVER Findings

- Three fact-verification classes.
- Largest training class: SUPPORTS (80,035).
- Smallest training class: REFUTES (29,775).
- Class imbalance ratio: approximately 2.69:1.
- Average training claim length: 8.10 words.

## 5. Data Quality Findings

- Modified claims: 124.
- Within-split duplicate occurrences: 10,323.
- Conflicting label rows: 2,693.
- Cross-split duplicate rows: 25.
- Unique flagged rows: 16,592.
- Records removed during auditing: 0.

Audit categories overlap.

## 6. Model Development Implications

- Use macro F1-score and per-class metrics.
- Evaluate class weighting during training.
- Preserve negation, dates and numbers.
- Prevent cross-split data leakage.
- Preserve distinct FEVER evidence annotations.
- Keep LIAR and FEVER label spaces separate.

## 7. Limitations

Exact-match auditing does not detect all
semantic or near-duplicate claims.

Evidence references do not guarantee access
to the underlying evidence text.

The provenance of the locally labelled FEVER
test split must be verified before claiming
official benchmark performance.

## 8. Reproducibility

Run:

    python -m scripts.run_eda

Generated charts:

    artifacts/eda/

Generated statistical report:

    artifacts/reports/eda_summary.json

Generated artifacts remain local under the
project's existing Git ignore configuration.