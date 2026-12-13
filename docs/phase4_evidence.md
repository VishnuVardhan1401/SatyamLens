# Phase 4 — Evidence retrieval and verification

Status: implementation supplied; real-model benchmark and full repository regression pending.

- FEVER train annotations select a deterministic subset of Wikipedia pages; development labels/evidence are not used to select pages or as retrieval inputs. All usable sentences from selected pages are indexed, not just gold sentences. Background pages are deterministic but not a random sample of Wikipedia.
- Official snapshot: June 2017 Wikipedia, https://fever.ai/dataset/fever.html ; Thorne et al., NAACL 2018. Wikipedia licensing and attribution apply; corpus files are not distributed here.
- BGE-small-en-v1.5 normalized vectors, cosine similarity, local Qdrant; BM25 inverted index; RRF k=60; MS MARCO MiniLM L6 cross-encoder; DeBERTa-v3-small NLI. Model IDs in engine.py. No external inference API.
- Retrieval takes only claim text. The title provides context and is passed with sentence text. NLI premise is evidence, hypothesis is claim. A predeclared 0.8 threshold is heuristic, not calibrated. Conflicting signals or weak evidence abstain. This is single-sentence verification, not full multi-hop reasoning.
- Evaluation uses stratified seeded labelled development sample, excluding exact normalized train overlap and within-dev duplicates; it reports corpus coverage, Recall@5 over union of gold sentences, MRR@5, complete gold group hit, and conditional retrieval scores for fully covered claims. Label accuracy, Macro F1, confusion matrix, strict evidence-and-label accuracy and latency are recorded. Scores are not official FEVER leaderboard results. The public shared-task blind test is not labelled. Do not tune on the final reported sample.
- The June 2017 snapshot cannot verify contemporary facts. Wikipedia is not definitive authority; source URLs point to live articles that may differ from the historical text. English-only initial scope. Model scores are not probabilities of truth.
- Corpus, model caches and Qdrant data stay out of Git. Commit the code, dependency lock, aggregate report and documentation. Before release, run all prior tests, model smoke tests, benchmark and document real results, errors and limitations.

Sources: https://huggingface.co/BAAI/bge-small-en-v1.5 ; https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 ; https://huggingface.co/cross-encoder/nli-deberta-v3-small ; https://github.com/qdrant/qdrant-client .
