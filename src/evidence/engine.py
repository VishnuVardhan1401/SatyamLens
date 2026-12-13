"""Local dense indexing, hybrid search, cross-encoder reranking and NLI."""
import json
import uuid
from pathlib import Path
from .core import BM25, clean_claim, decide, doc_text, read_jsonl, rrf, sha256, write_json

EMBED = 'BAAI/bge-small-en-v1.5'
RERANK = 'cross-encoder/ms-marco-MiniLM-L6-v2'
NLI = 'cross-encoder/nli-deberta-v3-small'
COLLECTION = 'fever_sentences'
PREFIX = 'Represent this sentence for searching relevant passages: '
DEFAULT_CORPUS = 'data/processed/evidence/corpus.jsonl'
DEFAULT_INDEX = 'artifacts/evidence/qdrant'


def embedder(device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED, device=device, trust_remote_code=False)


def index(corpus=DEFAULT_CORPUS, path=DEFAULT_INDEX, device='cpu', batch=32):
    from qdrant_client import QdrantClient, models
    if batch < 1:
        raise ValueError('batch must be positive')
    docs = list(read_jsonl(corpus))
    if not docs or len({d['id'] for d in docs}) != len(docs):
        raise ValueError('Corpus must be nonempty with unique IDs')
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'{path} already exists; use a new index path')
    model = embedder(device)
    dim = model.get_sentence_embedding_dimension()
    if not dim:
        raise ValueError('Unknown embedding dimension')
    path.mkdir(parents=True, exist_ok=True)
    with_client = QdrantClient(path=str(path))
    try:
        with_client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for start in range(0, len(docs), batch):
            subset = docs[start:start + batch]
            vectors = model.encode([doc_text(d) for d in subset], batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
            points = [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, d['id'])), vector=v.tolist(), payload={'evidence_id': d['id']}) for d, v in zip(subset, vectors)]
            with_client.upsert(COLLECTION, points, wait=True)
            if start % (batch * 25) == 0:
                print(f'Indexed {min(start + batch, len(docs))}/{len(docs)}', flush=True)
        count = with_client.count(COLLECTION, exact=True).count
        if count != len(docs):
            raise RuntimeError('Index count differs from corpus')
    finally:
        with_client.close()
    manifest = {'embedding_model': EMBED, 'corpus_sha256': sha256(corpus), 'dimension': dim, 'count': count}
    write_json(path / 'ready.json', manifest)
    return manifest


class PairModel:
    def __init__(self, name, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=False).to(device).eval()

    def logits(self, pairs):
        output = []
        for start in range(0, len(pairs), 8):
            part = pairs[start:start + 8]
            encoded = self.tokenizer([p[0] for p in part], [p[1] for p in part], padding=True, truncation=True, max_length=256, return_tensors='pt')
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with self.torch.inference_mode():
                output.extend(self.model(**encoded).logits.cpu().tolist())
        return output

    def nli(self, pairs):
        import math
        labels = {int(i): str(v).lower() for i, v in self.model.config.id2label.items()}
        if set(labels.values()) != {'entailment', 'contradiction', 'neutral'}:
            raise RuntimeError(f'Unexpected NLI labels: {labels}')
        result = []
        for row in self.logits(pairs):
            exp = [math.exp(v - max(row)) for v in row]
            result.append({labels[i]: v / sum(exp) for i, v in enumerate(exp)})
        return result


class Engine:
    def __init__(self, corpus=DEFAULT_CORPUS, path=DEFAULT_INDEX, device='cpu'):
        from qdrant_client import QdrantClient
        path = Path(path)
        meta = json.loads((path / 'ready.json').read_text())
        if meta['corpus_sha256'] != sha256(corpus) or meta['embedding_model'] != EMBED:
            raise ValueError('Index is stale; rebuild using a new path')
        docs = list(read_jsonl(corpus))
        self.docs = {d['id']: d for d in docs}
        self.bm25 = BM25(docs)
        self.embed = embedder(device)
        self.reranker = PairModel(RERANK, device)
        self.verifier = PairModel(NLI, device)
        self.db = QdrantClient(path=str(path))
        try:
            if self.db.count(COLLECTION, exact=True).count != len(self.docs):
                raise ValueError('Index count mismatch')
        except Exception:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def investigate(self, claim, k=5, candidates=20, threshold=.8):
        claim = clean_claim(claim)
        if not 1 <= k <= candidates <= 100:
            raise ValueError('Require 1 <= k <= candidates <= 100')
        lexical = self.bm25.search(claim, candidates)
        vec = self.embed.encode([PREFIX + claim], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        points = self.db.query_points(COLLECTION, query=vec, limit=candidates, with_payload=True).points
        dense = [p.payload['evidence_id'] for p in points]
        hybrid = rrf(lexical, dense)[:candidates]
        logits = self.reranker.logits([(claim, doc_text(self.docs[x])) for x in hybrid])
        scores = {key: row[0] for key, row in zip(hybrid, logits)}
        reranked = sorted(hybrid, key=lambda x: (-scores[x], x))[:k]
        # NLI order matters: evidence premise, claim hypothesis. Titles are context.
        probabilities = self.verifier.nli([(doc_text(self.docs[x]), claim) for x in reranked])
        evidence = [dict(self.docs[x], reranker_score=scores[x], nli=p) for x, p in zip(reranked, probabilities)]
        label, reason, cited = decide(evidence, threshold)
        return {'claim': claim, 'label': label, 'reason': reason, 'cited_evidence_ids': cited,
                'evidence': evidence, 'rankings': {'bm25': lexical, 'dense': dense, 'hybrid': hybrid, 'reranked': reranked},
                'threshold': threshold, 'models': {'embedding': EMBED, 'reranker': RERANK, 'nli': NLI},
                'limitations': ['Limited offline June 2017 Wikipedia corpus', 'Uncalibrated NLI scores; single-sentence heuristic', 'Not a live or definitive fact check']}
