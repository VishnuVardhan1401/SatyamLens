"""Dependency-free evidence, ranking, scoring and verdict utilities."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

LABELS = ('SUPPORTS', 'REFUTES', 'NOT ENOUGH INFO')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean_claim(claim):
    if not isinstance(claim, str):
        raise ValueError('Claim must be text')
    claim = ' '.join(claim.split())
    if not claim or len(claim) > 2000:
        raise ValueError('Claim must contain 1–2000 characters')
    return claim


def normalize_fever(text):
    for a, b in {'-LRB-':'(', '-RRB-':')', '-LSB-':'[', '-RSB-':']', '-LCB-':'{', '-RCB-':'}', '-COLON-':':'}.items():
        text = text.replace(a, b)
    return text


def evidence_id(page, sentence):
    return f'{page}#{sentence}'


def evidence_groups(row):
    groups = []
    for group in row.get('evidence', []):
        ids = {evidence_id(e[2], e[3]) for e in group if len(e) >= 4 and isinstance(e[2], str) and isinstance(e[3], int) and e[3] >= 0}
        if ids:
            groups.append(ids)
    return groups


def parse_page(page):
    title = page['id']
    for line in page.get('lines', '').split('\n'):
        fields = line.split('\t')
        if len(fields) < 2 or not fields[0].isdigit() or not fields[1].strip():
            continue
        sid = int(fields[0])
        yield {'id': evidence_id(title, sid), 'page_id': title,
               'title': normalize_fever(title).replace('_', ' '), 'sentence_id': sid,
               'text': normalize_fever(fields[1]).strip(),
               'url': 'https://en.wikipedia.org/wiki/' + quote(normalize_fever(title), safe=''),
               'snapshot': 'FEVER Wikipedia June 2017'}


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def doc_text(doc):
    return doc['title'] + ': ' + doc['text']


class BM25:
    """Inverted index with positive Robertson-style IDF (k1=1.5, b=.75)."""
    def __init__(self, docs, k1=1.5, b=.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = {}
        for doc in docs:
            terms = tokens(doc_text(doc))
            self.lengths[doc['id']] = len(terms)
            for term, count in Counter(terms).items():
                self.postings[term].append((doc['id'], count))
        self.avgdl = sum(self.lengths.values()) / max(1, len(self.lengths)) or 1

    def search(self, query, k=20):
        scores = defaultdict(float)
        n = len(self.lengths)
        for term in sorted(set(tokens(query))):
            hits = self.postings.get(term, [])
            idf = math.log1p((n - len(hits) + .5) / (len(hits) + .5))
            for key, tf in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[key] / self.avgdl)
                scores[key] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores, key=lambda x: (-scores[x], x))[:k]


def rrf(*rankings, constant=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for i, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (constant + i)
    return sorted(scores, key=lambda x: (-scores[x], x))


def decide(rows, threshold=.8):
    """Conservative single-sentence heuristic; conflicting signals abstain."""
    if not .5 < threshold <= 1:
        raise ValueError('threshold must be in (.5, 1]')
    support = [r for r in rows if r['nli']['entailment'] >= threshold]
    refute = [r for r in rows if r['nli']['contradiction'] >= threshold]
    if support and refute:
        return 'NOT ENOUGH INFO', 'Conflicting model signals', []
    if support:
        return 'SUPPORTS', 'Retrieved evidence entails claim according to NLI', [r['id'] for r in support]
    if refute:
        return 'REFUTES', 'Retrieved evidence contradicts claim according to NLI', [r['id'] for r in refute]
    return 'NOT ENOUGH INFO', 'No sufficiently strong evidence signal', []


def retrieval_metrics(groups, ranked, k):
    gold = set().union(*groups) if groups else set()
    if not gold:
        return None
    ranked = list(dict.fromkeys(ranked))[:k]
    found = set(ranked)
    return {'recall': len(gold & found) / len(gold),
            'mrr': next((1 / i for i, key in enumerate(ranked, 1) if key in gold), 0.),
            'complete_group': float(any(group <= found for group in groups))}


def strict_hit(row, label, cited):
    if row['label'] != label:
        return False
    return label == 'NOT ENOUGH INFO' or any(g <= set(cited) for g in evidence_groups(row))
