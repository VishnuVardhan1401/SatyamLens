"""Reproducible labelled FEVER dev benchmark; no gold evidence in retrieval."""
import argparse
import json
import random
import statistics
import time
from collections import Counter
from .core import LABELS, evidence_groups, read_jsonl, retrieval_metrics, strict_hit, write_json, sha256
from .engine import Engine, DEFAULT_CORPUS, DEFAULT_INDEX


def sample_dev(train, dev, per_label, seed):
    if per_label < 1:
        raise ValueError('per-label must be positive')
    normalize = lambda s: ' '.join(s.casefold().split())
    train_text = {normalize(r['claim']) for r in read_jsonl(train)}
    train_ids = {r['id'] for r in read_jsonl(train)}
    buckets = {l: [] for l in LABELS}
    excluded = Counter()
    seen_text, seen_id = set(), set()
    for row in read_jsonl(dev):
        text = normalize(row['claim'])
        if row.get('label') not in LABELS:
            raise ValueError('Expected labelled FEVER development split')
        if row['id'] in train_ids or text in train_text:
            excluded['train_overlap'] += 1
        elif row['id'] in seen_id or text in seen_text:
            excluded['dev_duplicate'] += 1
        else:
            buckets[row['label']].append(row)
            seen_text.add(text)
            seen_id.add(row['id'])
    rng = random.Random(seed)
    if any(len(b) < per_label for b in buckets.values()):
        raise ValueError('Not enough unique dev claims for requested sample')
    sample = [r for label in LABELS for r in rng.sample(buckets[label], per_label)]
    rng.shuffle(sample)
    return sample, dict(excluded)


def evaluate(engine, rows, k=5, candidates=20, threshold=.8):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    metrics = {m: [] for m in ('bm25','dense','hybrid','reranked')}
    covered_metrics = {m: [] for m in metrics}
    gold_rows, any_gold, complete_gold = 0, 0, 0
    actual, predicted, details, durations = [], [], [], []
    strict = 0
    corpus = set(engine.docs)
    for row in rows:
        start = time.perf_counter()
        result = engine.investigate(row['claim'], k, candidates, threshold)
        durations.append(time.perf_counter() - start)
        groups = evidence_groups(row) if row['label'] != 'NOT ENOUGH INFO' else []
        covered = any(g <= corpus for g in groups)
        if groups:
            gold_rows += 1
            any_gold += bool(set().union(*groups) & corpus)
            complete_gold += covered
            for mode in metrics:
                m = retrieval_metrics(groups, result['rankings'][mode], k)
                metrics[mode].append(m)
                if covered:
                    covered_metrics[mode].append(m)
        actual.append(row['label'])
        predicted.append(result['label'])
        correct = strict_hit(row, result['label'], result['cited_evidence_ids'])
        strict += correct
        details.append({'id': row['id'], 'gold': row['label'], 'predicted': result['label'], 'complete_gold_group_in_corpus': covered if groups else None, 'rankings': result['rankings'], 'cited_evidence_ids': result['cited_evidence_ids'], 'strict_correct': correct})
    def summarize(m):
        return {name: {key: statistics.mean(x[key] for x in values) if values else None for key in ('recall','mrr','complete_group')} for name, values in m.items()}
    return {'claims': len(rows), 'label_counts': dict(Counter(actual)), 'k': k, 'candidates': candidates, 'threshold': threshold,
            'verifiable_with_gold': gold_rows, 'any_gold_in_corpus_rate': any_gold / gold_rows if gold_rows else None,
            'complete_gold_group_in_corpus_rate': complete_gold / gold_rows if gold_rows else None,
            'complete_gold_group_count': complete_gold, 'retrieval_all_verifiable': summarize(metrics),
            'retrieval_complete_group_covered_only': summarize(covered_metrics),
            'accuracy': accuracy_score(actual, predicted), 'macro_f1': f1_score(actual, predicted, labels=LABELS, average='macro', zero_division=0),
            'confusion_matrix_label_order': LABELS, 'confusion_matrix': confusion_matrix(actual, predicted, labels=LABELS).tolist(),
            'classification_report': classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0),
            'strict_evidence_and_label_accuracy': strict / len(rows), 'mean_inference_seconds': statistics.mean(durations),
            'prediction_counts': dict(Counter(predicted)), 'details': details,
            'note': 'Sampled development benchmark on restricted corpus; strict metric is local, not an official FEVER leaderboard score. No blind-test claim.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True)
    p.add_argument('--dev', required=True)
    p.add_argument('--corpus', default=DEFAULT_CORPUS)
    p.add_argument('--index', default=DEFAULT_INDEX)
    p.add_argument('--device', default='cpu')
    p.add_argument('--per-label', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--candidates', type=int, default=20)
    p.add_argument('--threshold', type=float, default=.8)
    p.add_argument('--output', default='reports/evidence/dev_results.json')
    a = p.parse_args()
    if sha256(a.train) == sha256(a.dev):
        raise ValueError('Train and dev must be different files')
    rows, excluded = sample_dev(a.train, a.dev, a.per_label, a.seed)
    with Engine(a.corpus, a.index, a.device) as e:
        report = evaluate(e, rows, a.k, a.candidates, a.threshold)
    report.update(seed=a.seed, excluded=excluded, train_sha256=sha256(a.train), dev_sha256=sha256(a.dev), corpus_sha256=sha256(a.corpus))
    write_json(a.output, report)
    print(json.dumps({k:v for k,v in report.items() if k != 'details'}, indent=2))

if __name__ == '__main__':
    main()
