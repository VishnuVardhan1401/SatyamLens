"""Build a small reproducible corpus without using dev/test evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from .core import read_jsonl, parse_page, sha256, write_json


def build(train, archive, output, pages=1000, background=100, seed=42):
    if pages < 1 or background < 0:
        raise ValueError('pages must be positive and background non-negative')
    train_pages = set()
    for row in read_jsonl(train):
        for group in row.get('evidence', []):
            for e in group:
                if len(e) >= 4 and isinstance(e[2], str):
                    train_pages.add(e[2])
    selected = set(sorted(train_pages, key=lambda p: hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest())[:pages])
    if not selected:
        raise ValueError('No training evidence page IDs found; use original FEVER JSONL')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.tmp')
    seen, matched, bg, count = set(), set(), set(), 0
    with ZipFile(archive) as z, temp.open('w', encoding='utf-8') as out:
        members = sorted(n for n in z.namelist() if n.endswith('.jsonl') and not n.startswith('__MACOSX/'))
        if not members:
            raise ValueError('No JSONL members in Wikipedia ZIP')
        for member in members:
            with z.open(member) as f:
                for line in f:
                    page = json.loads(line)
                    title = page['id']
                    if title in matched or title in bg:
                        continue
                    if title in selected:
                        matched.add(title)
                    elif title not in train_pages and len(bg) < background:
                        bg.add(title)
                    else:
                        continue
                    for doc in parse_page(page):
                        if doc['id'] not in seen:
                            seen.add(doc['id'])
                            out.write(json.dumps(doc, ensure_ascii=False) + '\n')
                            count += 1
            if matched == selected and len(bg) >= background:
                break
    if not count or not matched:
        temp.unlink(missing_ok=True)
        raise ValueError('No selected training pages/sentences found; check archive compatibility')
    temp.replace(output)
    manifest = {'selection': 'seeded hash order of training evidence pages plus first non-training background pages in sorted archive order',
                'seed': seed, 'train_sha256': sha256(train), 'wiki_zip_sha256': sha256(archive),
                'corpus_sha256': sha256(output), 'requested_train_pages': pages, 'selected_train_pages': len(selected),
                'matched_train_pages': len(matched), 'background_pages': len(bg), 'sentences': count,
                'snapshot': 'June 2017', 'evaluation_gold_used_for_selection': False}
    write_json(output.with_suffix('.manifest.json'), manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True)
    p.add_argument('--wiki', required=True)
    p.add_argument('--output', default='data/processed/evidence/corpus.jsonl')
    p.add_argument('--pages', type=int, default=1000)
    p.add_argument('--background', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    print(json.dumps(build(a.train, a.wiki, a.output, a.pages, a.background, a.seed), indent=2))

if __name__ == '__main__':
    main()
