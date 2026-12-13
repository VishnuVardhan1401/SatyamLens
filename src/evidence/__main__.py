import argparse
import json
from .engine import Engine, index, DEFAULT_CORPUS, DEFAULT_INDEX


def main():
    p = argparse.ArgumentParser(description='SATYAMLENS evidence retrieval')
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('index', 'verify'):
        q = sub.add_parser(name)
        q.add_argument('--corpus', default=DEFAULT_CORPUS)
        q.add_argument('--index', default=DEFAULT_INDEX)
        q.add_argument('--device', default='cpu', choices=['cpu','mps','cuda'])
        if name == 'index':
            q.add_argument('--batch', type=int, default=32)
        else:
            q.add_argument('--claim', required=True)
            q.add_argument('--k', type=int, default=5)
            q.add_argument('--candidates', type=int, default=20)
            q.add_argument('--threshold', type=float, default=.8)
    a = p.parse_args()
    if a.command == 'index':
        result = index(a.corpus, a.index, a.device, a.batch)
    else:
        with Engine(a.corpus, a.index, a.device) as e:
            result = e.investigate(a.claim, a.k, a.candidates, a.threshold)
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
