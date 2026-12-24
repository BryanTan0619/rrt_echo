#!/usr/bin/env python3
"""Build the ECHO memory from cached observations.

    python scripts/build_memory.py --observations data/example --out memory

Reads <observations>/<video_id>/observations.json and writes <out>/<video_id>/hypergraph.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from echo import build_memory  # noqa: E402
from echo.variants import VARIANTS, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observations', default=str(ROOT / 'data/example'))
    ap.add_argument('--out', default=str(ROOT / 'memory'))
    ap.add_argument('--videos', nargs='*', help='default: every folder under --observations')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--variants', nargs='+', choices=VARIANTS,
                       help='write <out>/<variant>/<video_id>/hypergraph.json')
    group.add_argument('--all-variants', action='store_true', help='build all 12 variants')
    a = ap.parse_args()
    variants = VARIANTS if a.all_variants else a.variants
    src = Path(a.observations)
    videos = a.videos or sorted(p.name for p in src.iterdir() if (p / 'observations.json').exists())
    if not videos:
        ap.error('No observation bundles found')
    for v in videos:
        bundle = json.loads((src / v / 'observations.json').read_text())
        if bundle['video_id'] != v:
            raise ValueError(f'Observation ID does not match directory {v}')
        memories = build(bundle, variants) if variants else {'': build_memory(bundle)}
        for name, graph in memories.items():
            d = Path(a.out) / name / v
            d.mkdir(parents=True, exist_ok=True)
            (d / 'hypergraph.json').write_text(json.dumps(graph))
            print(v, name or 'full', 'facts', len(graph['facts']),
                  'hyperedges', len(graph['event_hyperedges']), flush=True)


if __name__ == '__main__':
    main()
