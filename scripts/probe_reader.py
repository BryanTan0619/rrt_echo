#!/usr/bin/env python3
"""Optional offline diagnostic. Requires numpy."""
import argparse
import csv
from pathlib import Path
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("memory", type=Path, help="output directory of build_memory.py --all-variants")
d=p.parse_args().memory.resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.memory import Memory

w=csv.writer(sys.stdout,lineterminator="\n")
w.writerow(["variant","reader_records","windows","structured_speech","duration_from_records","coobs_keys","first_event","closure_size"])
for a in sorted(d.iterdir()):
    if not (a/"A4he6ddvxLI/hypergraph.json").is_file():
        continue
    m=Memory(a/"A4he6ddvxLI",d/"cache",embed=False)
    k=next((k for k,v in m.facts.items() if v["kind"]=="event" and k in m.coobs),None)
    extra=m.expand_fact(k,"author_closure") if k else []
    w.writerow([a.name,len(m.facts),len(m.win_span),m.has_speech,m.duration,len(m.coobs),k,len(extra)])
    if a.name=="full" and k:
        print(m.search(ids=[k], view="closure"), file=sys.stderr)
        print(m.get_window(1), file=sys.stderr)
