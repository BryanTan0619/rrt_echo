#!/usr/bin/env python3
"""Inventory a private observation directory, without printing its contents or copying raw data."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from audit_pairs import read_questions, digest, QA_HASH

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--dataset", type=Path, required=True)
ap.add_argument("--source", type=Path, required=True)
ap.add_argument("--filename", choices=["observations.json","common_rrt.json"], default="observations.json")
ap.add_argument("--mode", choices=["example","archive76","complete77"], required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
if digest(a.dataset) != QA_HASH or not a.source.is_dir():
    raise SystemExit("Check release hash and source directory")
qs, units = read_questions(a.dataset)
vids = Counter(q["video_id"] for q in qs.values())
expected = {"example":{"A4he6ddvxLI"}, "archive76":set(vids)-{"HTTkuzYnN6c"}, "complete77":set(vids)}[a.mode]
found = {p.parent.name for p in a.source.glob("*/"+a.filename)}
failed = False
with a.out.open("x", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["video_id","questions","status","sha256","observations","journal","utterances","audio_artifact_id"])
    for v in sorted(set(vids)|found):
        if v not in expected and v not in found:
            w.writerow([v, vids[v], "excluded_by_mode","","","","",""])
            continue
        p = a.source/v/a.filename
        if not p.is_file() or v not in expected:
            failed = True
            w.writerow([v, vids[v], "missing" if not p.is_file() else "unexpected","","","","",""])
            continue
        try:
            b = json.loads(p.read_bytes())
            am = b["audio_memory"]
            if (b["video_id"] != v or b["schema"] != "echo.common_rrt.v1" or
                    not b["observations"] or not isinstance(b["observations"], list) or
                    not isinstance(b["identity_journal"], list) or "text_revisions" not in b or
                    not isinstance(am["utterances"], list) or am.get("source_video_id",v) != v):
                raise ValueError("schema or video mismatch")
            status = "review_binding_admission" if b.get("binding_admission") else "present"
            failed |= status != "present"
            w.writerow([v, vids[v], status, digest(p), len(b["observations"]),len(b["identity_journal"]),
                        len(am["utterances"]),am.get("artifact_id","")])
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            failed = True
            w.writerow([v, vids[v], "invalid_"+type(e).__name__,digest(p),"","","",""])
print(a.mode, "expected",len(expected),"found",len(found),"review required" if failed else "inventory OK")
raise SystemExit(2 if failed else 0)
