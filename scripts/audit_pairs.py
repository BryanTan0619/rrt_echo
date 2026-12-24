#!/usr/bin/env python3
"""No network or external packages. Audit BindScope v1.6 and independent answers."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

QA_HASH = "41d0b004bc5320ecda50629c4ac0d40f3052313d66c060e1c57b1449b6c453e4"
TYPES = [f"R{i}" for i in range(8)]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                yield i, json.loads(line)

def read_questions(path):
    qs, units = {}, defaultdict(list)
    for i, q in rows(path):
        k = q["question_id"]
        if not k or k in qs or q["binding_type"] not in TYPES or str(q["answer"]) not in q["options"]:
            raise ValueError(f"{path}:{i}: invalid/duplicate question {k}")
        qs[k] = q
        units[q["unit_id"]].append(k)
    for u, keys in units.items():
        if (not u or len(keys) != 2 or {qs[k]["pair_index"] for k in keys} != {1, 2}
                or len({(qs[k]["video_id"], qs[k]["binding_type"]) for k in keys}) != 1):
            raise ValueError(f"inconsistent pair {u}")
    if not units:
        raise ValueError("empty question file")
    return qs, units

def load_preds(p, qs):
    answers, bad = {}, {}
    for i, row in rows(p):
        k = row["question_id"]
        if k not in qs or k in answers:
            raise ValueError(f"{p}:{i}: unknown or duplicated question {k}")
        if "gold" in row and str(row["gold"]) != str(qs[k]["answer"]):
            raise ValueError(f"{p}:{i}: gold mismatch {k}")
        a = str(row.get("answer"))
        answers[k] = a
        if row.get("error"):
            bad[k] = "error"
        elif a not in qs[k]["options"]:
            bad[k] = "invalid"
    for k in qs.keys() - answers.keys():
        bad[k] = "missing"
    return answers, bad

def score(counts):
    c, s, w = (counts[i] for i in (2,1,0))
    n = c + s + w
    pct = lambda a,b: round(100*a/b, 6) if b else "NA"
    return dict(pairs=n, both=c, one=s, neither=w, bir_den=c+s,
                QAcc=pct(2*c+s,2*n), PairAcc=pct(c,n), BIR=pct(s,c+s))

def save(path, fields, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(records)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--allow-other-dataset", action="store_true", help="Explicitly allow e.g. a 7-pair smoke set")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-complete", action="store_true", help="Exit 2 after writing if any answers are missing or invalid")
    ap.add_argument("predictions", type=Path, nargs="+", help="files, or directories of <variant>.jsonl")
    args = ap.parse_args()
    sha = digest(args.dataset)
    if sha != QA_HASH and not args.allow_other_dataset:
        raise ValueError("Unexpected dataset hash. Use the pinned release or explicitly opt into a different set.")
    qs, units = read_questions(args.dataset)
    paths = {}
    for item in args.predictions:
        files = sorted(item.glob("*.jsonl")) if item.is_dir() else [item]
        if not files:
            raise ValueError(f"No predictions in {item}")
        for p in files:
            name = p.resolve().parent.name if p.name == "predictions.jsonl" else p.stem
            if name in paths:
                raise ValueError(f"Duplicate variant name {name}")
            paths[name] = p
    valid, issues, coverage, scores = {}, [], [], []
    for name, p in paths.items():
        ans, bad = load_preds(p, qs)
        valid[name] = {k: a == str(qs[k]["answer"]) for k, a in ans.items() if k not in bad}
        b = Counter(bad.values())
        coverage.append(dict(variant=name, predictions_sha256=digest(p), rows=len(ans),
            videos_seen=len({qs[k]["video_id"] for k in ans}), valid_questions=len(valid[name]),
            missing=b["missing"], invalid=b["invalid"], errors=b["error"],
            complete_pairs=sum(all(k in valid[name] for k in pair) for pair in units.values())))
        for k in sorted(bad):
            q = qs[k]
            issues.append(dict(variant=name, status=bad[k], video_id=q["video_id"],
                               binding_type=q["binding_type"], unit_id=q["unit_id"], question_id=k))
    common = {u for u, pair in units.items() if all(k in v for v in valid.values() for k in pair)}
    for name, v in valid.items():
        for scope, selected in (("fixed", set(units)),
                                ("valid", {u for u,pair in units.items() if all(k in v for k in pair)}),
                                ("common", common)):
            by_type = defaultdict(Counter)
            for u in selected:
                pair = units[u]
                c = sum(v.get(k, False) for k in pair)
                by_type[qs[pair[0]]["binding_type"]][c] += 1
                by_type["Overall"][c] += 1
            for t in ["Overall"] + TYPES:
                scores.append(dict(variant=name, scope=scope, binding_type=t, **score(by_type[t])))
    d = args.out
    d.mkdir(parents=True, exist_ok=False)
    save(d/"coverage.csv", coverage[0], coverage)
    save(d/"scores.csv", scores[0], scores)
    save(d/"issues.csv", ["variant","status","video_id","binding_type","unit_id","question_id"], issues)
    with (d/"common_units.txt").open("x") as f:
        for u in sorted(common):
            print(u, file=f)
    info = dict(dataset_sha256=sha, questions=len(qs), units=len(units), videos=len({q["video_id"] for q in qs.values()}),
                common_units=len(common), by_type=dict(sorted(Counter(q["binding_type"] for q in qs.values()).items())),
                scorer_sha256=digest(Path(__file__)), python=sys.version.split()[0])
    (d/"manifest.json").write_text(json.dumps(info, indent=2)+"\n")
    print(f"{len(qs)} questions, {len(units)} units, {len(common)} valid in every file, {len(issues)} issues")
    for r in scores:
        if r["scope"] == "fixed" and r["binding_type"] == "Overall":
            print(r["variant"], *(f'{m}={r[m]}' for m in ["QAcc","PairAcc","BIR"]))
    if issues and args.require_complete:
        sys.exit(2)

if __name__ == "__main__":
    main()
