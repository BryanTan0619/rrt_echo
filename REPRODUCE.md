# BindScope v1.6 reproducibility

The code integrates the study from commit `8e95f97` with the default Full builder in
`0a40ecb`. The predictions and pair labels are unchanged from the study. All commands
below run from the repository root with Python 3.10 or later.

## Offline checks and tables

The following commands use the standard library, without a GPU or external requests.
Choose a fresh output directory for each audit.

```bash
python -m unittest discover -s tests -v
python scripts/audit_pairs.py --dataset data/bindscope.jsonl --out runs/audit results/predictions
python scripts/evaluate.py results/predictions --reference full --bootstrap 10000 --latex
python scripts/evaluate.py results/predictions --subset complementary
```

The benchmark has 3,070 questions in 1,535 pairs across 77 videos. Every archived file
contains 3,010 rows across 76 videos. All variants lack the same 60 questions from
`HTTkuzYnN6c`. Ten additional answers across four variants are invalid. The historical
scorer counts missing or invalid predictions as wrong. For Full this gives 792 both
correct, 515 exactly one correct and 228 neither correct. QAcc is 68.4%, PairAcc 51.6%
and BIR 39.4%. These scores replay stored predictions. A new online run may differ.

For pair counts C (both correct), S (one correct) and N (total), QAcc = (2C+S)/(2N),
PairAcc = C/N and BIR = S/(C+S). Pool counts across categories before dividing.
BIR is undefined when no question is correct.

The audit writes coverage.csv, issues.csv, scores.csv, common_units.txt and manifest.json.
Scores include R0 through R7 and Overall for three populations.

- **fixed** uses all benchmark pairs and treats missing or invalid answers as wrong.
- **valid** uses each variant's own fully answered pairs (1,505 for Full).
- **common** uses pairs with valid answers in every supplied file (1,495 for these 12).

For new full-coverage runs add `--require-complete` to the audit. It will exit with code
2 after writing reports if any issues remain. Resolve duplicates or unknown IDs before
using the historical scorer. Include only the variants in the planned comparison family
when calculating Holm-adjusted p-values. The bootstrap resamples videos with seed 0.
The complementary, paraphrase and tf_minimal splits cover 1,396 binding pairs. The
139 R0 presence pairs are included in the overall benchmark.

## Rebuild from cached observations

```bash
python scripts/check_cache.py --dataset data/bindscope.jsonl --source data/example --mode example --out example-cache.csv
python scripts/build_memory.py --observations data/example --out memory/default
python scripts/build_memory.py --observations data/example --out memory/study --all-variants
python scripts/build_memory.py --observations data/example --out memory/subset --variants full binary flat
```

Without variant flags the output remains `<out>/<video>/hypergraph.json`. Either
variant flag adds a directory level, `<out>/<variant>/<video>/hypergraph.json`.
The sample A4he6ddvxLI has 14 questions and 7 pairs. Its Full graph has 56 facts
and 5 event hyperedges.

| Variants | Representation |
|---|---|
| full, full_30s, no_temporal | ECHO with original, 30-second or removed explicit time |
| no_identity, no_identity_no_temporal | Remove same-identity proposals, with or without explicit time |
| binary, binary_30s, binary_untimed | Pairwise links with three time settings |
| triple, triple_untimed | Merged triples with or without time in the text |
| flat, flat_untimed | Template passages with or without time |

Binary splits events into pairwise links. It is not an information-equivalent event-node
graph. Triple and flat encode speech in text passages. Their structured speech fields
are empty, and the video card may indicate no speech. Time in text may be unavailable
to structured time filters. The builder writes only the graph. Window metadata used
by the reader requires separate side files. The optional NumPy diagnostic
`python scripts/probe_reader.py memory/study` inspects this example without embeddings.

Only one input bundle is included. For a full rerun supply your own matching
`<video_id>/observations.json` bundles with schema `echo.common_rrt.v1`. Use
`--mode archive76` or `--mode complete77` with check_cache.py to inventory them.
The study excludes inputs that require the separate binding_admission adapter.

## New QA runs

Follow the README for dependencies, credentials and local embedding files.
Use separate output directories and record actual model and input hashes with
[the manifest template](configs/run_manifest.example.json). The following commands
send requests to the configured provider. Use an authorized endpoint.

```bash
python -m agent.run_agent --memory memory/study/full --videos A4he6ddvxLI \
  --out runs/full --model deepseek-v4-flash --max-steps 40 --workers 1 \
  --extra-body '{"thinking":{"type":"disabled"}}'
python -m agent.run_agent --arm blind --videos A4he6ddvxLI --out runs/blind \
  --model deepseek-v4-flash --workers 1 --extra-body '{"thinking":{"type":"disabled"}}'
python scripts/evaluate.py runs/full/predictions.jsonl runs/blind/predictions.jsonl --videos A4he6ddvxLI
```

The blind control receives the question and options only. Pass explicit video IDs or
use the same memory root for selection. Without a video filter, the scorer uses the
whole benchmark. On resume existing question files are reused, including failures.
Inspect the errors before rerunning. Start a fresh directory when inputs change in
place. Never publish raw agent traces or credentials.
