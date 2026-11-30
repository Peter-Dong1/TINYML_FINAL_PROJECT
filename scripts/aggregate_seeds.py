"""Summarise the multi-seed heads (slurm/seeds.sbatch): mean ± std over seeds, and paired bootstrap CIs.

Inputs, for every run <r> and seed <s> found:
  results/eval_head_<r>_s<s>_val.json                 summary written by scripts/evaluate.py
  outputs/eval/head_<r>_s<s>_val_per_pair.jsonl       per-pair rows (gitignored; needed for the extra
                                                       metrics and the bootstrap, optional otherwise)

Per run (mean ± std over seeds):
  e2e        mask mIoU on positives, 0 when the head abstains          (the README headline number)
  cond       mask mIoU on positives from the predicted box, ignoring presence
             = e2e of a head that never abstains. If cond > e2e, the presence head lowers e2e.
  box, small, m+l, P, R                                                 as in evaluate.py
  AUROC      presence probability, positives vs negatives (threshold-free)
  gated      mean over ALL pairs: positives score their e2e IoU, negatives score 1 if the head
             abstains and 0 on a false alarm. Unlike e2e, saying "present" everywhere is penalised.
             The never-abstain baseline scores mean(cond on positives) * n_pos / n_all.

Paired bootstrap (needs per-pair rows): for each comparison A - B, the per-pair metric is averaged over
the seeds both runs have, then the val pairs are resampled with replacement (--boot times). Reports the
mean difference, its 95 % CI, and the per-seed differences. The CI covers test-set sampling given these
seeds; the per-seed spread shows training noise.

Usage:
    python scripts/aggregate_seeds.py                       # table + bootstrap, prints markdown
    python scripts/aggregate_seeds.py --out results/seeds_summary.json
Pure standard library, so it also runs outside the conda env.
"""

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNS = ["human", "sam3", "human_matched_sam3", "groundingdino", "human_matched_gdino"]
LABELS = {
    "human": "Human boxes, all pairs",
    "sam3": "SAM 3 boxes (distilled)",
    "human_matched_sam3": "Human boxes, pairs SAM 3 kept",
    "groundingdino": "Grounding DINO boxes (distilled)",
    "human_matched_gdino": "Human boxes, pairs G-DINO kept",
}
# (A, B): report A - B
COMPARISONS = [
    ("sam3", "human_matched_sam3"),
    ("groundingdino", "human_matched_gdino"),
    ("sam3", "human"),
    ("sam3", "groundingdino"),
]
BOOT_METRICS = ["e2e", "gated"]


def auroc(scores_pos, scores_neg):
    """Probability that a random positive outscores a random negative (ties count 1/2)."""
    if not scores_pos or not scores_neg:
        return None
    allv = sorted([(s, 1) for s in scores_pos] + [(s, 0) for s in scores_neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(scores_pos), len(scores_neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_pair_scores(rows):
    """pair_id -> {'e2e': .., 'gated': ..}. e2e only exists for positives."""
    out = {}
    for r in rows:
        if r["label"] == 1:
            out[r["pair_id"]] = {"e2e": r["e2e_iou"], "gated": r["e2e_iou"], "pos": True}
        else:
            out[r["pair_id"]] = {"gated": 0.0 if r["present"] else 1.0, "pos": False}
    return out


def extra_metrics(rows):
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    gated = [r["e2e_iou"] for r in pos] + [0.0 if r["present"] else 1.0 for r in neg]
    return {
        "auroc": auroc([r["prob"] for r in pos], [r["prob"] for r in neg]),
        "gated": statistics.mean(gated),
        "gated_never_abstain": statistics.mean([r["cond_iou"] for r in pos] + [0.0] * len(neg)),
    }


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(m, s):
    if m is None:
        return "–"
    return f"{m:.3f} ± {s:.3f}" if s else f"{m:.3f}"


def load(results, per_pair_dir):
    """run -> seed -> {'summary': dict, 'rows': list | None}"""
    found = defaultdict(dict)
    pat = re.compile(r"eval_head_(.+)_s(\d+)_val\.json$")
    for f in sorted(results.glob("eval_head_*_s*_val.json")):
        m = pat.search(f.name)
        if not m:
            continue
        run, seed = m.group(1), int(m.group(2))
        pp = per_pair_dir / f"head_{run}_s{seed}_val_per_pair.jsonl"
        rows = [json.loads(line) for line in pp.open()] if pp.exists() else None
        found[run][seed] = {"summary": json.loads(f.read_text()), "rows": rows}
    return found


def summarise(found):
    table = {}
    for run in [r for r in RUNS if r in found] + sorted(set(found) - set(RUNS)):
        seeds = found[run]
        cols = defaultdict(list)
        for s, d in sorted(seeds.items()):
            sm = d["summary"]
            cols["e2e"].append(sm["positives"]["e2e_mIoU"])
            cols["cond"].append(sm["positives"]["cond_mIoU"])
            cols["box"].append(sm["positives"]["box_mIoU"])
            cols["small"].append(sm["by_size"]["small"]["e2e_mIoU"])
            cols["m+l"].append(sm["by_size"]["medium+large"]["e2e_mIoU"])
            cols["P"].append(sm["presence"]["precision"])
            cols["R"].append(sm["presence"]["recall"])
            if d["rows"] is not None:
                ex = extra_metrics(d["rows"])
                cols["AUROC"].append(ex["auroc"])
                cols["gated"].append(ex["gated"])
                cols["gated_never_abstain"].append(ex["gated_never_abstain"])
        table[run] = {"seeds": sorted(seeds), "n_per_pair": sum(d["rows"] is not None for d in seeds.values()),
                      **{k: dict(zip(("mean", "std"), mean_std(v))) for k, v in cols.items()}}
    return table


def bootstrap(found, a, b, n_boot, rng):
    common = sorted(s for s in found.get(a, {}) if s in found.get(b, {})
                    and found[a][s]["rows"] is not None and found[b][s]["rows"] is not None)
    if not common:
        return None
    sa = [per_pair_scores(found[a][s]["rows"]) for s in common]
    sb = [per_pair_scores(found[b][s]["rows"]) for s in common]
    out = {"seeds": common}
    for metric in BOOT_METRICS:
        ids = sorted(k for k, v in sa[0].items() if metric in v)
        if any(set(k for k, v in x.items() if metric in v) != set(ids) for x in sa + sb):
            raise SystemExit(f"{a} vs {b}: per-pair files cover different pairs; rerun evaluate.py")
        diff = [statistics.mean(x[k][metric] for x in sa) - statistics.mean(x[k][metric] for x in sb) for k in ids]
        per_seed = [statistics.mean(x[k][metric] for k in ids) - statistics.mean(y[k][metric] for k in ids)
                    for x, y in zip(sa, sb)]
        n = len(diff)
        boots = sorted(statistics.fmean(diff[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
        out[metric] = {"n_pairs": n, "diff": statistics.mean(diff),
                       "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
                       "per_seed_diff": per_seed}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--per-pair", type=Path, default=ROOT / "outputs" / "eval")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="also write the numbers as JSON")
    args = ap.parse_args()

    found = load(args.results, args.per_pair)
    if not found:
        raise SystemExit(f"no results/eval_head_<run>_s<seed>_val.json in {args.results}")
    table = summarise(found)

    cols = ["e2e", "cond", "box", "small", "m+l", "P", "R", "AUROC", "gated"]
    print("## Heads, val (mean ± std over seeds)\n")
    print("| head | seeds | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for run, t in table.items():
        cells = [fmt(t[c]["mean"], t[c]["std"]) if c in t else "–" for c in cols]
        print(f"| {LABELS.get(run, run)} | {','.join(map(str, t['seeds']))} | " + " | ".join(cells) + " |")
    print("\ncond = e2e of the same head if it never abstained. gated counts false alarms on negatives "
          "(never-abstain baseline: " + ", ".join(
              f"{r} {t['gated_never_abstain']['mean']:.3f}" for r, t in table.items() if "gated_never_abstain" in t) + ").")
    missing = [r for r, t in table.items() if t["n_per_pair"] < len(t["seeds"])]
    if missing:
        print(f"\nNo per-pair files for some seeds of: {', '.join(missing)} (AUROC / gated / bootstrap use only seeds that have them).")

    rng = random.Random(args.seed)
    boot = {}
    print(f"\n## Paired differences, A − B (bootstrap over val pairs, {args.boot} resamples)\n")
    print("| A − B | seeds | metric | diff | 95 % CI | per-seed diffs |")
    print("|---|---|---|---|---|---|")
    for a, b in COMPARISONS:
        r = bootstrap(found, a, b, args.boot, rng)
        if r is None:
            continue
        boot[f"{a} - {b}"] = r
        for metric in BOOT_METRICS:
            m = r[metric]
            print(f"| {a} − {b} | {','.join(map(str, r['seeds']))} | {metric} | {m['diff']:+.3f} | "
                  f"[{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}] | "
                  + ", ".join(f"{x:+.3f}" for x in m["per_seed_diff"]) + " |")

    if args.out:
        args.out.write_text(json.dumps({"table": table, "bootstrap": boot}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
