"""Print reproduced vs reported numbers after `bash reproduce.sh`.

Reported = the committed results, copied to outputs/reference_results/ by `reproduce.sh snapshot`
(L40S, 3 seeds). Reproduced = what this machine just wrote to experiments/01_grounding_head/results/.

  ✓  deterministic number, matches to 0.005
  ~  trained head, inside the seed spread (max of 3 std over our 3 seeds and 0.03)
  ✗  outside that range
  –  not run yet

    python scripts/compare_results.py [--run repro_sam3]
"""

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "experiments" / "01_grounding_head" / "results"
REF = ROOT / "outputs" / "reference_results"


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="repro_sam3")
    args = ap.parse_args()
    if not REF.exists():
        raise SystemExit("outputs/reference_results/ missing: run `bash reproduce.sh snapshot` before any GPU stage")

    rows = []

    def exact(label, fname, *keys, tol=0.005):
        # a file not rewritten since the snapshot was not rerun here: show "–" rather than a fake match
        rerun = (NEW / fname).exists() and (NEW / fname).stat().st_mtime > (REF / fname).stat().st_mtime
        ref, new = get(load(REF / fname), *keys), get(load(NEW / fname), *keys) if rerun else None
        rows.append((label, ref, new, "–" if new is None or ref is None else ("✓" if abs(new - ref) <= tol else "✗")))

    def seeded(label, ref_head, run, metric_path, seed_key):
        seeds = load(REF / "seed_summary.json") or {}
        mean = get(seeds, ref_head, "mean", seed_key)
        std = get(seeds, ref_head, "std", seed_key)
        new = get(load(NEW / f"eval_head_{run}_val.json"), *metric_path)
        if new is None or mean is None:
            rows.append((label, mean, new, "–", std))
            return
        tol = max(3 * std, 0.03)
        rows.append((label, mean, new, "~" if abs(new - mean) <= tol else "✗", std))

    exact("Upper bound: human box -> EViT-SAM L0, mIoU", "sanity_gt_box_val.json", "mIoU")
    exact("Upper bound, small objects", "sanity_gt_box_val.json", "mIoU_small")
    exact("Teacher threshold chosen on dev: SAM 3", "teacher_sam3_dev.json", "chosen_threshold", tol=1e-9)
    exact("Teacher threshold chosen on dev: Grounding DINO", "teacher_groundingdino_dev.json", "chosen_threshold", tol=1e-9)
    exact("Grounding DINO -> EViT-SAM L0, e2e mIoU", "eval_teacher_groundingdino_val.json", "positives", "e2e_mIoU")
    exact("SAM 3 box -> EViT-SAM L0, e2e mIoU", "eval_teacher_sam3_val.json", "positives", "e2e_mIoU")
    exact("SAM 3, its own masks, e2e mIoU", "eval_teacher_sam3_val.json", "teacher_native_masks", "e2e_mIoU")
    seeded(f"Ours ({args.run}, SAM 3 boxes), e2e mIoU", "sam3", args.run, ("positives", "e2e_mIoU"), "e2e_mIoU")
    seeded("  small objects", "sam3", args.run, ("by_size", "small", "e2e_mIoU"), "small_e2e_mIoU")
    seeded("  medium + large", "sam3", args.run, ("by_size", "medium+large", "e2e_mIoU"), "medium_large_e2e_mIoU")
    seeded("  box mIoU", "sam3", args.run, ("positives", "box_mIoU"), "box_mIoU")
    seeded("  presence F1", "sam3", args.run, ("presence", "f1"), "presence_f1")
    if (NEW / f"eval_head_{args.run}_human_val.json").exists():
        seeded(f"Ours ({args.run}_human, human boxes), e2e mIoU", "human", f"{args.run}_human",
               ("positives", "e2e_mIoU"), "e2e_mIoU")

    fmt = lambda v: "–" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    w = max(len(r[0]) for r in rows) + 2
    print(f"{'metric (COCO val2017, 5 classes)':<{w}}{'reported':>18}{'reproduced':>12}   ")
    print("-" * (w + 34))
    for r in rows:
        rep = fmt(r[1]) + (f" ± {r[4]:.3f}" if len(r) > 4 and r[4] is not None else "")
        print(f"{r[0]:<{w}}{rep:>18}{fmt(r[2]):>12}   {r[3]}")
    print("\n✓ deterministic, matches to 0.005   ~ trained head, within seed spread   ✗ off   – not run")
    print("Reported head numbers are the mean ± std over 3 seeds on an L40S; a single run on another GPU")
    print("is expected to land within a few hundredths, not exactly.")

    bench = sorted(glob.glob(str(NEW / "benchmark_*_repro_*.json")))
    ref_b = load(REF / "benchmark_cuda.json")
    if bench:
        print("\nLatency, batch 1, fp32, median ms per (image, category) -> mask:")
        for b in bench:
            d = json.loads(Path(b).read_text())
            gpu = d.get("gpu", d.get("device"))
            for name, s in d["systems"].items():
                r = get(ref_b, "systems", name, "median_ms")
                print(f"  {name:<34} {s['median_ms']:>7.1f} ms on {gpu}   (reported {r} ms on {ref_b.get('gpu')})")
        print("  Latency depends on the GPU: compare the ratio between systems, not the raw numbers.")


if __name__ == "__main__":
    main()
