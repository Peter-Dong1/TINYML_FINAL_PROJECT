"""How good are SAM 3's distillation labels? Score them against COCO's human annotations (experiments/00_data/README.md).

Every pool image is a COCO train2017 image, so it has human annotations. For each label set
(data/distill/sam3_{set}.jsonl, on whatever ranks are labelled so far; the file is only READ, so this is
safe while the labeller is still appending) and each of the 5 categories:

  presence   COCO present = >= 1 non-crowd instance; (image, category) pairs with ONLY crowd instances
             are ignored. SAM 3 present = score >= --thr (0.5). Precision / recall / F1, AUROC of the score.
  boxes      on COCO single-instance positives (exactly 1 non-crowd instance, no crowd): IoU of SAM 3's
             top box (inst[0], whatever its score; IoU 0 if SAM 3 has no instance) with the COCO box, by
             COCO object size (area < 32^2 small, < 96^2 medium, else large): mean, median, % >= 0.5, % >= 0.75.
  singles    SAM 3 single-instance positives (top score >= thr, no other instance >= thr that is not a
             duplicate of the top one; duplicate = box IoU >= 0.8): how many there are (usable training
             positives) and how often COCO agrees (COCO single-instance and IoU(top, COCO box) >= 0.5).
  disagree   SAM 3 present but COCO absent: count, and which COCO category (any of the 80) best overlaps
             SAM 3's top box (IoU >= 0.5), e.g. a "wine glass" that SAM 3 calls a cup. COCO present but
             SAM 3 absent: by object size.

Outputs: results/label_quality_{set}.json per set, results/label_quality.md (one table built from every
results/label_quality_*.json present) and, with --fig-set, figures/label_quality_examples.png
(SAM 3 box red, COCO boxes green with their category names).

Usage:
    python experiments/00_data/scripts/label_quality.py --sets pool poolx [--fig-set pool]
"""

import argparse
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tgsam.data import box_iou  # noqa: E402
from tgsam.distill import CATS, DISTILL, load_images, paths, read_done  # noqa: E402
from tgsam.paths import CATEGORIES, RAW, image_path  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = Path(__file__).resolve().parents[1] / "figures"
SIZES = ("small", "medium", "large")
DUP_IOU = 0.8


def size_of(area):
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores, labels = np.asarray(scores, np.float64), np.asarray(labels, bool)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        ranks[st: st + c] = st + (c + 1) / 2.0
    r = np.empty(len(s)); r[order] = ranks
    return float((r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def prf(tp, fp, fn):
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(1e-9, p + r), 4),
            "tp": tp, "fp": fp, "fn": fn}


def iou_stats(v):
    v = np.asarray(v, np.float64)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "ge50": round(float((v >= 0.5).mean()), 4), "ge75": round(float((v >= 0.75).mean()), 4)}


def load_coco(zip_path):
    """image_id -> list of (category name, xyxy, area, iscrowd) for ALL 80 categories."""
    with zipfile.ZipFile(zip_path) as zf, zf.open("annotations/instances_train2017.json") as f:
        coco = json.load(f)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        anns[a["image_id"]].append((names[a["category_id"]], [x, y, x + w, y + h], a["area"], a["iscrowd"]))
    assert all(names[i] == c for c, i in CATEGORIES.items())
    return anns


def sam3_single(inst, thr):
    """True if the top instance is >= thr and no other non-duplicate instance is >= thr."""
    if not inst or inst[0][4] < thr:
        return False
    top = inst[0]
    return not any(i[4] >= thr and box_iou(i[:4], top[:4]) < DUP_IOU for i in inst[1:])


def evaluate(set_name, anns, thr):
    images = {im["rank"]: im for im in load_images(set_name)}
    jp, _ = paths("sam3", set_name)
    recs = read_done(jp, repair=False)          # read-only: the labeller may still be appending
    ranks = sorted(r for r in recs if r in images)
    print(f"{set_name}: {len(ranks)}/{len(images)} images labelled", flush=True)

    acc = {c: defaultdict(list) for c in CATS + ["all"]}
    cnt = {c: Counter() for c in CATS + ["all"]}
    fp_cat = {c: Counter() for c in CATS + ["all"]}
    examples = {"sam3_only": [], "low_iou": []}
    for r in ranks:
        im, rec = images[r], recs[r]
        assert rec["image_id"] == im["image_id"]
        a_all = anns.get(im["image_id"], [])
        for c in CATS:
            inst = rec["cats"][c]["inst"]
            score = rec["cats"][c]["score"]
            gt = [a for a in a_all if a[0] == c]
            nc = [a for a in gt if not a[3]]
            crowd = len(gt) - len(nc)
            for k in (c, "all"):
                A, C = acc[k], cnt[k]
                C["pairs"] += 1
                if not nc and crowd:
                    C["crowd_only_ignored"] += 1
                    continue
                present, pred = bool(nc), score >= thr
                A["score"].append(score); A["label"].append(present)
                C["tp"] += present and pred; C["fp"] += (not present) and pred; C["fn"] += present and not pred
                C["coco_pos"] += present; C["sam3_pos"] += pred
                if present and not pred:
                    C[f"fn_{size_of(max(a[2] for a in nc))}"] += 1
                single = sam3_single(inst, thr)
                C["sam3_single"] += single
                coco_single = len(nc) == 1 and crowd == 0
                if coco_single:
                    iou = box_iou(inst[0][:4], nc[0][1]) if inst else 0.0
                    sz = size_of(nc[0][2])
                    A[f"iou_{sz}"].append(iou); A["iou_all"].append(iou)
                    if pred:
                        A["iou_detected"].append(iou)
                if single:
                    iou = box_iou(inst[0][:4], nc[0][1]) if coco_single else 0.0
                    C["single_agree"] += coco_single and iou >= 0.5
                    C["single_coco_single"] += coco_single
                    C["single_coco_absent"] += not present
                    C["single_coco_multi"] += len(nc) > 1
                if pred and not present:
                    best = max(((box_iou(inst[0][:4], a[1]), a[0]) for a in a_all), default=(0.0, None))
                    fp_cat[k][best[1] if best[0] >= 0.5 else "(no COCO box, IoU<0.5)"] += 1
                    if k == c and score >= 0.8 and inst:
                        examples["sam3_only"].append((score, im, c, inst[0], [a for a in a_all if box_iou(inst[0][:4], a[1]) > 0.1]))
                if k == c and coco_single and pred and inst and box_iou(inst[0][:4], nc[0][1]) < 0.3:
                    examples["low_iou"].append((score, im, c, inst[0], [a for a in a_all if a[0] == c]))

    out = {"set": set_name, "images_labelled": len(ranks), "images_total": len(images), "thr": thr,
           "per_category": {}}
    for k in CATS + ["all"]:
        A, C = acc[k], cnt[k]
        out["per_category"][k] = {
            "pairs_scored": len(A["label"]), "crowd_only_ignored": C["crowd_only_ignored"],
            "coco_positives": C["coco_pos"], "sam3_positives": C["sam3_pos"],
            "presence": prf(C["tp"], C["fp"], C["fn"]),
            "auroc": None if auroc(A["score"], A["label"]) is None else round(auroc(A["score"], A["label"]), 4),
            "top_box_iou_coco_single": {"all": iou_stats(A["iou_all"]), **{s: iou_stats(A[f"iou_{s}"]) for s in SIZES},
                                        "sam3_present_only": iou_stats(A["iou_detected"])},
            "sam3_single_positives": C["sam3_single"],
            "sam3_single_frac_of_sam3_pos": round(C["sam3_single"] / max(1, C["sam3_pos"]), 4),
            "sam3_single_agree_coco": round(C["single_agree"] / max(1, C["sam3_single"]), 4),
            "sam3_single_coco_single": C["single_coco_single"], "sam3_single_coco_absent": C["single_coco_absent"],
            "sam3_single_coco_multi": C["single_coco_multi"],
            "missed_coco_pos_by_size": {s: C[f"fn_{s}"] for s in SIZES},
            "sam3_pos_coco_absent_best_coco_overlap": dict(fp_cat[k].most_common(12)),
        }
    return out, examples


def fmt_table(results):
    L = ["| set | images | cat | COCO pos | SAM 3 pos | P | R | F1 | AUROC | top-box mIoU (all / S / M / L) | IoU≥0.5 | IoU≥0.75 | SAM 3 single pos | single agree w/ COCO |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for res in results:
        for k in CATS + ["all"]:
            m = res["per_category"][k]; p = m["presence"]; b = m["top_box_iou_coco_single"]
            g = lambda s: f"{b[s]['mean']:.3f}" if b[s]["n"] else "–"  # noqa: E731
            L.append(f"| {res['set']} | {res['images_labelled']}/{res['images_total']} | {'**all**' if k == 'all' else k} | "
                     f"{m['coco_positives']} | {m['sam3_positives']} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | "
                     f"{m['auroc']:.3f} | {g('all')} / {g('small')} / {g('medium')} / {g('large')} | "
                     f"{b['all'].get('ge50', 0):.3f} | {b['all'].get('ge75', 0):.3f} | {m['sam3_single_positives']} | "
                     f"{m['sam3_single_agree_coco']:.3f} |")
    return "\n".join(L)


def write_md():
    results = []
    for name in ("pool", "poolx", "pooly"):
        p = RESULTS / f"label_quality_{name}.json"
        if p.exists():
            results.append(json.loads(p.read_text()))
    tot_img = sum(r["images_labelled"] for r in results)
    tot_pos = sum(r["per_category"]["all"]["sam3_positives"] for r in results)
    tot_single = sum(r["per_category"]["all"]["sam3_single_positives"] for r in results)
    lines = ["# SAM 3 label quality vs COCO (generated by experiments/00_data/scripts/label_quality.py)", "",
             f"Presence threshold {results[0]['thr'] if results else 0.5}; box IoU on COCO single-instance positives "
             "(SAM 3 top box, IoU 0 if none). Pairs with only COCO crowd instances are ignored.", "",
             fmt_table(results), "",
             f"Labelled so far: {tot_img} images, {tot_pos} SAM 3 positives (image x category, score >= 0.5), "
             f"{tot_single} SAM 3 single-instance positives.", "",
             "## SAM 3 present, COCO absent: best-overlapping COCO annotation of SAM 3's top box (all categories)", ""]
    for r in results:
        lines.append(f"- **{r['set']}**: " + ", ".join(f"{k} {v}" for k, v in
                                                    r["per_category"]["all"]["sam3_pos_coco_absent_best_coco_overlap"].items()))
    lines += ["", "## COCO positives SAM 3 misses (score < 0.5), by size of the largest COCO instance", ""]
    for r in results:
        lines.append(f"- **{r['set']}**: " + ", ".join(f"{s} {v}" for s, v in r["per_category"]["all"]["missed_coco_pos_by_size"].items()))
    (RESULTS / "label_quality.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS / 'label_quality.md'}")


def make_figure(examples, out, seed=0, n_absent=8, n_lowiou=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(seed)
    pick = []
    sam3_only = examples["sam3_only"]
    rng.shuffle(sam3_only)
    by_cat = defaultdict(list)
    for e in sam3_only:
        by_cat[e[2]].append(e)
    # round-robin over categories, cups and bottles first (COCO is known to miss small cups / bottles)
    order = ["cup", "bottle"] + [c for c in CATS if c not in ("cup", "bottle")]
    while len(pick) < n_absent and any(by_cat[c] for c in order):
        for c in order:
            if by_cat[c] and len(pick) < n_absent:
                pick.append(("SAM 3 only", by_cat[c].pop()))
    low = examples["low_iou"]; rng.shuffle(low)
    pick += [("low IoU", e) for e in low[:n_lowiou]]
    cols = 4
    rows = (len(pick) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (kind, (score, im, c, top, coco_boxes)) in zip(np.ravel(axes), pick):
        img = Image.open(image_path(im["file_name"], im["coco_split"])).convert("RGB")
        W, H = img.size
        bx = [top[:4]] + [a[1] for a in coco_boxes if kind == "low IoU"]
        x0 = min(b[0] for b in bx); y0 = min(b[1] for b in bx); x1 = max(b[2] for b in bx); y1 = max(b[3] for b in bx)
        side = max(x1 - x0, y1 - y0, 64) * 1.8
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        L, T = max(0, cx - side / 2), max(0, cy - side / 2)
        R, B = min(W, cx + side / 2), min(H, cy + side / 2)
        ax.imshow(img.crop((int(L), int(T), int(R), int(B))))
        for a in coco_boxes:
            b = a[1]
            ax.add_patch(patches.Rectangle((b[0] - L, b[1] - T), b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=2))
            ax.text(b[0] - L, b[1] - T, f"COCO {a[0]}", color="black", fontsize=7, va="bottom",
                    bbox=dict(fc="lime", ec="none", pad=1))
        b = top
        ax.add_patch(patches.Rectangle((b[0] - L, b[1] - T), b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=2, ls="--"))
        ax.set_title(f"{kind}: SAM 3 '{c}' {score:.2f}\nimg {im['image_id']}", fontsize=9)
    fig.suptitle("SAM 3 labels vs COCO: red dashed = SAM 3 top box, green = COCO annotations (any category)", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out} ({len(pick)} panels)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["pool"], choices=["pool", "poolx", "pooly"])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--fig-set", default=None, help="draw figures/label_quality_examples.png from this set")
    ap.add_argument("--zip", type=Path, default=RAW / "annotations_trainval2017.zip")
    args = ap.parse_args()

    anns = load_coco(args.zip)
    RESULTS.mkdir(exist_ok=True)
    for s in args.sets:
        if not paths("sam3", s)[0].exists():
            print(f"{s}: no SAM 3 labels yet, skipped"); continue
        res, ex = evaluate(s, anns, args.thr)
        (RESULTS / f"label_quality_{s}.json").write_text(json.dumps(res, indent=1))
        a = res["per_category"]["all"]
        print(f"{s} all: presence {a['presence']}, AUROC {a['auroc']}, top-box IoU {a['top_box_iou_coco_single']['all']}, "
              f"SAM 3 single positives {a['sam3_single_positives']} (agree {a['sam3_single_agree_coco']})", flush=True)
        if s == args.fig_set:
            make_figure(ex, FIGURES / "label_quality_examples.png")
    write_md()


if __name__ == "__main__":
    main()
