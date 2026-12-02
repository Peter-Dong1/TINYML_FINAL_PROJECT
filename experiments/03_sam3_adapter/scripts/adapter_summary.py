"""Markdown tables for experiments/03_sam3_adapter/README.md from results/{eval_adapter_*_val,train_adapter_*,benchmark_adapter_cuda_l40s}.json.
CPU only, reads small JSON files.   python experiments/03_sam3_adapter/scripts/adapter_summary.py [--runs main full]
"""

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def val_tables(names):
    print("| run / checkpoint | threshold source | thr | e2e mIoU | cond mIoU | box mIoU | small e2e | m+l e2e | "
          "presence P / R / F1 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in names:
        d = load(f"eval_adapter_{n}_val.json")
        if d is None:
            continue
        for k in ("sam3dev_f1", "sam3dev_rate", "human_dev"):
            v = d.get("val_by_threshold", {}).get(k)
            if v is None:
                continue
            p, pr, bs = v["positives"], v["presence"], v["by_size"]
            lab = {"sam3dev_f1": "**label-free** (SAM 3-dev F1)", "sam3dev_rate": "label-free (SAM 3 rate)",
                   "human_dev": "human dev F1"}[k]
            print(f"| {n} (step {d['checkpoint_step']}, {d['train_hours']} h) | {lab} | {v['presence_threshold']} | "
                  f"{p['e2e_mIoU']:.4f} | {p['cond_mIoU']:.4f} | {p['box_mIoU']:.4f} | {bs['small']['e2e_mIoU']:.4f} | "
                  f"{bs['medium+large']['e2e_mIoU']:.4f} | {pr['precision']:.3f} / {pr['recall']:.3f} / {pr['f1']:.3f} |")


def curves(run):
    d = load(f"train_adapter_{run}.json")
    if d is None:
        return
    print(f"\nrun {run}: {d['step']} steps, {d['train_hours']} h")
    print("| step | train h | dev e2e* | dev box | dev F1* | agree box IoU | label-free score | lf thr (F1) |")
    print("|---|---|---|---|---|---|---|---|")
    for e in d["evals"]:
        print(f"| {e['step']} | {e['train_hours']} | {e.get('e2e_mIoU', '')} | {e['box_mIoU']} | {e['presence_f1_best']} | "
              f"{e.get('agree_box_iou_pos')} | {e.get('lf_score', '')} | {e.get('lf_thr_f1', '')} |")


def bench():
    d = load("benchmark_adapter_cuda_l40s.json")
    if d is None:
        return
    print(f"\nbenchmark ({d['gpu']}, {d['n_queries']} val queries, batch 1); params total {d['params']['total_on_device']:,}")
    print("| variant | median ms | p90 ms | peak GB | encoder | adapter | SAM 3 head | mask dec | 5 prompts/img (ms/img, ms/query) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, v in d["variants"].items():
        if "error" in v:
            print(f"| {k} | error: {v['error'][:80]} |")
            continue
        b, f = v["breakdown_median_ms"], v["five_prompts_per_image"]
        print(f"| {k} | {v['median_ms']} | {v['p90_ms']} | {v['peak_mem_gb']} | {b['evit_encoder']} | {b['adapter']} | "
              f"{b['sam3_head_incl_top_box']} | {b['prompt_enc+mask_decoder']} | {f['per_image_median_ms']} / "
              f"{f['per_query_median_ms']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["main", "full_job1", "full", "full_best", "full_best_human"])
    ap.add_argument("--fill", default="", help="replace VAL_TABLE / CURVES / BENCH markers in this markdown file")
    a = ap.parse_args()
    if a.fill:
        import contextlib, io  # noqa: E401
        md = Path(a.fill).read_text()
        for marker, fn in (("VAL_TABLE", lambda: val_tables(a.runs)),
                           ("CURVES", lambda: [curves(r) for r in ("main", "full")]), ("BENCH", bench)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn()
            md = md.replace(f"<!--{marker}-->", f"<!--{marker}-->")  # idempotent anchor
            start, end = f"<!--{marker}-->", f"<!--/{marker}-->"
            if start in md and end in md:
                i, j = md.index(start) + len(start), md.index(end)
                md = md[:i] + "\n" + buf.getvalue().strip() + "\n" + md[j:]
            elif marker in md:
                md = md.replace(marker, f"{start}\n{buf.getvalue().strip()}\n{end}", 1)
        Path(a.fill).write_text(md)
        return
    val_tables(a.runs)
    for r in ("main", "full"):
        curves(r)
    bench()


if __name__ == "__main__":
    main()
