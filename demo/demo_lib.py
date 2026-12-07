"""Live demo helpers: load the five text-prompted segmentation systems, run them on one (image, category),
draw what each one finds and time it. Used by demo/live_demo.ipynb.

Every system answers the same question, "where is the <category> in this photo?", and returns
a box, a presence score and a mask:

  SAM 3                     the teacher: its own detector and its own masks                (~841M params)
  Grounding DINO -> EViT-SAM off-the-shelf open-vocab detector, box into EfficientViT-SAM L0 (~207M)
  A  Small head (ours)      0.5M head on EViT-SAM L0 features, trained on SAM 3's boxes     (35.3M)
  B  Large head (ours)      5.3M DETR-style decoder, trained on SAM 3 labels for 118K images (40.1M)
  C  Feature adapter (ours) 4.7M adapter feeding EViT-SAM features to SAM 3's frozen detector (69.9M)

The students (A, B, C) all run one EfficientViT-SAM L0 encoder pass and its frozen mask decoder.
Presence thresholds and timing settings are the ones behind the reported numbers (see THRESHOLDS
and the per-system `tf32` flag); timing is one query = image -> mask, batch 1, CUDA-synced wall time.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Jupyter kernels may not source ~/.bashrc: use the same HF cache as slurm/common.sh (SAM 3 + Grounding DINO
# weights and the HF token are there) and stay offline so a missing file fails fast instead of downloading.
_hf = Path.home() / "orcd/pool/hf_cache"
if "HF_HOME" not in os.environ and _hf.exists():
    os.environ["HF_HOME"] = str(_hf)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
for p in (ROOT / "src", ROOT / "experiments/01_grounding_head/scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import tgsam  # noqa: E402,F401  (must come before torch on MPS)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Presence thresholds used for every reported number (no human labels in A/B/C's thresholds).
THRESHOLDS = {
    "sam3": 0.44,    # dev-chosen, experiments/01_grounding_head/results/teacher_sam3_dev.json
    "gdino": 0.33,   # dev-chosen, experiments/01_grounding_head/results/teacher_groundingdino_dev.json
    "adapter": 0.12,  # label-free (SAM 3 dev F1), experiments/03_sam3_adapter/results/eval_adapter_main_val.json
    # A and B: read from their checkpoints ("presence_threshold")
}

# Reported numbers (COCO val2017, 5 categories, one L40S), shown next to the live timings.
REPORTED = {
    "sam3":    {"miou": 0.633, "ms": 75.7, "params_m": 841},
    "gdino":   {"miou": 0.556, "ms": 58.2, "params_m": 207},
    "head":    {"miou": 0.251, "ms": 9.1, "params_m": 35.3},
    "decoder": {"miou": 0.403, "ms": 11.7, "params_m": 40.1},
    "adapter": {"miou": 0.425, "ms": 28.0, "params_m": 69.9},
}

# Display order, labels and colours (A/B/C colours match the poster).
SYSTEMS = {
    "sam3":    ("SAM 3 (teacher)", "#8e5bd6"),
    "gdino":   ("Grounding DINO + EViT-SAM", "#5b6ee1"),
    "head":    ("A  Small head (ours)", "#2b6cb0"),
    "decoder": ("B  Large head (ours)", "#f47230"),
    "adapter": ("C  Feature adapter (ours)", "#2f9e5f"),
}
OURS = ("head", "decoder", "adapter")


def default_checkpoints(extra_roots=()):
    """Candidate checkpoint locations, first hit wins. Checkpoints are gitignored, so they live in
    whichever clone trained them (outputs/ of that clone)."""
    roots = [ROOT, *map(Path, extra_roots)]
    home = Path.home()
    return {
        "head": [r / "outputs/runs/sam3/head.pt" for r in roots]
        + [r / "outputs/runs/sam3_s0/head.pt" for r in roots]
        + [home / "TINYML_FINAL_PROJECT_final/outputs/runs/sam3/head.pt"],
        # weights/: the released files on branch model-weights (same checkpoints, renamed)
        "decoder": [r / "weights/large_head_B.pt" for r in roots]
        + [r / "outputs/runs_ft/A_big_single/best.pt" for r in roots]
        + [home / "TINYML_FINAL_PROJECT_finetune/outputs/runs_ft/A_big_single/best.pt"],
        "adapter": [r / "weights/feature_adapter_C.pt" for r in roots]
        + [r / "outputs/runs_adapter/main/last.pt" for r in roots]
        + [home / "TINYML_FINAL_PROJECT_adapter/outputs/runs_adapter/main/last.pt"],
    }


def find_checkpoints(overrides=None, extra_roots=()):
    found = {}
    for k, cands in default_checkpoints(extra_roots).items():
        if overrides and overrides.get(k):
            cands = [Path(overrides[k]).expanduser()]
        found[k] = next((c for c in cands if c.exists()), None)
        print(f"  {k:8s} {'OK  ' + str(found[k]) if found[k] else 'MISSING (tried: ' + ', '.join(map(str, cands)) + ')'}")
    return found


@contextlib.contextmanager
def tf32(on: bool):
    """Matmul/cuDNN TF32 as in each system's reported benchmark (SAM 3 and the adapter enable it;
    A, B and Grounding DINO were timed with PyTorch defaults: matmul off, cuDNN on)."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


@dataclass
class Result:
    box: list | None          # xyxy, original pixels
    score: float
    present: bool
    mask: np.ndarray | None   # HxW bool


@dataclass
class System:
    key: str
    run: object                # (img_np, img_pil, category) -> Result
    uses_tf32: bool = False
    info: dict = field(default_factory=dict)

    @property
    def label(self):
        return SYSTEMS[self.key][0]

    @property
    def color(self):
        return SYSTEMS[self.key][1]

    def __call__(self, img, pil, category):
        with tf32(self.uses_tf32):
            return self.run(img, pil, category)


# ----------------------------------------------------------------------------- loaders

def load_sam3():
    from cache_teacher_boxes import Sam3Teacher
    t = Sam3Teacher("cuda", confidence_threshold=0.0)

    def run(img, pil, category):
        t.set_image(pil)
        box, score, _, mask = t.query(category)
        if box is None:
            return Result(None, 0.0, False, None)
        return Result(box, score, score >= THRESHOLDS["sam3"], mask)

    return System("sam3", run, uses_tf32=True)


def load_gdino(sam):
    from cache_teacher_boxes import GroundingDinoTeacher
    gd = GroundingDinoTeacher(sam.device, per_category=True)  # one prompt per query, as in the benchmark

    @torch.inference_mode()
    def run(img, pil, category):
        gd.set_image(pil)
        box, score, _, _ = gd.query(category)
        sam.encode(img)
        mask = sam.decode_box(box)[0]
        return Result(box, score, score >= THRESHOLDS["gdino"], mask)

    return System("gdino", run)


def load_head(sam, ckpt_path):
    from tgsam.features import load_text_embeddings
    from tgsam.head import GroundingHead, valid_grid
    d = sam.device
    ck = torch.load(ckpt_path, map_location=d, weights_only=False)
    head = GroundingHead(d=ck["args"]["d"]).to(d).eval()
    head.load_state_dict(ck["state_dict"])
    idx, emb = load_text_embeddings(center=not ck["args"].get("no_center_text", False))
    emb = emb.to(d)
    thr = ck.get("presence_threshold", 0.5)

    @torch.inference_mode()
    def run(img, pil, category):
        H, W = img.shape[:2]
        f = sam.encode(img)
        o = head(f.float(), emb[idx[category]][None], torch.tensor([valid_grid(H, W)], device=d))
        box = (o["box"][0] * max(H, W)).tolist()
        p = float(o["presence_logit"][0].sigmoid())
        return Result(box, p, p >= thr, sam.decode_box(box)[0])

    return System("head", run, info={"threshold": thr, "checkpoint": str(ckpt_path)})


def load_decoder(ckpt_path, device):
    from tgsam.ft import load_ft_system
    system, ck = load_ft_system(Path(ckpt_path).parent, device=device, which=Path(ckpt_path).stem)
    thr = ck.get("presence_threshold", 0.5)

    def run(img, pil, category):
        H, W = img.shape[:2]
        f, s1 = system.encode(img)
        boxes, probs = system.query(f, s1, H, W, [category])
        mask = system.sam.decode_box(boxes[0])[0]
        return Result(boxes[0], probs[0], probs[0] >= thr, mask)

    return System("decoder", run, info={"threshold": thr, "checkpoint": str(ckpt_path)})


def load_adapter(sam, ckpt_path):
    from tgsam.adapter import Adapter, Sam3Head, StageHook, autocast, top_box, valid_hw_tensor
    from tgsam.distill import CATS
    head = Sam3Head("cuda")
    hook = StageHook(sam.model.image_encoder)
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    a = ck["args"]
    adapter = Adapter(n_conv=a["n_conv"], n_attn=a["n_attn"], use_stages=not a["no_stages"]).cuda().eval()
    adapter.load_state_dict(ck["adapter"])
    del ck
    # the deployed system does not hold SAM 3's ViT trunk or text encoder (text features are cached)
    head.model.backbone.vision_backbone.trunk = None
    head.model.backbone.language_backbone = None
    torch.cuda.empty_cache()
    zero = torch.zeros(1, dtype=torch.long, device="cuda")

    @torch.inference_mode()
    def run(img, pil, category):
        H, W = img.shape[:2]
        f = sam.encode(img)
        with autocast():  # adapter + SAM 3 head in bf16, encoder and mask decoder fp32 (reported config)
            feat = adapter(f, hook.s3, hook.s4, valid_hw_tensor([(H, W)], "cuda"))
            det = head.detect(feat, zero, torch.tensor([CATS.index(category)], device="cuda"))
        box, p = top_box(det, 0, W, H)
        return Result(box, p, p >= THRESHOLDS["adapter"], sam.decode_box(box)[0])

    return System("adapter", run, uses_tf32=True, info={"threshold": THRESHOLDS["adapter"], "checkpoint": str(ckpt_path)})


def load_all(ckpts, include=tuple(SYSTEMS)):
    """Load every system it can; a failure is reported and skipped, so the demo still runs."""
    from tgsam.evit import FrozenEfficientViTSam
    if not torch.cuda.is_available():
        print("WARNING: no CUDA GPU. SAM 3 and the adapter need one, and timings will not mean much.")
    device = "cuda" if torch.cuda.is_available() else None
    loaded = {}
    shared = {}

    def evit(name):  # separate EViT-SAM per system: the adapter and decoder attach forward hooks
        if name not in shared:
            shared[name] = FrozenEfficientViTSam("l0", device=device)
        return shared[name]

    loaders = {
        "sam3": lambda: load_sam3(),
        "gdino": lambda: load_gdino(evit("plain")),
        "head": lambda: load_head(evit("plain"), ckpts["head"]),
        "decoder": lambda: load_decoder(ckpts["decoder"], device),
        "adapter": lambda: load_adapter(evit("adapter"), ckpts["adapter"]),
    }
    for k in include:
        if k in OURS and not ckpts.get(k):
            print(f"skip {SYSTEMS[k][0]}: no checkpoint")
            continue
        t0 = time.time()
        try:
            loaded[k] = loaders[k]()
            print(f"loaded {SYSTEMS[k][0]:28s} in {time.time() - t0:5.1f} s")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {SYSTEMS[k][0]}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
    return loaded


# ----------------------------------------------------------------------------- run, time, draw

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_timed(system, img, pil, category):
    sync()
    t0 = time.perf_counter()
    r = system(img, pil, category)
    sync()
    return r, 1e3 * (time.perf_counter() - t0)


def warm_up(systems, img, pil, category, n=3):
    for s in systems.values():
        for _ in range(n):
            s(img, pil, category)


def benchmark(systems, queries, warmup=5):
    """queries: list of (img_np, img_pil, category). Returns {key: [ms per query]} (encoder included)."""
    out = {}
    for k, s in systems.items():
        for img, pil, c in queries[:warmup]:
            s(img, pil, c)
        out[k] = [run_timed(s, img, pil, c)[1] for img, pil, c in queries]
    return out


def iou_vs_human(r: Result, gt):
    """Mask IoU vs the human mask; 0 when the system says 'not present' (the e2e metric)."""
    from tgsam.data import mask_iou
    if gt is None:
        return None
    return mask_iou(r.mask, gt) if (r.present and r.mask is not None) else 0.0


def draw(ax, img, r: Result, color, title, gt_box=None):
    from matplotlib.patches import Rectangle
    ax.imshow(img)
    if r.present and r.mask is not None:
        rgb = tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        overlay = np.zeros((*r.mask.shape, 4))
        overlay[r.mask] = (*rgb, 0.55)
        ax.imshow(overlay)
    if gt_box is not None:
        g = gt_box
        ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, lw=1.5, ec="white", ls=":"))
    if r.box is not None:
        x0, y0, x1, y1 = r.box
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2.5 if r.present else 1.5,
                               ec=color if r.present else "#bbbbbb", ls="-" if r.present else "--"))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


# ----------------------------------------------------------------------------- the race (video)

THUMB_W, THUMB_H = 640, 480


def thumbnail(img: np.ndarray, r: Result, color: str) -> np.ndarray:
    """Photo with the system's mask and box burnt in, letterboxed to THUMB_W x THUMB_H (uint8 RGB)."""
    from PIL import Image as PILImage, ImageDraw
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    out = img.astype(np.float32).copy()
    if r.present and r.mask is not None:
        out[r.mask] = 0.45 * out[r.mask] + 0.55 * rgb
    pil = PILImage.fromarray(out.clip(0, 255).astype(np.uint8))
    H, W = img.shape[:2]
    s = min(THUMB_W / W, THUMB_H / H)
    pil = pil.resize((max(1, round(W * s)), max(1, round(H * s))))
    if r.box is not None:
        b = [v * s for v in r.box]
        ImageDraw.Draw(pil).rectangle(b, outline=tuple(int(v) for v in rgb) if r.present else (190, 190, 190),
                                      width=5 if r.present else 2)
    canvas = PILImage.new("RGB", (THUMB_W, THUMB_H), (24, 24, 24))
    canvas.paste(pil, ((THUMB_W - pil.width) // 2, (THUMB_H - pil.height) // 2))
    return np.asarray(canvas)


def race(systems, keys, queries, warmup=5):
    """Run each system over all queries back to back (never two at once, so neither slows the other),
    recording the wall-clock time at which each photo's mask was ready. Thumbnails are drawn after the
    clock stops. Returns {key: {"done_s": [cumulative s], "thumbs": [...], "found": [...]}}."""
    out = {}
    for k in keys:
        s = systems[k]
        for img, pil, c in queries[:warmup]:
            s(img, pil, c)
        results, done = [], []
        sync()
        t0 = time.perf_counter()
        for img, pil, c in queries:
            results.append(s(img, pil, c))
            sync()
            done.append(time.perf_counter() - t0)
        out[k] = {"done_s": done, "found": [r.present for r in results],
                  "thumbs": [thumbnail(q[0], r, s.color) for q, r in zip(queries, results)]}
        print(f"{s.label.strip():28s} {len(queries)} photos in {done[-1]:.2f} s "
              f"({1e3 * done[-1] / len(queries):.1f} ms per photo)")
    return out


def _ffmpeg():
    import shutil
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def render_race(res, systems, keys, path, video_seconds=30.0, fps=30, hold_s=3.0, title=None):
    """Side-by-side race video. Playback is slowed so the slower system takes ~video_seconds; the clocks
    and per-photo times on screen are the real measured ones. Writes .mp4 (ffmpeg) or else .gif."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    n = len(res[keys[0]]["done_s"])
    total = {k: res[k]["done_s"][-1] for k in keys}
    slow_k, fast_k = sorted(keys, key=lambda k: -total[k])
    slowdown = video_seconds / total[slow_k]          # video seconds per real second
    n_frames = int(np.ceil((total[slow_k] * slowdown + hold_s) * fps))
    speed_txt = f"{1 / slowdown:.2g}x speed" if slowdown > 1.05 else "real time"

    fig = plt.figure(figsize=(14, 7.6), facecolor="white")
    fig.suptitle(title or f"Segment {n} photos, one at a time, same GPU  ·  playback at {speed_txt}, clocks show real time",
                 fontsize=15, y=0.975)
    blank = np.full((THUMB_H, THUMB_W, 3), 24, np.uint8)
    panels = {}
    for j, k in enumerate(keys):
        x = 0.03 + j * 0.49
        ax = fig.add_axes([x, 0.24, 0.45, 0.62])
        ax.set_axis_off()
        im = ax.imshow(blank)
        ax.set_title(systems[k].label.strip(), fontsize=18, fontweight="bold", color=systems[k].color, pad=10)
        bar_ax = fig.add_axes([x, 0.16, 0.45, 0.04])
        bar_ax.set_xlim(0, 1); bar_ax.set_ylim(0, 1); bar_ax.set_axis_off()
        bar_ax.add_patch(Rectangle((0, 0), 1, 1, color="#e6e6e6"))
        bar = Rectangle((0, 0), 0, 1, color=systems[k].color)
        bar_ax.add_patch(bar)
        count = fig.text(x, 0.105, "", fontsize=15, ha="left", va="center")
        clock = fig.text(x + 0.45, 0.105, "", fontsize=15, ha="right", va="center", family="monospace")
        done_txt = fig.text(x + 0.225, 0.04, "", fontsize=19, ha="center", va="center", fontweight="bold",
                            color=systems[k].color)
        panels[k] = (im, bar, count, clock, done_txt)
    verdict = fig.text(0.5, 0.55, "", fontsize=30, ha="center", va="center", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#333333", lw=2), visible=False)

    def frame(f):
        real = f / fps / slowdown
        for k in keys:
            im, bar, count, clock, done_txt = panels[k]
            d = res[k]["done_s"]
            i = int(np.searchsorted(d, real, side="right"))   # photos finished by now
            if i:
                im.set_data(res[k]["thumbs"][i - 1])
            bar.set_width(i / n)
            count.set_text(f"{i} / {n} photos")
            clock.set_text(f"{min(real, total[k]):6.2f} s")
            if i == n:
                done_txt.set_text(f"done in {total[k]:.2f} s  ({1e3 * total[k] / n:.0f} ms per photo)")
        if real >= total[slow_k]:
            verdict.set_text(f"{total[slow_k] / total[fast_k]:.1f}x faster")
            verdict.set_color(systems[fast_k].color)
            verdict.set_visible(True)
        return []

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, frame, frames=n_frames, blit=False)
    ff = _ffmpeg()
    if ff:
        matplotlib.rcParams["animation.ffmpeg_path"] = ff
        path = path.with_suffix(".mp4")
        anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]), dpi=100)
    else:
        print("no ffmpeg (pip install imageio-ffmpeg for .mp4); writing a GIF instead")
        path = path.with_suffix(".gif")
        anim.save(path, writer=PillowWriter(fps=15), dpi=70)
    plt.close(fig)
    print(f"wrote {path}  ({n_frames / fps:.0f} s video, playback slowed {slowdown:.1f}x)")
    return path
