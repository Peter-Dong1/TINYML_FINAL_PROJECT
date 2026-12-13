# Demo: SAM 3 vs our distilled model, head to head

`live_demo.ipynb` pits two text-prompted segmentation systems against each other on the same photos
("find the cup") and shows that ours is several times faster than SAM 3. Pick the two with one line:

```python
COMPARE = ["sam3", "decoder"]     # any two of: sam3, gdino, head, decoder, adapter
```

**Result:** [`race_sam3_vs_decoder.mp4`](race_sam3_vs_decoder.mp4) (L40S, 100 COCO val photos). SAM 3 took
7.84 s (78 ms per photo) and the Large head 1.34 s (13 ms per photo), so ours is **5.9x faster**. The video plays at
0.26x speed; its clocks show real time.
A shorter 50-photo run is in [`race_sam3_vs_decoder_50.mp4`](race_sam3_vs_decoder_50.mp4): SAM 3 took 3.83 s
(77 ms per photo) and the Large head 0.59 s (12 ms per photo), so ours is **6.5x faster**.

| key | system | weights |
|---|---|---|
| `sam3` | SAM 3 (teacher) | Hugging Face `facebook/sam3` (gated: request access) |
| `gdino` | Grounding DINO + EfficientViT-SAM | Hugging Face `IDEA-Research/grounding-dino-tiny` |
| `head` | A: Small head (ours) | `outputs/runs/sam3/head.pt` from your own training run |
| `decoder` | B: Large head (ours) | `weights/large_head_B.pt` (branch `model-weights`) |
| `adapter` | C: Feature adapter (ours) | `weights/feature_adapter_C.pt` (branch `model-weights`) plus SAM 3 |

The notebook produces:
1. **The race video** (`outputs/demo/race_<a>_vs_<b>.mp4`). Both systems segment the same 100 val photos, one
   at a time. They run one after the other, never at the same time, so neither slows the other, and the time
   each mask was ready is recorded. The video replays both runs side by side at those real timings, with a
   progress bar, photo counter, clock and an "Nx faster" verdict. Playback is slowed so the slower system
   takes `VIDEO_SECONDS` (default 30 s). The title states the slow-down, and the clocks show real time.
2. **Stills for slides** (`outputs/demo/<a>_vs_<b>_<pair_id>.png`, `..._speed.png`). One photo per category
   with both systems' box and mask, and a bar chart of the average time per photo.

Thresholds and precision settings are the ones behind the reported numbers (see `demo_lib.py`).

## Run it on MIT Engaging

**Once, on a login node**, from the repo root with the env active (login nodes have internet, GPU nodes may not):

```bash
module load miniforge && conda activate tgsam
python -m pip install -q jupyterlab imageio-ffmpeg     # imageio-ffmpeg: writes the .mp4 (else a .gif)
mkdir -p weights
curl -L -o weights/large_head_B.pt \
  https://github.com/Peter-Dong1/TINYML_FINAL_PROJECT/raw/model-weights/weights/large_head_B.pt
curl -L -o weights/feature_adapter_C.pt \
  https://github.com/Peter-Dong1/TINYML_FINAL_PROJECT/raw/model-weights/weights/feature_adapter_C.pt
hf auth login && hf download facebook/sam3 config.json sam3.pt   # only if SAM 3 is not in ~/orcd/pool/hf_cache yet
```

You also need `checkpoints/efficientvit_sam_l0.pt`, `third_party/{efficientvit,sam3}` and the val images
(see `docs/environment.md`).

**Each time:**

1. On Engaging, start `tmux` so a dropped connection does not kill the job. Note the login node from `hostname`.
   Then request a GPU and start Jupyter on it:
   ```bash
   tmux new -s demo
   salloc -p mit_normal_gpu -G l40s:1 -c 8 --mem=64G -t 2:00:00
   # once granted, the prompt shows the GPU node, e.g. node3003
   module load miniforge && conda activate tgsam && cd ~/TINYML_FINAL_PROJECT
   jupyter lab --no-browser --ip=$(hostname) --port=8888
   ```
2. On your laptop, in a second terminal, open a tunnel to that node (use the node name from Jupyter's
   `http://node____:8888` link) and leave it open:
   ```bash
   ssh -L 8888:node3003:8888 <kerberos>@orcd-login.mit.edu
   ```
3. In your laptop's browser, open the `http://127.0.0.1:8888/lab?token=...` link Jupyter printed. Open
   `demo/live_demo.ipynb`, set the kernel to **Python 3 (ipykernel)**, and choose
   **Kernel → Restart Kernel and Run All Cells**. Loading takes about a minute. The race takes about 10 s, plus
   about a minute to render the video, which then plays in the notebook.
4. Download the video from Jupyter's file panel (`outputs/demo/`, right-click → Download), or:
   ```bash
   scp <kerberos>@orcd-login.mit.edu:TINYML_FINAL_PROJECT/outputs/demo/race_sam3_vs_decoder.mp4 .
   ```

tmux: **Ctrl+b** then **d** detaches (the job keeps running); `tmux attach -t demo` on the same login node
reattaches. When done, stop Jupyter with Ctrl+C and `exit` the GPU node to release it.

**Troubleshooting**
- `channel 3: open failed: Name or service not known`: the tunnel's node name is wrong. Use the one in Jupyter's link.
- Kernel shows another env's name, or `ImportError`: switch the kernel to Python 3 (ipykernel) from the `tgsam` env.
- `git pull` refuses because `live_demo.ipynb` changed: running the notebook saves its outputs into it.
  Run `git checkout demo/live_demo.ipynb` and pull again.
- A system prints `MISSING`: put its checkpoint path in `CKPT_OVERRIDES` in the notebook's first cell.
