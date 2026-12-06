"""
Gradio demo: Industrial Surface Defect Detection (steel-strip segmentation).

Upload a 128x800 strip image -> the ensemble predicts masks for defect_a..defect_d,
applies the tuned post-processing (thresholds, minimum areas, presence gates) and
shows an overlay, a per-class table and the run-length-encoded masks.

Run locally:      python app.py
Hugging Face:     upload app.py, requirements.txt, README.md to the Space root. The
                  checkpoints are downloaded from W&B at start-up (ensure_weights), so
                  nothing else is needed (see DEPLOY_STEPS.md).

ASSUMPTIONS (check against src/utils.py and the checkpoints; edit CONFIG if they differ):
  * checkpoints live at models/<name>/<name>_f<fold>.pth (repo layout, Appendix A)
  * a checkpoint is a state_dict, or a dict holding one under "model_ema" / "ema" /
    "model" / "state_dict"
  * models are segmentation_models_pytorch Unet/FPN with a 4-class presence head
    (aux_params classes=4); 1.5x models upsample to 192x1216 inside the network
  * if your engine.py / recipe.json hold the exact post-processing, swap them in
    for postprocess() below so the demo matches the submission file exactly
"""
import os
import glob

try:                      # Hugging Face ZeroGPU support; must be imported before torch
    import spaces
    gpu = spaces.GPU(duration=60)
except Exception:         # running locally / on a plain Space: decorator does nothing
    def gpu(fn):
        return fn
ZERO_GPU = bool(os.getenv("SPACES_ZERO_GPU"))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
import segmentation_models_pytorch as smp

# Workaround for a Gradio 5.9 bug: building the API page crashes with
# "TypeError: argument of type 'bool' is not iterable" when a JSON schema contains a
# boolean (additionalProperties: true). Without this, launch() fails and the Space stops.
try:
    import gradio_client.utils as _gcu
    _orig_schema_type = _gcu._json_schema_to_python_type

    def _safe_schema_type(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_schema_type(schema, defs)

    _gcu._json_schema_to_python_type = _safe_schema_type
except Exception as _err:  # never block start-up because of the workaround itself
    print("gradio_client workaround not applied:", _err)

# --------------------------------------------------------------------------- CONFIG
CKPT_DIR = os.getenv("CKPT_DIR", "models")
DEVICE = "cuda" if (ZERO_GPU or torch.cuda.is_available()) else "cpu"
STUDENT_NAME = "Akshara Valanju"      # shown in the title and footer (as in the course video)
STUDENT_ID = "24f3004430"
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800
MEAN, STD = 0.485, 0.229  # ImageNet statistics; the gray channel is replicated to 3
# (R, G, B) overlay colours, one per class
COLORS = [(230, 57, 70), (46, 134, 222), (46, 204, 113), (241, 196, 15)]

# name -> (architecture, encoder, input scale). Folds are discovered from disk.
MODELS = {
    "effb3_unet":    ("Unet", "efficientnet-b3", 1.0),
    "r34_fpn":       ("FPN",  "resnet34",        1.0),
    "r34_unet":      ("Unet", "resnet34",        1.0),
    "effb3_fpn":     ("FPN",  "efficientnet-b3", 1.0),
    "seresx50_fpn":  ("FPN",  "se_resnext50_32x4d", 1.0),
    "probe_x15":     ("FPN",  "efficientnet-b3", 1.5),
}
# Limit which models the demo loads (comma-separated names); empty = all found.
# On a CPU-only host use e.g. DEMO_MODELS=probe_x15 for a fast, still-strong demo.
DEMO_MODELS = [m for m in os.getenv("DEMO_MODELS", "").split(",") if m]

# Tuned values from the final recipe (Section 5.4 of the report)
THRESH   = {"defect_a": 0.40, "defect_b": 0.30, "defect_c": 0.40, "defect_d": 0.35}
MIN_AREA = {"defect_a": 100,  "defect_b": 400,  "defect_c": 200,  "defect_d": 200}
GATE     = {"defect_a": 0.06, "defect_b": 0.10, "defect_c": 0.10, "defect_d": 0.20}
MIN_TOTAL = {"defect_a": 0,   "defect_b": 0,    "defect_c": 0,    "defect_d": 300}


# ------------------------------------------------------------ WEIGHTS FROM W&B
def ensure_weights():
    """If no checkpoints are in the Space, download them from W&B at start-up.

    Space settings (Settings -> Variables and secrets):
      secret   WANDB_API_KEY      your W&B API key
      variable ARTIFACT_PROJECT   optional; defaults to 24f3004430-iit-madras-foundation/24f3004430-t32026
      variable DEMO_MODELS        optional, e.g. probe_x15 (default)
    Do NOT create a variable called WANDB_PROJECT: wandb reserves that name and rejects
    values containing "/" (it is removed below in case it is set).
    """
    if glob.glob(os.path.join(CKPT_DIR, "*", "*_f*.pth")):
        return
    project = os.getenv("ARTIFACT_PROJECT", "24f3004430-iit-madras-foundation/24f3004430-t32026").strip()
    if not project:
        return  # load_ensemble() will raise a clear error
    import shutil
    import tempfile
    for k in ("WANDB_PROJECT", "WANDB_ENTITY"):   # reserved by wandb; a stale value crashes it
        os.environ.pop(k, None)
    import wandb
    api = wandb.Api()  # reads WANDB_API_KEY from the environment
    for name in (DEMO_MODELS or ["probe_x15"]):
        art = api.artifact(f"{project}/ckpt-{name}:latest")
        with tempfile.TemporaryDirectory() as tmp:
            art.download(root=tmp)
            files = glob.glob(os.path.join(tmp, "**", "*_f*.pth"), recursive=True)
            os.makedirs(os.path.join(CKPT_DIR, name), exist_ok=True)
            for p in files:
                shutil.copy(p, os.path.join(CKPT_DIR, name, os.path.basename(p)))
            print(f"{name}: downloaded {len(files)} checkpoints from W&B")


# --------------------------------------------------------------------------- MODELS
class Wrapped(nn.Module):
    """smp network + optional 1.5x input scaling. Always returns (mask_logits, presence_logits)."""

    def __init__(self, net, scale=1.0):
        super().__init__()
        self.net = net
        self.scaled = scale != 1.0
        self.size = (int(np.ceil(H * scale / 32) * 32), int(np.ceil(W * scale / 32) * 32))

    def forward(self, x):
        if self.scaled:
            x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        out = self.net(x)
        mask, label = out if isinstance(out, (tuple, list)) else (out, None)
        if self.scaled:
            mask = F.interpolate(mask, size=(H, W), mode="bilinear", align_corners=False)
        if label is None:                      # no presence head in the checkpoint
            label = torch.amax(mask, dim=(2, 3))
        return mask, label


# encoder names the checkpoints might have been trained with (smp native vs timm "tu-")
ENCODER_ALIASES = {
    "efficientnet-b3": ["efficientnet-b3", "tu-efficientnet_b3"],
    "resnet34": ["resnet34", "tu-resnet34"],
    "se_resnext50_32x4d": ["se_resnext50_32x4d", "tu-seresnext50_32x4d"],
}
ARCHS = {"Unet": smp.Unet, "FPN": smp.FPN}
FOUND = {}  # model name -> (arch, encoder, aux) that matched, reused for the other folds


def build_net(arch, encoder, aux):
    kw = dict(aux_params=dict(classes=4, dropout=0.2)) if aux else {}
    return ARCHS[arch](encoder_name=encoder, encoder_weights=None, in_channels=3,
                       classes=4, **kw)


def find_state(ck):
    """Return the dict of tensors inside a checkpoint, however it is nested."""
    if not isinstance(ck, dict):
        return ck
    for key in ("model_ema", "ema", "model", "state_dict", "model_state_dict", "state", "weights"):
        if key in ck and isinstance(ck[key], dict):
            return find_state(ck[key])
    nested = [v for v in ck.values() if isinstance(v, dict) and len(v) > 50]
    if len(nested) == 1:
        return find_state(nested[0])
    return ck


def strip_to_match(state, model_keys):
    """Strip or add one common key prefix (module., model., net., ...) if that makes more keys match."""
    mk = set(model_keys)
    best, best_n = state, len(mk & set(state))
    anchors = sorted(mk)[:8]
    drop, add = {}, {}
    for k in state:
        for a in anchors:
            if k.endswith(a) and k != a:
                drop[k[: -len(a)]] = drop.get(k[: -len(a)], 0) + 1
    for a in mk:
        for k in list(state)[:8]:
            if a.endswith(k) and a != k:
                add[a[: -len(k)]] = add.get(a[: -len(k)], 0) + 1
    for p in sorted(drop, key=drop.get, reverse=True)[:2]:
        cand = {k[len(p):] if k.startswith(p) else k: v for k, v in state.items()}
        if len(mk & set(cand)) > best_n:
            best, best_n = cand, len(mk & set(cand))
    for p in sorted(add, key=add.get, reverse=True)[:2]:
        cand = {p + k: v for k, v in state.items()}
        if len(mk & set(cand)) > best_n:
            best, best_n = cand, len(mk & set(cand))
    return best


def try_load(net, state):
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    state = strip_to_match(state, net.state_dict().keys())
    missing, unexpected = net.load_state_dict(state, strict=False)
    return list(missing), list(unexpected)


def load_checkpoint(name, arch, enc, scale, path):
    state = find_state(torch.load(path, map_location="cpu"))
    cands = [FOUND[name]] if name in FOUND else []
    for a in [arch] + [x for x in ARCHS if x != arch]:
        for e in ENCODER_ALIASES.get(enc, [enc]):
            for aux in (True, False):
                if (a, e, aux) not in cands:
                    cands.append((a, e, aux))
    report = []
    for a, e, aux in cands:
        net = build_net(a, e, aux)
        try:
            missing, unexpected = try_load(net, state)
        except RuntimeError as err:            # e.g. a tensor shape mismatch
            report.append(f"{a}/{e}/aux={aux}: {str(err).splitlines()[1].strip()[:140] if chr(10) in str(err) else str(err)[:140]}")
            continue
        lost_head = any("classification" in k or "aux" in k for k in unexpected)
        if not missing and not lost_head:
            FOUND[name] = (a, e, aux)
            print(f"{os.path.basename(path)}: matched {a} + {e}, presence head={aux}"
                  + (f", ignored {len(unexpected)} extra keys" if unexpected else ""))
            return Wrapped(net, scale)
        report.append(f"{a}/{e}/aux={aux}: {len(missing)} missing, {len(unexpected)} unexpected")
    ck_keys = list(state)[:8] if isinstance(state, dict) else []
    model_keys = list(build_net(arch, ENCODER_ALIASES.get(enc, [enc])[0], True).state_dict())[:8]
    raise RuntimeError(
        f"{path}: no architecture matched.\n  tried: " + "\n         ".join(report)
        + f"\n  checkpoint has {len(state)} keys, first: {ck_keys}"
        + f"\n  expected (e.g.): {model_keys}\n"
        "  -> send these lines back so the MODELS entry can be corrected.")


def load_ensemble():
    nets = []
    for name, (arch, enc, scale) in MODELS.items():
        if DEMO_MODELS and name not in DEMO_MODELS:
            continue
        for path in sorted(glob.glob(os.path.join(CKPT_DIR, name, f"{name}_f*.pth"))):
            net = load_checkpoint(name, arch, enc, scale, path)
            nets.append((os.path.basename(path), net.to(DEVICE).eval()))
    if not nets:
        raise FileNotFoundError(
            f"No checkpoints found under '{CKPT_DIR}/<name>/<name>_f<fold>.pth'. "
            "Download them from the W&B artifacts (ckpt-<model>) first, or set CKPT_DIR.")
    print(f"Loaded {len(nets)} checkpoints on {DEVICE}")
    return nets


# ---------------------------------------------------------------------- PREDICTION
def preprocess(img):
    """Any uploaded image -> normalised (1, 3, 128, 800) tensor and the 128x800 gray image."""
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    if img.shape != (H, W):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x)[None, None].repeat(1, 3, 1, 1)
    return x, img


@torch.no_grad()
def predict(nets, x, tta=True):
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]  # none, horizontal, vertical, both
    x = x.to(DEVICE)
    probs, pres, n = 0, 0, 0
    for _, net in nets:
        for dims in flips:
            xi = torch.flip(x, dims) if dims else x
            mask, label = net(xi)
            mask = torch.sigmoid(mask)
            mask = torch.flip(mask, dims) if dims else mask
            probs, pres, n = probs + mask, pres + torch.sigmoid(label), n + 1
    return (probs / n)[0].cpu().numpy(), (pres / n)[0].cpu().numpy()  # (4,H,W), (4,)


@gpu
def gpu_predict(x, tta):
    """The only function that touches the GPU (ZeroGPU attaches a GPU just for this call).
    Uses the global NETS and returns plain numpy arrays so they pass between processes."""
    return predict(NETS, x, tta=tta)


# --------------------------------------------------------------------- POSTPROCESS
def remove_small(binary, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(binary, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= lab == i
    return keep


def postprocess(probs, pres):
    masks = []
    for k, c in enumerate(CLASSES):
        m = probs[k] > THRESH[c]
        if pres[k] < GATE[c]:                       # presence gate
            m = np.zeros_like(m)
        m = remove_small(m, MIN_AREA[c])            # minimum component area
        if m.sum() < MIN_TOTAL[c]:                  # minimum total area
            m = np.zeros_like(m)
        masks.append(m)
    return masks


def rle_encode(mask):
    """Column-major, 1-based starts; an empty mask is a single space (competition format)."""
    pixels = np.concatenate([[0], mask.flatten(order="F").astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if len(runs) else " "


def overlay(gray, masks, alpha=0.55):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    for m, col in zip(masks, COLORS):
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col, np.float32)
    return rgb.astype(np.uint8)


# ------------------------------------------------------------------------------ UI
NETS = None  # loaded once at start-up


def run(image, use_tta):
    if image is None:
        raise gr.Error("Upload a steel-strip image first.")
    x, gray = preprocess(image)
    probs, pres = gpu_predict(x, use_tta)
    masks = postprocess(probs, pres)
    rows = [[c, f"{pres[k]:.3f}", int(masks[k].sum()),
             "DEFECT" if masks[k].any() else "-", rle_encode(masks[k])[:60]]
            for k, c in enumerate(CLASSES)]
    # 3x vertical stretch so the 128 px high strip is readable on screen
    big = cv2.resize(overlay(gray, masks), (W, H * 3), interpolation=cv2.INTER_NEAREST)
    return big, rows


def build_simple_ui():
    """Plain interface, no theme or custom layout. Enable with the Space variable SAFE_UI=1."""
    return gr.Interface(
        fn=run,
        inputs=[gr.Image(type="numpy", label="Input strip"),
                gr.Checkbox(value=(DEVICE == "cuda"), label="4-way flip TTA")],
        outputs=[gr.Image(label="Predicted defects"),
                 gr.Dataframe(headers=["Class", "Presence prob.", "Mask area (px)",
                                       "Decision", "RLE (first 60 chars)"])],
        title="Steel surface defect detection",
        description=f"{STUDENT_NAME} - Student ID {STUDENT_ID}",
        flagging_mode="never",
    )


def build_ui():
    with gr.Blocks(title="Steel surface defect detection", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Steel surface defect detection\n"
            f"*{STUDENT_NAME} · Student ID {STUDENT_ID} · IIT Madras BSDA2001P (Intro to DL and GenAI)*\n\n"
            "Upload a grayscale strip (128×800). Colours: "
            + ", ".join(f"**{c}**" for c in CLASSES) + " (red, blue, green, yellow).\n"
            f"Ensemble of {len(NETS)} checkpoints, 4-way flip TTA, tuned post-processing."
        )
        with gr.Row():
            inp = gr.Image(type="numpy", label="Input strip", image_mode="L")
            out = gr.Image(label="Predicted defects", type="numpy")
        tta = gr.Checkbox(value=(DEVICE == "cuda"), label="4-way flip test-time augmentation (slower, more accurate)")
        btn = gr.Button("Detect defects", variant="primary")
        table = gr.Dataframe(
            headers=["Class", "Presence prob.", "Mask area (px)", "Decision", "RLE (first 60 chars)"],
            label="Per-class result", wrap=True)
        btn.click(run, [inp, tta], [out, table])
        gr.Markdown(f"---\n{STUDENT_NAME} · {STUDENT_ID} · Model: CNN ensemble (U-Net/FPN), "
                    "trained on Kaggle")
        examples = sorted(glob.glob("examples/*.png") + glob.glob("examples/*.jpg"))
        if examples:
            gr.Examples(examples=examples, inputs=inp)
    return demo


if __name__ == "__main__":
    ensure_weights()
    NETS = load_ensemble()
    os.environ["GRADIO_SSR_MODE"] = "False"   # experimental SSR / Node server is not needed
    (build_simple_ui() if os.getenv("SAFE_UI") else build_ui()).queue().launch(server_name="0.0.0.0",
                              server_port=int(os.getenv("PORT", "7860")))
