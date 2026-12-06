"""
Download checkpoints from Weights & Biases and package them as small fp16 files
for the Hugging Face Space. Nothing needs to be in GitHub.

    pip install wandb torch
    export WANDB_API_KEY=...            # from wandb.ai/authorize (or run `wandb login`)
    python package_weights.py --project 24f3004430-iit-madras-foundation/24f3004430-t32026 --models probe_x15 --folds 0 1 2 3

Assumes (notebook 05) one artifact per model named  ckpt-<model>  holding files
named <model>_f<fold>.pth. If your artifact names differ, use --artifact-prefix, or
run with --list to see what the artifact contains.

Output: models/<name>/<name>_f<fold>.pth  (upload the models/ folder to the Space).
Free CPU Spaces: 2-4 checkpoints is plenty (e.g. probe_x15, folds 0-3).
"""
import argparse, glob, os, tempfile
import torch
import wandb

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True, help="W&B <entity>/<project> that holds the artifacts")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3])
ap.add_argument("--artifact-prefix", default="ckpt-", help="artifact name = prefix + model")
ap.add_argument("--version", default="latest")
ap.add_argument("--dst", default="models")
ap.add_argument("--list", action="store_true", help="only list the files in each artifact")
a = ap.parse_args()

api = wandb.Api()
for name in a.models:
    ref = f"{a.project}/{a.artifact_prefix}{name}:{a.version}"
    try:
        art = api.artifact(ref)
    except Exception as e:
        print(f"cannot find artifact {ref}: {e}"); continue
    if a.list:
        print(ref, "->", [f.name for f in art.files()]); continue
    with tempfile.TemporaryDirectory() as tmp:
        art.download(root=tmp)
        for f in a.folds:
            hits = glob.glob(os.path.join(tmp, "**", f"*_f{f}.pth"), recursive=True)
            if not hits:
                print(f"{name} fold {f}: not in artifact (try --list)"); continue
            ck = torch.load(hits[0], map_location="cpu")
            if isinstance(ck, dict):                    # unwrap common checkpoint layouts
                for k in ("model_ema", "ema", "model", "state_dict"):
                    if k in ck and isinstance(ck[k], dict):
                        ck = ck[k]; break
            ck = {k.replace("module.", "", 1): (v.half() if v.is_floating_point() else v)
                  for k, v in ck.items()}
            out = os.path.join(a.dst, name); os.makedirs(out, exist_ok=True)
            dst = os.path.join(out, f"{name}_f{f}.pth"); torch.save(ck, dst)
            print(f"{dst}: {os.path.getsize(dst)/1e6:.1f} MB")
