# Deploy directly on Hugging Face (no GitHub, no local weight upload)

The Space needs only three files. At start-up `app.py` downloads the checkpoints from
your Weights & Biases artifacts (`ckpt-<model>`), so you never upload `.pth` files.

1. **Create the Space.** huggingface.co → New Space.
   Name `steel-defect-detection`, short description
   `Steel strip defect segmentation (IITM BSDA2001P)`, license `mit`,
   **SDK Gradio → template Blank**, hardware CPU basic, visibility **Public** → Create Space.
2. **Upload the files.** Files tab → Add file → Upload files: `app.py`,
   `requirements.txt`, `README.md` (replace the files the template created) → Commit.
   Optional: an `examples/` folder with 2-3 strip images.
3. **Add the W&B settings.** Space → Settings → Variables and secrets:

   | Type | Name | Value |
   | --- | --- | --- |
   | Secret | `WANDB_API_KEY` | your key from wandb.ai/authorize |
   | Variable | `DEMO_MODELS` | `probe_x15` (optional; this is the default) |

   The W&B project (`24f3004430-iit-madras-foundation/24f3004430-t32026`) is already the default in `app.py`.
   **Do not create a variable named `WANDB_PROJECT`**: W&B reserves that name and crashes
   on a value containing `/`. If you already added one, delete it. To point at a different
   project, use `ARTIFACT_PROJECT` instead.
   Saving a setting restarts the Space.
   **ZeroGPU (optional, needs a PRO plan):** Space → Settings → Space hardware → ZeroGPU.
   `app.py` already supports it: only `gpu_predict` runs on the GPU, so predictions take
   seconds and the flip option can stay on. With a GPU you can also load more models,
   e.g. `DEMO_MODELS` = `probe_x15,effb3_fpn` (the artifacts `ckpt-<model>` must exist).
4. **Wait for the build.** Logs tab → "Running". The first start also downloads the
   checkpoints, so it takes a few minutes.
5. **Test.** Upload a strip image and press **Detect defects**. Check your name and ID
   in the title and footer.
6. **Submit** the Space URL (`https://huggingface.co/spaces/<username>/steel-defect-detection`)
  .

If the Logs show "Invalid project name", delete any `WANDB_PROJECT` variable in the Space settings.
If the Logs show "missing keys", the architecture list at the top of `app.py` differs from
the checkpoint: edit it and commit again. If they show an artifact error, check
the project name, the key, and that the artifact is named `ckpt-probe_x15`.

Local alternative: `python package_weights.py --project 24f3004430-iit-madras-foundation/24f3004430-t32026 --models probe_x15`
downloads fp16 copies into `models/`; upload that folder to the Space instead of using
the W&B settings.

## If the page stays blank

The Logs can look perfect (models loaded, `Running on local URL`) and the App tab still be
blank. Try, in this order:
1. Open the app outside the frame: Space menu (three dots) -> Embed this Space -> Direct URL.
   ZeroGPU Spaces need browser cookies; a blank embedded view often works fine on the direct URL
   (also try another browser, or allow third-party cookies for huggingface.co).
2. Add the Space variable `SAFE_UI` = `1` (Settings -> Variables and secrets). `app.py` then
   shows a plain interface with no theme or custom layout. Remove the variable to go back.
3. Open the browser console (F12 -> Console) and note the red errors.
