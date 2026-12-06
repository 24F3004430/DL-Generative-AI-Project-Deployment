#!/usr/bin/env bash
# One-time: push this deployment-only repo to GitHub.
#   1. On github.com create an EMPTY repository, e.g. "steel-defect-detection-deploy"
#      (no README / .gitignore / licence).
#   2. Run:  bash setup_repo.sh https://github.com/<username>/steel-defect-detection-deploy.git
set -euo pipefail
REMOTE="${1:?usage: bash setup_repo.sh <remote-url>}"
git init -b main
git add .
git commit -m "Gradio deployment files for Hugging Face Space"
git remote add origin "$REMOTE"
git push -u origin main
echo "Done: pushed to $REMOTE"
