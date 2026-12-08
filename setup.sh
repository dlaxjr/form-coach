#!/usr/bin/env bash
# Form Coach setup / repair. Safe to re-run: only rebuilds what is missing or broken.
#   bash /home/box/form-coach/setup.sh          # check + repair
#   bash /home/box/form-coach/setup.sh --force  # rebuild the venv from scratch
set -euo pipefail
FC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$FC/venv"
MODEL="$FC/models/pose_landmarker_heavy.task"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
PKGS="mediapipe==1.3.0 opencv-python-headless==5.1.0.95 numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 reportlab==5.1.3"

echo "== system tools"
need=()
command -v python3 >/dev/null || need+=(python3)
python3 -c "import venv, ensurepip" 2>/dev/null || need+=(python3-venv)
command -v ffmpeg >/dev/null || need+=(ffmpeg)
command -v pdftoppm >/dev/null || need+=(poppler-utils)
if ((${#need[@]})); then
  echo "installing: ${need[*]}"
  sudo apt-get update -qq && sudo apt-get install -y -qq "${need[@]}"
fi

if [[ "${1:-}" == "--force" ]]; then rm -rf "$VENV"; fi

echo "== python venv ($VENV)"
check() { "$VENV/bin/python" -c "import mediapipe, cv2, numpy, scipy, matplotlib, reportlab; from mediapipe.tasks.python import vision" 2>/dev/null; }
if ! check; then
  rm -rf "$VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  if ! "$VENV/bin/pip" install -q $PKGS; then
    echo "pinned versions failed; installing latest"
    "$VENV/bin/pip" install -q mediapipe opencv-python-headless numpy scipy matplotlib reportlab
  fi
  check || { echo "venv check failed"; exit 1; }
fi

echo "== model"
mkdir -p "$FC/models"
if [[ ! -s "$MODEL" ]] || (( $(stat -c %s "$MODEL") < 20000000 )); then
  curl -fsSL -o "$MODEL.part" "$MODEL_URL" && mv "$MODEL.part" "$MODEL"
fi

"$VENV/bin/python" -c "import mediapipe, cv2; print('mediapipe', mediapipe.__version__, '| opencv', cv2.__version__)"
ls -la "$MODEL"
echo "OK. Run: $VENV/bin/python $FC/formcheck.py <video> --out <dir>"
