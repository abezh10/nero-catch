#!/bin/bash
# Create the project's Python environments inside the repo (WSL2 Ubuntu 24.04, Python 3.12):
#   bash env/setup.sh        -> .venv      training, simulation, rendering, design search (exact versions)
#   bash env/setup.sh cad    -> .venv-cad  CadQuery, only for exporting legacy hood designs to STEP
#   bash env/setup.sh legacy -> .venv plus torch + Stable-Baselines3 for the old CPU trainer (catch/legacy/, ~6 GB)
#   bash env/setup.sh blenderproc -> .venv-blenderproc, Blender in .cache/blender and CC0 Poly Haven assets in
#                               .cache/assets/haven (indoor HDRIs, indoor/plaster/fabric textures, props) for scripts/cameras/
# Needs these system packages once: sudo apt install -y python3-venv python3-pip libegl1 libgl1-mesa-dri
# The GPU driver comes from Windows: install no NVIDIA driver inside WSL. CUDA comes with the pip packages.
set -e
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"
VENV=.venv; REQ="-r requirements.txt"
if [ "$1" = cad ]; then VENV=.venv-cad; REQ="-r env/requirements-cad.txt"; fi
if [ "$1" = legacy ]; then REQ="-r requirements.txt -r env/requirements-legacy.txt"; fi
if [ "$1" = blenderproc ]; then VENV=.venv-blenderproc; REQ="blenderproc==2.8.0"; fi
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/pip" install $REQ
if [ "$1" = blenderproc ]; then
    BP="$VENV/bin/blenderproc"; A=.cache/assets/haven; mkdir -p .cache
    B=blender-4.2.1-linux-x64   # from a blender.org mirror: download.blender.org refuses scripted downloads
    if [ ! -d .cache/blender/$B ]; then
        mkdir -p .cache/blender
        curl -fL -A "Mozilla/5.0" -o .cache/blender/$B.tar.xz https://mirrors.ocf.berkeley.edu/blender/release/Blender4.2/$B.tar.xz
        echo "be0fbaa0c1e52d4552023220b4c67351efbb707cac49bb381fcbee2182447005  .cache/blender/$B.tar.xz" | sha256sum -c
        tar xf .cache/blender/$B.tar.xz -C .cache/blender && rm .cache/blender/$B.tar.xz
    fi
    echo 'import blenderproc as bproc' > .cache/bp_install.py      # first run installs BlenderProc's packages in Blender
    "$BP" run --custom-blender-path .cache/blender/$B .cache/bp_install.py && rm .cache/bp_install.py
    "$BP" download haven "$A" --types hdris --categories indoor --resolution 2k     # one category per call: the
    for c in indoor plaster fabric; do "$BP" download haven "$A" --types textures --categories $c --resolution 1k; done
    for c in furniture decorative containers electronics appliances; do             # API intersects a list
        "$BP" download haven "$A" --types models --categories $c --resolution 1k; done
fi
echo "done: source $VENV/bin/activate"
