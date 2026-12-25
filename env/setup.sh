#!/bin/bash
# Create the project's Python environments inside the repo (WSL2 Ubuntu 24.04, Python 3.12):
#   bash env/setup.sh        -> .venv      training, simulation, rendering, design search (exact versions)
#   bash env/setup.sh cad    -> .venv-cad  CadQuery, only for exporting legacy hood designs to STEP
#   bash env/setup.sh legacy -> .venv plus torch + Stable-Baselines3 for the old CPU trainer (catch/legacy/, ~6 GB)
#   bash env/setup.sh blenderproc -> .venv-blenderproc, Blender in .cache/blender and CC0 Poly Haven assets in
#                               .cache/assets/haven (indoor HDRIs, indoor/plaster/fabric textures, props) for scripts/cameras/
#   bash env/setup.sh orcaslicer -> OrcaSlicer 2.5.4 (run headless as a CLI) in .cache/orcaslicer, with the desktop
#                               libraries WSL lacks unpacked beside it, for scripts/design/slice_mass.py (no sudo)
# Needs these system packages once: sudo apt install -y python3-venv python3-pip libegl1 libgl1-mesa-dri
# The GPU driver comes from Windows: install no NVIDIA driver inside WSL. CUDA comes with the pip packages.
set -e
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"
if [ "$1" = orcaslicer ]; then
    O=.cache/orcaslicer; mkdir -p $O/deb $O/hostlib/ffmpeg
    A=OrcaSlicer_Linux_AppImage_Ubuntu2404_V2.5.4.AppImage
    curl -fL -o $O/$A https://github.com/OrcaSlicer/OrcaSlicer/releases/download/v2.5.4/$A
    echo "aea86c5739040cec064a9e39b60ed3ac2eaa9e8955d2f5a72a2dc021cb91f594  $O/$A" | sha256sum -c
    chmod +x $O/$A && (cd $O && ./$A --appimage-extract > /dev/null) && rm $O/$A
    (cd $O/deb && apt-get download libaspell15 libenchant-2-2 libevdev2 libgstreamer-gl1.0-0 libgstreamer-plugins-base1.0-0 \
        libgudev-1.0-0 libharfbuzz-icu0 libhunspell-1.7-0 libhyphen0 libjavascriptcoregtk-4.1-0 libmanette-0.2-0 \
        libmspack0t64 libopengl0 liborc-0.4-0t64 libsecret-1-0 libsoup-3.0-0 libwayland-server0 libwebkit2gtk-4.1-0 \
        libwebpdemux2 libwebpmux3 libxslt1.1)
    for f in $O/deb/*.deb; do dpkg -x "$f" $O/hostlib; done; rm -r $O/deb
    F=ffmpeg-n7.1.5-12-g1fdbca85aa-linux64-lgpl-shared-7.1      # Ubuntu 24.04 ships FFmpeg 6; the AppImage wants 7
    curl -fL -o $O/$F.tar.xz https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-07-31-14-10/$F.tar.xz
    echo "f5f0ad52c6ee28a222eb10838c231469a10ad325f84063d3bc0aadf08164b3ec  $O/$F.tar.xz" | sha256sum -c
    tar xf $O/$F.tar.xz -C $O && cp -a $O/$F/lib/*.so* $O/hostlib/ffmpeg/ && rm -r $O/$F $O/$F.tar.xz
    echo "done: python scripts/design/slice_mass.py <cup.stl or design.json>"; exit 0
fi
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
