ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 python gallery/_build/render_designs.py "$@"
