#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
python -c "import scipy, matplotlib; print('catch venv: scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)"
python -c "import cadquery" 2>&1 | tail -1
ls -d "$ROOT"/.venv*
