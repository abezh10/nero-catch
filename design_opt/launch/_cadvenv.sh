set -e
python3 -m venv ~/venvs/cad
source ~/venvs/cad/bin/activate
pip install -q --upgrade pip
pip install -q cadquery trimesh scipy matplotlib
python -c "import cadquery; print('cadquery', cadquery.__version__)"
