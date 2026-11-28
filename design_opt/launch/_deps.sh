source ~/venvs/catch/bin/activate
python -c "import scipy, matplotlib; print('catch venv: scipy', scipy.__version__, 'matplotlib', matplotlib.__version__)"
python -c "import cadquery" 2>&1 | tail -1
ls ~/venvs
