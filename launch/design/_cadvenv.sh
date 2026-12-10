#!/bin/bash
# CadQuery environment for STEP/STL export of the legacy hood designs: .venv-cad/ in the repo (see env/setup.sh).
bash "$(dirname "$(readlink -f "$0")")/../../env/setup.sh" cad
