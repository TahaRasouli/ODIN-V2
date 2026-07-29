#!/bin/bash
# Rebuilds the closed-loop simulation venv from scratch (previously at /tmp/odin-sim, wiped
# by a system reboot). A flat `pip install -r` alone can't reproduce this reliably -- several
# steps below encode fixes for real install failures hit while building it the first time.
# See nuplan_devkit_requirements.txt / requirements_sim_extra.txt for the package lists this
# script installs.
set -e

ODIN_SIM_ROOT=/tmp/odin-sim
NUPLAN_SRC=/tmp/nuplan-devkit-src
ODIN_PLAN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$ODIN_SIM_ROOT/.cache"
export XDG_CACHE_HOME="$ODIN_SIM_ROOT/.cache"
export TORCH_HOME="$ODIN_SIM_ROOT/.cache/torch"
export HF_HOME="$ODIN_SIM_ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$ODIN_SIM_ROOT/.cache/huggingface/transformers"
export PIP_CACHE_DIR="$ODIN_SIM_ROOT/.cache/pip"

python3.10 -m venv "$ODIN_SIM_ROOT/venv"
source "$ODIN_SIM_ROOT/venv/bin/activate"

# pip<24.1 for the WHOLE session: hydra-core==1.1.0rc1 depends on omegaconf==2.1.0rc1, which
# has malformed PEP440 metadata ("PyYAML>=5.1.*") that pip>=24.1 rejects outright with
# "No matching distribution found". pip itself suggests this exact workaround.
pip install --quiet "pip<24.1" setuptools wheel

git clone https://github.com/motional/nuplan-devkit.git "$NUPLAN_SRC"
git -C "$NUPLAN_SRC" checkout nuplan-devkit-v1.2

cp "$ODIN_PLAN_DIR/nuplan_devkit_requirements.txt" "$NUPLAN_SRC/requirements.txt"

# Pin numpy explicitly FIRST so pip's resolver has no room to backtrack to an ancient,
# Python-3.10-incompatible version while satisfying other packages' constraints.
pip install --quiet numpy==1.23.4
pip install -r "$NUPLAN_SRC/requirements.txt"

# --no-deps is critical: without it, setup.py's own dependency resolution can re-pull
# nuplan-devkit's old torch pins. Editable install is also what makes the Hydra config
# YAMLs resolvable at all (they only exist in the git working tree, never in any wheel).
pip install -e "$NUPLAN_SRC" --no-deps

# --- our own model stack, on top ---
pip install pytorch-lightning==2.1.3 lightning-fabric==2.1.3
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.1.2+cu121.html
pip install torch_geometric==2.4.0

pip uninstall numpy -y
pip install "numpy<2"
pip install shapely pyquaternion
pip install tqdm rich

pip install --upgrade \
  "ipykernel>=6.29" "jupyter_server>=2.14" "pyzmq>=26" "tornado>=6.4" "setuptools==68.2.2"

# nuplan.planning.simulation.callback.timing_callback imports torch.utils.tensorboard, which
# isn't in nuplan-devkit's own requirements.txt at all (only surfaces when actually running
# a simulation, not at preprocessing/training time). tensorboard>=2.21 needs protobuf>=6.31,
# which conflicts with grpcio-tools' own protobuf<4.0 pin -- accepted tradeoff, same pattern
# as overriding nuplan's own torch pins: grpcio-tools' "submission container communication"
# feature is unused by us, tensorboard's SummaryWriter (what timing_callback actually needs)
# is not.
pip install --quiet tensorboard "protobuf>=6.31.1"

echo ""
echo "=== pip check ==="
pip check

echo ""
echo "=== go/no-go gate: Hydra simulation configs must exist on disk ==="
python3 -c "
import nuplan.planning.script, os
p = os.path.join(os.path.dirname(nuplan.planning.script.__file__), 'config', 'simulation', 'default_simulation.yaml')
assert os.path.exists(p), f'MISSING: {p} -- rebuild did not work'
print('OK:', p)
"

echo ""
echo "=== model imports ==="
cd "$(dirname "$ODIN_PLAN_DIR")" && python3 -c "
import models.local_encoder, models.global_interactor, models.ego_trajectory_head
print('model imports OK')
"

echo ""
echo "Done. Activate with: source $ODIN_SIM_ROOT/venv/bin/activate"
