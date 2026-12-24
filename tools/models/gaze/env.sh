# Source this file before running the gaze model tools. It fixes the interpreters and keeps every cache inside dashpal.
DP=/home/lurpd/dev/dashpal
export GZ_TOOLS=$DP/tools/models/gaze
export GZ_BUILD=$DP/build_models/gaze
# TFLite, ai-edge-quantizer and Vela
export PY_TF=$DP/.venv-models/bin/python
# PyTorch (cu130) for the reference forward pass and QAT: gaze-deploy's interpreter, used read-only.
export PY_TORCH=/home/lurpd/DevelopmentWSL2/gaze-deploy/.venv/bin/python
export MEMCAP=/home/lurpd/DevelopmentWSL2/gaze-2/outputs/memcap/memcap.sh
export GPU_LOCK=/home/lurpd/DevelopmentWSL2/gaze-deploy/runs/gpu.lock
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$GZ_TOOLS
export XDG_CACHE_HOME=$GZ_BUILD/cache
export TORCH_HOME=$GZ_BUILD/cache/torch
export TRITON_CACHE_DIR=$GZ_BUILD/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$GZ_BUILD/cache/inductor
export CUDA_CACHE_PATH=$GZ_BUILD/cache/nv
export MPLCONFIGDIR=$GZ_BUILD/cache/mpl
export TF_CPP_MIN_LOG_LEVEL=2
unset VIRTUAL_ENV
