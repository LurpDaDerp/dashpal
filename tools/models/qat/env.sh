# Source this file before running the QAT tools (track T9). It fixes the interpreters and keeps every cache inside dashpal.
DP=/home/lurpd/dev/dashpal
export QAT_TOOLS=$DP/tools/models/qat
export QAT_BUILD=$DP/build_models/qat
# TFLite, T1's quantiser and Vela
export PY_TF=$DP/.venv-models/bin/python
# PyTorch (cu130): gaze-deploy's interpreter, used read-only (nothing is installed into it, nothing is written next to it).
export PY_TORCH=/home/lurpd/DevelopmentWSL2/gaze-deploy/.venv/bin/python
export MEMCAP=/home/lurpd/DevelopmentWSL2/gaze-2/outputs/memcap/memcap.sh
export GPU_LOCK=/home/lurpd/DevelopmentWSL2/gaze-deploy/runs/gpu.lock
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$QAT_BUILD/cache
export TORCH_HOME=$QAT_BUILD/cache/torch
export TRITON_CACHE_DIR=$QAT_BUILD/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$QAT_BUILD/cache/inductor
export CUDA_CACHE_PATH=$QAT_BUILD/cache/nv
export MPLCONFIGDIR=$QAT_BUILD/cache/mpl
export TF_CPP_MIN_LOG_LEVEL=2
unset VIRTUAL_ENV PYTHONPATH
