"""Locations for the gaze model tools. gaze-deploy and the datasets are read here and never written; every output goes under dashpal."""
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # dashpal/tools/models/gaze
DASHPAL = HERE.parents[2]
BUILD = DASHPAL / "build_models" / "gaze"              # large intermediate files (git-ignored)
RESULTS = HERE / "results"                             # small result files kept with the tools (saved predictions, JSON)
FW_MODELS = DASHPAL / "firmware" / "we2" / "models"    # final artefacts and manifest

# Read-only sources (gaze-deploy model, split file, synthetic-view sources, landmark records)
GD = Path("/home/lurpd/DevelopmentWSL2/gaze-deploy")
GD_CKPT = GD / "runs" / "train" / "control_s0" / "model.pt"
GD_ONNX = GD / "runs" / "onnx" / "control_s0.onnx"
GD_ONNX_INT8DYN = GD / "runs" / "onnx" / "control_s0_int8dyn.onnx"
GD_SPLITS = GD / "data" / "splits.json"
GD_COLUMBIA_CACHE = GD / "cache" / "columbia"
GD_COLUMBIA_SPLIT = GD / "data_generation" / "columbia_split.json"
GD_SENSITIVITY = GD / "runs" / "m3_compute" / "sensitivity.json"
GD_DIFF = GD / "runs" / "m3_compute" / "diff.json"
CACHE_REC = GD / "cache" / "records"
DEP_REC = Path("/mnt/c/gaze-datasets/deploy/records")
GD_RECORDS_ALL = GD / "runs" / "arms" / "records_all.txt"


def out_path(p) -> Path:
    """Every write goes through here: refuses any path outside dashpal."""
    p = Path(p).resolve()
    if DASHPAL not in (p, *p.parents):
        raise RuntimeError(f"refusing to write outside dashpal: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def guard_imports():
    """gaze-deploy is installed in editable mode in the interpreter used for torch work; make sure none of its packages got imported."""
    import sys
    bad = [m for m in ("gaze2", "bench", "dms", "data", "models", "gen", "train") if m in sys.modules]
    if bad:
        raise RuntimeError(f"gaze-deploy packages imported: {bad}")
