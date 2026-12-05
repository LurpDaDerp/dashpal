#!/usr/bin/env python3
"""Generate firmware/we2/mpgraph/src/mpg_tables.c: the data tables of the pure-C MediaPipe graph library.

Sources (all read-only):
- the MediaPipe task file (models/face_landmarker.task): member geometry_pipeline_metadata_landmarks.binarypb gives the
  canonical mesh (468 vertices, cm, y up, z out of the face) and the 33 weighted Procrustes landmarks of the geometry
  pipeline (protobuf wire format decoded here, no protobuf package needed);
- the canonical mesh .obj (MediaPipe canonical_face_model.obj, as gaze-deploy's dms/head.py reads it) for the rigid mesh fit
  that gives gaze-deploy's validity residual; its 200-vertex rigid subset is rebuilt here with the rules of dms/head.py
  rigid_mask() (constants copied below);
- the 98 gaze-model token landmarks in gaze-deploy's order (gaze2/landmarks.py), parsed from the source text with ast (the
  module itself imports mediapipe and cv2, so it is not imported).

Run:
  .venv/bin/python tools/mpgraph/gen_tables.py --task models/face_landmarker.task --obj <canonical_face_model.obj> \
      --tokens-src <gaze2/landmarks.py> --out firmware/we2/mpgraph/src/mpg_tables.c
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import struct
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_MEMBER = "geometry_pipeline_metadata_landmarks.binarypb"

# dms/head.py rigid_mask() constants (gaze-deploy): eyebrow landmarks, eye corners kept, region rules
BROWS = (46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336)
EYE_CORNERS4 = (33, 133, 263, 362)


# ------------------------------------------------------------------------------------------------ protobuf wire format
def _varint(b: bytes, i: int):
    v = 0
    s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return v, i


def parse_message(b: bytes):
    """-> list of (field number, wire type, value); value is int (varint / fixed) or bytes (length-delimited)."""
    out = []
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        elif wt == 2:
            n, i = _varint(b, i)
            v = b[i:i + n]
            i += n
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"wire type {wt}")
        out.append((f, wt, v))
    return out


def decode_geometry(blob: bytes):
    """GeometryPipelineMetadata: 1 canonical_mesh (Mesh3d: 1 vertex_type, 2 primitive_type, 3 packed float vertex_buffer,
    4 packed uint32 index_buffer), 2 repeated procrustes_landmark_basis (1 landmark_id, 2 weight), 3 input_source."""
    verts, idx, basis = [], [], []
    for f, wt, v in parse_message(blob):
        if f == 1 and wt == 2:
            for f2, wt2, v2 in parse_message(v):
                if f2 == 3:
                    verts += list(struct.unpack(f"<{len(v2) // 4}f", v2)) if wt2 == 2 else [struct.unpack("<f", v2)[0]]
                elif f2 == 4:
                    if wt2 == 2:
                        j = 0
                        while j < len(v2):
                            x, j = _varint(v2, j)
                            idx.append(x)
                    else:
                        idx.append(v2)
        elif f == 2 and wt == 2:
            lid, w = 0, 0.0
            for f2, wt2, v2 in parse_message(v):
                if f2 == 1:
                    lid = v2
                elif f2 == 2:
                    w = struct.unpack("<f", v2)[0]
            basis.append((lid, w))
    vb = np.array(verts, np.float32).reshape(-1, 5)          # VERTEX_PT: x, y, z, u, v
    return vb[:, :3], np.array(idx, np.int64), basis


def load_obj(path: Path):
    v = np.array([[float(t) for t in ln.split()[1:4]] for ln in path.read_text().splitlines() if ln.startswith("v ")])
    assert v.shape == (468, 3), v.shape
    return v


def rigid_mask(canon_cm: np.ndarray):
    """dms/head.py rigid_mask() on the canonical mesh in cm (y up)."""
    x, y = canon_cm[:, 0], canon_cm[:, 1]
    jaw = y < -2.3
    eye = np.zeros(468, bool)
    for cx in (-3.155, 3.155):
        eye |= ((x - cx) / 2.0) ** 2 + ((y - 2.62) / 1.15) ** 2 < 1.0
    d = np.linalg.norm(canon_cm[:, None, :2] - canon_cm[None, list(BROWS), :2], axis=-1).min(1)
    m = ~(jaw | eye | (d < 0.9))
    m[list(EYE_CORNERS4)] = True
    return m


def token_landmarks(src: Path):
    """MODEL_LANDMARKS = RIGHT_EYE + RIGHT_IRIS + RIGHT_BROW + LEFT_EYE + LEFT_IRIS + LEFT_BROW + RIGID from the source text."""
    tree = ast.parse(src.read_text())
    lists = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                lists[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    order = ["RIGHT_EYE", "RIGHT_IRIS", "RIGHT_BROW", "LEFT_EYE", "LEFT_IRIS", "LEFT_BROW", "RIGID"]
    toks = []
    for k in order:
        toks += list(lists[k])
    assert len(toks) == 98, len(toks)
    return toks


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fmt_floats(a, per=6):
    s = [f"{float(v)!r}f" if np.isfinite(v) else "NAN" for v in np.asarray(a, np.float32).astype(np.float64).ravel()]
    s = [x if ("." in x or "e" in x or x == "NAN") else x.replace("f", ".0f") for x in s]
    return ",\n".join("    " + ", ".join(s[i:i + per]) for i in range(0, len(s), per))


def fmt_ints(a, per=16):
    s = [str(int(v)) for v in np.asarray(a).ravel()]
    return ",\n".join("    " + ", ".join(s[i:i + per]) for i in range(0, len(s), per))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=Path, default=ROOT / "models" / "face_landmarker.task")
    ap.add_argument("--obj", type=Path, required=True, help="MediaPipe canonical_face_model.obj (the file gaze-deploy's dms/head.py reads)")
    ap.add_argument("--tokens-src", type=Path, required=True, help="gaze-deploy gaze2/landmarks.py (read as text)")
    ap.add_argument("--out", type=Path, default=ROOT / "firmware" / "we2" / "mpgraph" / "src" / "mpg_tables.c")
    a = ap.parse_args()

    task_bytes = a.task.read_bytes()
    blob = zipfile.ZipFile(a.task).read(GEOMETRY_MEMBER)
    canon, tri, basis = decode_geometry(blob)
    assert canon.shape == (468, 3), canon.shape
    assert len(basis) == 33, len(basis)
    w468 = np.zeros(468, np.float32)
    for lid, w in basis:
        w468[lid] = w
    obj_bytes = a.obj.read_bytes()
    obj = load_obj(a.obj)
    obj_vs_pb = float(np.abs(obj - canon.astype(np.float64)).max())
    rig = rigid_mask(obj)
    rigid_idx = np.flatnonzero(rig)
    assert len(rigid_idx) == 200, len(rigid_idx)
    mesh_mm = obj * np.array([10.0, -10.0, -10.0])           # dms/head.py MESH: repo head frame, mm
    toks = token_landmarks(a.tokens_src)

    out = []
    out.append("/* Generated by tools/mpgraph/gen_tables.py - do not edit by hand.\n"
               f" * task file sha256 {sha(task_bytes)} ({a.task.name}), member {GEOMETRY_MEMBER} sha256 {sha(blob)}\n"
               f" * canonical mesh .obj sha256 {sha(obj_bytes)}; max |obj - binarypb| vertex difference {obj_vs_pb:.3g} cm\n"
               f" * token order from {a.tokens_src.name} (MODEL_LANDMARKS, 98 entries) */")
    out.append('#include "mpg_tables.h"\n')
    out.append("/* geometry pipeline canonical mesh (binarypb VERTEX_PT positions), cm, y up, z out of the face: x0, y0, z0, x1, ... */")
    out.append(f"const float mpg_canonical_mesh[MPG_NUM_MESH * 3] = {{\n{fmt_floats(canon)}\n}};\n")
    out.append("/* Procrustes basis: landmark ids and weights (binarypb procrustes_landmark_basis order) */")
    out.append(f"const uint16_t mpg_procrustes_idx[MPG_NUM_PROCRUSTES] = {{\n{fmt_ints([b[0] for b in basis])}\n}};")
    out.append(f"const float mpg_procrustes_w[MPG_NUM_PROCRUSTES] = {{\n{fmt_floats([b[1] for b in basis])}\n}};\n")
    out.append("/* rigid mesh-fit model (gaze-deploy dms/head.py MESH: canonical_face_model.obj x (10, -10, -10), mm) at the 200 rigid\n"
               " * vertices of rigid_mask(), ascending landmark order: x, y, z per vertex */")
    out.append(f"const uint16_t mpg_rigid_idx[MPG_NUM_RIGID] = {{\n{fmt_ints(rigid_idx)}\n}};")
    out.append(f"const float mpg_rigid_mesh_mm[MPG_NUM_RIGID * 3] = {{\n{fmt_floats(mesh_mm[rigid_idx])}\n}};\n")
    out.append("/* gaze model tokens: landmark index of token k (gaze-deploy gaze2/landmarks.py MODEL_LANDMARKS) */")
    out.append(f"const uint16_t mpg_token_idx[MPG_NUM_TOKENS] = {{\n{fmt_ints(toks)}\n}};")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}: mesh 468, procrustes 33 (weight sum {float(w468.sum()):.4f}), rigid {len(rigid_idx)}, tokens {len(toks)}, "
          f"triangles {len(tri) // 3}, obj vs binarypb {obj_vs_pb:.3g} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
