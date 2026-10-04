#!/usr/bin/env python3
"""Pack the firmware's model files into the image of the ``models`` flash partition.

Layout (little-endian; read by firmware/xiao_esp32s3_sense/main/models_store.c):
    header  64 B : magic "DMSM", uint32 version 1, uint32 count, uint32 header_size 64,
                   uint32 entry_size 64, uint32 total_size, 40 B reserved
    entries 64 B : char name[32] (the first 31 bytes of the file name), uint32 offset (from the partition start), uint32 size, sha256[:24]
    data         : each file 16-byte aligned
Default output: firmware/release/models_partition.bin, flashed at MODELS_OFFSET (partitions.csv).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "firmware/xiao_esp32s3_sense/models"
DEFAULT_FILES = ("face_detector_compact.tflite", "face_detector_compact.norm", "face_landmarks_compact.tflite", "face_landmarks_compact.norm", "eye_landmarks_compact.tflite",
                 "eye_landmarks_compact.norm", "egaze_eye_int8.tflite", "egaze_head.bin", "behavior_int8.tflite", "bench_face.rgb565")
PARTITIONS = ROOT / "firmware/xiao_esp32s3_sense/partitions.csv"


def partition_geometry(name: str = "models") -> tuple[int, int]:
    for line in PARTITIONS.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and parts[0] == name:
            return int(parts[3], 0), int(parts[4], 0)
    raise RuntimeError(f"partition {name!r} not in {PARTITIONS}")


def pack(files: list[Path]) -> tuple[bytes, list[dict]]:
    header_size, entry_size = 64, 64
    data_start = header_size + entry_size * len(files)
    data_start = (data_start + 15) & ~15
    blobs, entries, offset = [], [], data_start
    # A name is stored in at most 31 bytes; the firmware (models_store.c) matches a longer name on
    # those 31 bytes, so two names must never share them.
    stored = [f.name.encode()[:31] for f in files]
    if len(set(stored)) != len(stored):
        raise SystemExit(f"model file names collide in their first 31 bytes: {[f.name for f in files]}")
    for f in files:
        raw = f.read_bytes()
        digest = hashlib.sha256(raw).digest()
        name = f.name.encode()[:31]
        entries.append({"name": f.name, "offset": offset, "size": len(raw), "sha256": digest.hex(), "name_bytes": name, "digest": digest})
        blobs.append((offset, raw))
        offset += (len(raw) + 15) & ~15
    total = offset
    out = bytearray(total)
    struct.pack_into("<4sIIIII", out, 0, b"DMSM", 1, len(files), header_size, entry_size, total)
    for i, e in enumerate(entries):
        struct.pack_into("<32sII24s", out, header_size + i * entry_size, e["name_bytes"], e["offset"], e["size"], e["digest"][:24])
    for off, raw in blobs:
        out[off:off + len(raw)] = raw
    return bytes(out), [{k: v for k, v in e.items() if k not in ("name_bytes", "digest")} for e in entries]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS)
    parser.add_argument("--files", nargs="*", default=list(DEFAULT_FILES))
    parser.add_argument("--output", type=Path, default=ROOT / "firmware/release/models_partition.bin")
    args = parser.parse_args()
    files = [args.models_dir / f for f in args.files]
    for f in files:
        if not f.is_file():
            raise SystemExit(f"missing {f}")
    image, entries = pack(files)
    offset, size = partition_geometry()
    if len(image) > size:
        raise SystemExit(f"image {len(image):,} bytes exceeds the models partition ({size:,} bytes at 0x{offset:X})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(image)
    index = {"partition_offset": f"0x{offset:X}", "partition_size": size, "image_bytes": len(image),
             "image_sha256": hashlib.sha256(image).hexdigest(), "entries": entries}
    args.output.with_suffix(".json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {args.output} ({len(image):,} of {size:,} bytes; flash at 0x{offset:X})")
    for e in entries:
        print(f"  {e['name']:36s} {e['size']:>9,} B @ +0x{e['offset']:X}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
