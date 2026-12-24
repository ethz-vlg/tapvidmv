"""The one idempotent repair pass over freshly downloaded bucket exports.

Run after every download, before anything else:

    python tapvidmv/scripts/fix_bucket_exports.py pace

One repair: the benchmark contract is float32, and some exports ship
float64 tracks, queries, intrinsics, or extrinsics.

Idempotent: a second run finds the contract satisfied and does nothing.
"""
import sys
import numpy as np
from pathlib import Path

converted = 0
for ds in sys.argv[1:]:
    root = Path("tapvidmv_dataset") / ds
    for sequence_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (sequence_dir / "tracks_xyz.npy").exists():
            continue
        paths = [sequence_dir / "tracks_xyz.npy", sequence_dir / "queries_xytv.npy"]
        for view_dir in sorted((d for d in sequence_dir.iterdir() if d.is_dir() and d.name.isdigit()),
                               key=lambda d: int(d.name)):
            paths += [view_dir / "extrinsics_w2c.npy", view_dir / "intrinsics.npy"]
        touched = False
        for path in paths:
            array = np.load(path)
            if array.dtype == np.float32:
                continue
            tmp = path.with_suffix(path.suffix + ".part")
            with open(tmp, "wb") as handle:  # a handle stops np.save appending .npy
                np.save(handle, array.astype(np.float32))
            tmp.replace(path)
            touched = True
        if touched:
            print(f"fixed {sequence_dir.name}")
            converted += 1
print(f"converted {converted} sequences")
