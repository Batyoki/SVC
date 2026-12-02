"""One HDF5 file per episode: nested arrays plus JSON attributes (config, seeds, git hash, DR draw)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def write_episode(path: str | Path, arrays: dict, attrs: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # write then rename: a job killed mid-write (wall time) must not leave a file that looks finished
    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        for k, v in _flatten(arrays).items():
            v = np.asarray(v)
            comp = "gzip" if v.dtype == np.uint8 and v.ndim >= 3 else None
            f.create_dataset(k, data=v, compression=comp)
        f.attrs["meta"] = json.dumps(attrs, default=_jsonable)
    os.replace(tmp, path)


def read_episode(path: str | Path, keys: list[str] | None = None) -> tuple[dict, dict]:
    arrays = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and (keys is None or any(name.startswith(k) for k in keys)):
                arrays[name] = obj[()]
        f.visititems(visit)
        attrs = json.loads(f.attrs["meta"])
    return arrays, attrs
