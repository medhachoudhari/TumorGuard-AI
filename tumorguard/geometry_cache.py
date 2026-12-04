"""Small in-process cache for POST /geometry/analyze.

Why this is safe: `analyze_mask` is deterministic and read-only, so identical inputs give an identical report.
The key covers everything that can change the result: the exact bytes of the uploaded file, the connectivity, the
fully-resolved config (every threshold), the filename (it is echoed in the report) and the voxel limit. A hit
therefore returns what a recompute would have returned. Nothing is cached on failure, and the cache holds
finished reports only, never masks or MRI data. Entries are returned as deep copies.

The `timing_s` block inside a cached report describes the ORIGINAL computation; the endpoint reports a hit
through the `X-TumorGuard-Cache` response header instead of altering the report body.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from tumorguard.geometry import GeometryConfig

_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(file_digest: str, cfg: GeometryConfig, filename: Optional[str], max_voxels: int) -> str:
    payload = json.dumps(
        {"file": file_digest, "cfg": dataclasses.asdict(cfg), "filename": filename, "max_voxels": int(max_voxels)},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GeometryCache:
    def __init__(self, max_entries: int = 16):
        self.max_entries = max(0, int(max_entries))
        self._d: "OrderedDict[str, dict]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            v = self._d.get(key)
            if v is None:
                self.misses += 1
                return None
            self._d.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(v)

    def put(self, key: str, report: dict) -> None:
        if self.max_entries == 0:
            return
        snap = copy.deepcopy(report)
        with self._lock:
            self._d[key] = snap
            self._d.move_to_end(key)
            while len(self._d) > self.max_entries:
                self._d.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.hits = self.misses = 0
