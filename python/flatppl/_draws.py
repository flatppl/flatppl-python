"""Store each draw trace contiguously in a compressed SafeTensors block."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from safetensors.numpy import load, save

type Array = npt.NDArray[Any]
type Block = dict[str, Any]
_LIMIT = 256 * 1024**2


def _tiles(a: Array, cap: int) -> Iterator[Array]:
    """Split outside the largest inner slice that fits, keeping the draw axis last."""
    if math.prod(a.shape[:-1]) <= cap:
        yield a
        return
    axis = 0
    while math.prod(a.shape[axis + 1 : -1]) > cap:
        axis += 1
    step = cap // math.prod(a.shape[axis + 1 : -1])
    for outer in np.ndindex(a.shape[:axis]):
        for i in range(0, a.shape[axis], step):
            yield a[(*(slice(j, j + 1) for j in outer), slice(i, i + step))]


def pack(
    values: dict[str, Array],
    fields: int,
    n: int,
    prefix: str,
    members: dict[str, bytes],
) -> list[Block]:
    """Keep small runs together and index the shapes of wide tensor slices."""
    cap = max(1, min(64, (16 * 1024**2) // (8 * n)))
    wide = sum(a.size // n for a in list(values.values())[:fields]) > cap
    blocks: list[Block] = []
    batch: dict[str, Array] = {}
    codec = pa.Codec("zstd", compression_level=3)

    def flush() -> None:
        if not batch:
            return
        data = save(batch)
        blocks.append(
            dict(
                size=len(data), shapes={k: list(v.shape[:-1]) for k, v in batch.items()}
            )
        )
        members[f"{prefix}/{len(blocks)}.safetensors.zst"] = codec.compress(
            data, asbytes=True
        )
        batch.clear()

    for index, (key, array) in enumerate(values.items()):
        if wide and index == fields:
            flush()
        for tile in _tiles(np.moveaxis(array, 0, -1), cap):
            if (
                key in batch
                or sum(a.size for a in batch.values()) + tile.size > cap * n
            ):
                flush()
            batch[key] = np.ascontiguousarray(tile)
    flush()
    return blocks


def shape(dims: list[int]) -> tuple[int, ...]:
    """Reject invalid axes before constructing a view."""
    if any(type(d) is not int or d < 0 for d in dims):
        raise ValueError("invalid draw shape")
    return tuple(dims)


def unpack(data: bytes, block: Block, n: int) -> dict[str, Array]:
    """Decode one bounded frame and compare its header with the run index."""
    size = block["size"]
    if type(size) is not int or not 8 <= size <= _LIMIT:
        raise ValueError("invalid draw block size")
    raw = pa.decompress(data, decompressed_size=size, codec="zstd", asbytes=True)
    tensors = cast(dict[str, Array], load(raw))
    if tensors.keys() != block["shapes"].keys():
        raise ValueError("draw block keys do not match index")
    for key, a in tensors.items():
        if a.shape != (*shape(block["shapes"][key]), n) or a.dtype not in (
            np.float64,
            np.int32,
        ):
            raise ValueError(f"invalid draw tensor {key}")
    return tensors


def shapes(layout: Block) -> dict[str, tuple[int, ...]]:
    """Index the original shapes before any block splits."""
    if "fields" in layout or "elems" in layout:
        children = layout["fields"].values() if "fields" in layout else layout["elems"]
        return {key: dims for item in children for key, dims in shapes(item).items()}
    dims = shape(layout["dims"])
    return {layout[k]: dims for k in ("tensor", "imaginary") if k in layout}


def arrays(result: Block, prefix: str, members: dict[str, bytes]) -> dict[str, Array]:
    """Join contiguous pieces before restoring each model axis in the caller."""
    n = result["rows"]
    expected = shapes(result["layout"])
    parts: dict[str, list[Array]] = {}
    for i, block in enumerate(result["blocks"], 1):
        tensors = unpack(members.pop(f"{prefix}/{i}.safetensors.zst"), block, n)
        for key, a in tensors.items():
            parts.setdefault(key, []).append(a)
    out: dict[str, Array] = {}
    for key, pieces in parts.items():
        dims = expected.get(key, ())
        if any(a.ndim != len(dims) + 1 for a in pieces):
            raise ValueError(f"wrong rank for {key}")
        if len(pieces) == 1:
            if pieces[0].shape[:-1] != dims:
                raise ValueError(f"wrong shape for {key}")
            out[key] = np.moveaxis(pieces[0], -1, 0)
        else:
            if any(a.dtype != np.float64 or a.ndim < 2 for a in pieces):
                raise ValueError("invalid split tensor")
            out[key] = np.concatenate([a.reshape(-1, n) for a in pieces]).T
    return out
