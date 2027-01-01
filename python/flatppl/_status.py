"""Signal a failed discrete result through the XLA execution status.

JAX turns a mapped conditional into a select. An IO callback cannot
participate in that transform. The error branch returns an XLA error
without consuming data or executing an IO effect in a valid call.
"""

import ctypes as c
from typing import Any

import jax

MESSAGE = "FlatPPL assertion failed or a distribution parameter is outside its declared value set"
_TARGET = "flatppl.invalid_parameter"


# Prefixes of the typed XLA FFI structures in jaxlib 0.12.0.1,
# include/xla/ffi/api/c_api.h. The handler never touches a device buffer.
class _Version(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("ext", c.c_void_p),
        ("major", c.c_int),
        ("minor", c.c_int),
    ]


class _Metadata(c.Structure):
    _fields_ = [("size", c.c_size_t), ("version", _Version)]


class _Extension(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("kind", c.c_int),
        ("next", c.c_void_p),
        ("metadata", c.POINTER(_Metadata)),
    ]


class _Error(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("ext", c.c_void_p),
        ("message", c.c_char_p),
        ("code", c.c_int),
    ]


class _Api(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("ext", c.c_void_p),
        ("version", _Version),
        ("internal", c.c_void_p),
        ("create", c.CFUNCTYPE(c.c_void_p, c.POINTER(_Error))),
    ]


class _Frame(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("ext", c.POINTER(_Extension)),
        ("api", c.POINTER(_Api)),
    ]


@c.CFUNCTYPE(c.c_void_p, c.POINTER(_Frame))
def _failure(ptr: Any) -> int | None:
    frame = ptr.contents
    if frame.ext and frame.ext.contents.kind == 1:  # XLA_FFI_Extension_Metadata
        frame.ext.contents.metadata.contents.version = frame.api.contents.version
        return None
    size = _Error.code.offset + c.sizeof(c.c_int)
    error = _Error(size, None, MESSAGE.encode(), 3)  # INVALID_ARGUMENT
    return frame.api.contents.create(c.byref(error))


for _platform in ("cpu", "CUDA", "ROCM"):
    jax.ffi.register_ffi_target(
        _TARGET,
        jax.ffi.pycapsule(_failure),  # pyright: ignore[reportUnknownMemberType]
        platform=_platform,
    )


def failed(status: jax.Array) -> jax.Array:
    """Only the failure arm calls the handler. XLA owns the error."""
    call = jax.ffi.ffi_call(
        _TARGET,
        jax.ShapeDtypeStruct(status.shape, status.dtype),
        input_output_aliases={0: 0},
    )
    return call(status)
