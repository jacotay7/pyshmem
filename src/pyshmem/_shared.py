"""Shared-memory primitives for CPU NumPy arrays and optional CUDA tensors.

The public API exposed through :mod:`pyshmem` is intentionally small:

- :func:`create` creates a named shared-memory stream
- :func:`open` attaches to an existing stream
- :func:`unlink` destroys a stream by name
- :func:`gpu_available` reports whether CUDA-backed streams are available

The :class:`SharedMemory` object presents one interface for CPU-only
streams and GPU-backed streams, with GPU CPU-mirroring controlled
explicitly through the ``cpu_mirror`` argument passed to :func:`create`.
"""

from __future__ import annotations

import asyncio
import hashlib
import builtins
from contextlib import ExitStack, contextmanager
import ctypes
import ctypes.util
import functools
import glob
import inspect
import io
import math
import os
import platform
import secrets
import pickle
import sys
import tempfile
import threading
import time
import weakref
import zlib
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory
from typing import Any, Sequence

import numpy as np
import portalocker

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows uses portalocker's msvcrt
    fcntl = None

_TORCH_UNSET = object()
_torch_module: Any = _TORCH_UNSET


def _load_torch():
    """Import torch on first use; return it, or ``None`` if unavailable.

    Importing torch takes most of a second, so CPU-only users of pyshmem
    should never pay for it: it is imported only by GPU code paths.
    """
    global _torch_module
    if _torch_module is _TORCH_UNSET:
        try:
            import torch as module
        except Exception:
            module = None
        _torch_module = module
    return _torch_module


class _LazyTorch:
    """Stand-in for ``torch`` that imports it on first attribute access."""

    __slots__ = ()

    def __getattr__(self, name: str):
        module = _load_torch()
        if module is None:
            raise AttributeError(f"torch is not available (torch.{name})")
        return getattr(module, name)

    def __repr__(self) -> str:
        return "<lazy torch module>"


torch = _LazyTorch()


DTYPE_TABLE = (
    np.dtype(np.int8),
    np.dtype(np.int16),
    np.dtype(np.int32),
    np.dtype(np.int64),
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.uint32),
    np.dtype(np.uint64),
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
    np.dtype(np.bool_),
    np.dtype(np.complex64),
    np.dtype(np.complex128),
)
DTYPE_TO_CODE = {dtype: index for index, dtype in enumerate(DTYPE_TABLE)}


@functools.lru_cache(maxsize=None)
def _torch_dtype_map() -> dict:
    """Map each supported numpy dtype to its torch dtype ({} sans torch)."""
    module = _load_torch()
    if module is None:
        return {}
    mapping = {}
    for dtype in DTYPE_TABLE:
        torch_dtype = getattr(module, dtype.name, None)
        if torch_dtype is not None:
            mapping[dtype] = torch_dtype
    return mapping


def __getattr__(name: str):
    # ``TORCH_DTYPE_MAP`` and ``GPU_SUPPORTED_DTYPES`` need torch, so they are
    # computed on first access instead of at import (PEP 562).
    if name == "TORCH_DTYPE_MAP":
        return _torch_dtype_map()
    if name == "GPU_SUPPORTED_DTYPES":
        return frozenset(_torch_dtype_map())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class Publication:
    """A payload snapshot and the metadata published with it.

    ``payload`` is an independent NumPy array or CUDA tensor when returned by
    the safe read methods.  The wrapper is immutable; the payload itself keeps
    the normal NumPy/PyTorch mutability semantics.  ``missed_publications`` is
    relative to this handle's preceding successful read, just like
    :attr:`SharedMemory.missed_writes`.

    ``read_publication(..., safe=False)`` is the sole exception: it returns a
    borrowed backing view while the caller owns ``SharedMemory.locked()``.
    That view must not outlive the lock scope.
    """

    payload: Any
    count: int
    frame_id: int
    write_time: float
    missed_publications: int


METADATA_VERSION = 3
LEGACY_METADATA_VERSION = 2
METADATA_INDEX_VERSION = 0
METADATA_INDEX_COUNT = 1
METADATA_INDEX_DTYPE = 2
METADATA_INDEX_NDIM = 3
METADATA_INDEX_SIZE = 4
METADATA_INDEX_GPU_ENABLED = 5
METADATA_INDEX_DEVICE_INDEX = 6
METADATA_INDEX_CREATOR_PID = 7
METADATA_INDEX_WRITE_TIME = 8
METADATA_INDEX_WRITE_SEQUENCE = 9
METADATA_INDEX_LOCK_OWNER_PID = 10
METADATA_INDEX_LOCK_DEPTH = 11
METADATA_INDEX_CPU_MIRROR_ENABLED = 12
METADATA_INDEX_SHAPE_START = 13
METADATA_SIZE = 32
METADATA_BYTES = METADATA_SIZE * np.dtype(np.float64).itemsize
# Version 3 replaces the float64 metadata block with an explicitly laid-out,
# little-endian 256-byte header. Frequently updated counters are fixed-width
# integers and naturally 8-byte aligned. Atomic ordering is a separate concern:
# NumPy access to these fields is not claimed to provide interprocess atomics.
METADATA_MAGIC = b"PYSHMEM\x00"
METADATA_FLAG_GPU_ENABLED = 1 << 0
METADATA_FLAG_CPU_MIRROR_ENABLED = 1 << 1
METADATA_FLAG_INSTANCE_ID = 1 << 2
METADATA_FLAG_HEADER_CRC = 1 << 3
METADATA_FLAG_NOTIFY = 1 << 4
METADATA_V3_DTYPE = np.dtype(
    {
        "names": [
            "magic",
            "version",
            "header_size",
            "flags",
            "dtype_code",
            "ndim",
            "device_index",
            "creator_pid",
            "size",
            "count",
            "write_sequence",
            "write_time",
            "lock_owner_pid",
            "lock_depth",
            "instance_id",
            "header_crc",
            "frame_id",
            "shape",
        ],
        "formats": [
            "S8",
            "<u2",
            "<u2",
            "<u4",
            "<u2",
            "<u2",
            "<i4",
            "<i8",
            "<u8",
            "<u8",
            "<i8",
            "<f8",
            "<i8",
            "<u4",
            "S16",
            "<u4",
            "<u8",
            ("<u8", METADATA_SIZE - METADATA_INDEX_SHAPE_START),
        ],
        "offsets": [
            0,
            8,
            10,
            12,
            16,
            18,
            20,
            24,
            32,
            40,
            48,
            56,
            64,
            72,
            76,
            92,
            96,
            104,
        ],
        "itemsize": METADATA_BYTES,
    }
)
# Fields that mutate after creation (or hold the checksum itself) are excluded
# from the header CRC so writes and lock churn never invalidate it — the CRC
# authenticates only the immutable geometry/identity fields plus the name
# region and is computed once at creation.
_CRC_EXCLUDED_FIELDS = (
    "count",
    "write_sequence",
    "write_time",
    "lock_owner_pid",
    "lock_depth",
    "header_crc",
    # frame_id is a user-supplied publication token updated on every write, so
    # it must be excluded like the other mutable counters.  It occupies the
    # 8-byte slot that was reserved (and always zero) in earlier v3 streams, so
    # a freshly created stream still hashes identically and old readers that
    # ignore the field remain compatible.
    "frame_id",
)
# A fixed byte region appended after the float64 metadata block stores the
# original, user-visible stream name (UTF-8, null-padded).  Segment ids are a
# one-way SHA-1 hash of the name, so this is the only way list() and the CLI
# can report the friendly name instead of the hashed ``ps_*`` id.
METADATA_NAME_MAX = 256
METADATA_TOTAL_BYTES = METADATA_BYTES + METADATA_NAME_MAX

_ATOMIC_RELAXED = 0
_ATOMIC_ACQUIRE = 2
_ATOMIC_RELEASE = 3
_ATOMIC_SEQ_CST = 5
_DIRECT_ATOMIC_ARCH = platform.machine().lower() in {"x86_64", "amd64"}
_UINT64_MASK = 0xFFFFFFFFFFFFFFFF


class _LibAtomic:
    """Minimal 64-bit acquire/release wrapper around GCC's libatomic."""

    def __init__(self, library) -> None:
        # ``library[name]`` returns a fresh function pointer each time, so the
        # signed and unsigned loads can declare their own result types and
        # avoid a per-call conversion on the publication hot path.
        self._load = library["__atomic_load_8"]
        self._load.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._load.restype = ctypes.c_uint64
        self._load_signed = library["__atomic_load_8"]
        self._load_signed.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._load_signed.restype = ctypes.c_int64
        self._store = library["__atomic_store_8"]
        self._store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
        self._store.restype = None

    def load(self, address: int, *, signed: bool) -> int:
        if signed:
            return self._load_signed(address, _ATOMIC_ACQUIRE)
        return self._load(address, _ATOMIC_ACQUIRE)

    def store(self, address: int, value: int, *, order: int) -> None:
        self._store(address, value & _UINT64_MASK, order)


def _load_native_atomics() -> _LibAtomic | None:
    library_name = ctypes.util.find_library("atomic")
    if not library_name:
        return None
    try:
        return _LibAtomic(ctypes.CDLL(library_name))
    except (AttributeError, OSError):
        return None


_NATIVE_ATOMICS = _load_native_atomics()

# Opt-in waitable notifications use a Linux futex on the shared
# ``write_sequence`` word so consumers park in the kernel instead of busy
# polling and wake the instant a producer publishes.  Non-private futex ops key
# on the physical page, so they work across processes that map the same segment
# at different virtual addresses.  The word is the little-endian low 32 bits of
# ``write_sequence``, which changes on every publication, so the futex
# compare-and-block is race free.  Unavailable off Linux / on big-endian, where
# callers fall back to polling.  Parked waits are capped so dead-writer/invalid
# detection still runs.
_NOTIFY_MAX_PARK = 0.05
_FUTEX_WAIT = 0
_FUTEX_WAKE = 1
if sys.platform == "linux" and sys.byteorder == "little":
    _SYS_FUTEX = {"x86_64": 202, "amd64": 202, "aarch64": 98}.get(
        platform.machine().lower()
    )
else:
    _SYS_FUTEX = None
_FUTEX_AVAILABLE = _SYS_FUTEX is not None

if _FUTEX_AVAILABLE:
    _LIBC = ctypes.CDLL(None, use_errno=True)

    class _timespec(ctypes.Structure):
        _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]

    def _futex_syscall(value_type, timeout_type):
        # ``_LIBC[name]`` is a fresh function pointer, so wait and wake each
        # get a typed prototype.  Declared argtypes let ctypes convert plain
        # Python ints directly instead of building a wrapper object per
        # argument on every publication.  (Linux passes these variadic
        # ``syscall`` arguments exactly like fixed ones.)
        function = _LIBC["syscall"]
        function.restype = ctypes.c_long
        function.argtypes = [
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int,
            value_type,
            timeout_type,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        return function

    _FUTEX_WAIT_SYSCALL = _futex_syscall(
        ctypes.c_uint32, ctypes.POINTER(_timespec)
    )
    _FUTEX_WAKE_SYSCALL = _futex_syscall(ctypes.c_int, ctypes.c_void_p)

    def _futex_wait(addr: int, expected: int, timeout: float) -> None:
        seconds = int(timeout)
        ts = _timespec(seconds, int((timeout - seconds) * 1_000_000_000))
        _FUTEX_WAIT_SYSCALL(
            _SYS_FUTEX,
            addr,
            _FUTEX_WAIT,
            expected & 0xFFFFFFFF,
            ts,
            None,
            0,
        )

    def _futex_wake(addr: int, count: int = 2**31 - 1) -> None:
        _FUTEX_WAKE_SYSCALL(
            _SYS_FUTEX, addr, _FUTEX_WAKE, count, None, None, 0
        )

else:  # pragma: no cover - exercised only on non-futex platforms

    def _futex_wait(addr: int, expected: int, timeout: float) -> None:
        time.sleep(min(timeout, _NOTIFY_MAX_PARK))

    def _futex_wake(addr: int, count: int = 0) -> None:
        pass


# Reentrant: a SharedMemory finalizer (garbage collection can run it inside
# any allocation, including while this guard is held) calls
# _release_lock_state on the same thread; a plain Lock would self-deadlock.
_THREAD_LOCK_GUARD = threading.RLock()
_THREAD_LOCKS: dict[str, "_SharedLockState"] = {}
_LOCAL_GPU_TENSORS: dict[str, weakref.ReferenceType[Any]] = {}
# Per-name locks for serialising GPU handle reconstruction across threads.
_GPU_OPEN_LOCKS_GUARD = threading.Lock()
_GPU_OPEN_LOCKS: dict[str, threading.Lock] = {}


def _open_lock_file(path: str) -> tuple[Any, int]:
    """Open (creating if needed) a lock file and return it with its inode."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = builtins.open(path, "a+b")
    return handle, os.fstat(handle.fileno()).st_ino


class _SharedLockState:
    def __init__(self, path: str) -> None:
        self.path = path
        self.thread_lock = threading.RLock()
        self.file_handle, self.inode = _open_lock_file(path)
        self.owner_thread_id: int | None = None
        self.depth = 0
        self.reference_count = 0

    def refresh_if_stale(self) -> None:
        """Reopen the lock file if its pathname now points to a new inode.

        ``unlink()`` removes the lock file, but a live handle in this process
        keeps the original inode open.  If the stream is then recreated, other
        processes open a brand-new inode at the same path.  Without this check
        the two would lock different inodes and stop serialising.  Callers must
        hold ``thread_lock`` and must not already own the file lock (depth 0),
        so no in-process holder is using the handle being replaced.

        On POSIX this runs before every lock acquisition, so it asks the open
        descriptor instead of resolving the path: pyshmem only ever unlinks
        lock files (never renames them), so a file that still has a link is
        still the one at ``path``.
        """
        if fcntl is not None:
            if os.fstat(self.file_handle.fileno()).st_nlink > 0:
                return
        else:
            try:
                current_inode = os.stat(self.path).st_ino
            except FileNotFoundError:
                current_inode = None
            if current_inode == self.inode:
                return
        old_handle = self.file_handle
        self.file_handle, self.inode = _open_lock_file(self.path)
        try:
            old_handle.close()
        except Exception:
            pass


class InconsistentStreamError(RuntimeError):
    """Raised when a writer failed before publishing a complete payload."""


class StaleStreamError(RuntimeError):
    """Raised when a handle targets an older generation of a stream name."""


_V3_INDEX_FIELDS = {
    METADATA_INDEX_VERSION: "version",
    METADATA_INDEX_COUNT: "count",
    METADATA_INDEX_DTYPE: "dtype_code",
    METADATA_INDEX_NDIM: "ndim",
    METADATA_INDEX_SIZE: "size",
    METADATA_INDEX_DEVICE_INDEX: "device_index",
    METADATA_INDEX_CREATOR_PID: "creator_pid",
    METADATA_INDEX_WRITE_TIME: "write_time",
    METADATA_INDEX_WRITE_SEQUENCE: "write_sequence",
    METADATA_INDEX_LOCK_OWNER_PID: "lock_owner_pid",
    METADATA_INDEX_LOCK_DEPTH: "lock_depth",
}
# v3 fields touched on every publication, bound once per view as little-endian
# ctypes scalars: (attribute, header field, ctypes type).
_V3_HOT_FIELDS = (
    ("_count_field", "count", ctypes.c_uint64),
    ("_sequence_field", "write_sequence", ctypes.c_int64),
    ("_write_time_field", "write_time", ctypes.c_double),
    ("_lock_owner_pid_field", "lock_owner_pid", ctypes.c_int64),
    ("_lock_depth_field", "lock_depth", ctypes.c_uint32),
    ("_frame_id_field", "frame_id", ctypes.c_uint64),
)


class _MetadataView:
    """Index-compatible view over v2 and v3 metadata layouts."""

    def __init__(self, buffer, *, initialize: bool = False) -> None:
        if len(buffer) < METADATA_BYTES:
            raise ValueError(
                f"metadata segment is too small: expected at least "
                f"{METADATA_BYTES} bytes, got {len(buffer)}"
            )
        if initialize:
            buffer[:METADATA_BYTES] = b"\x00" * METADATA_BYTES
            self.layout_version = METADATA_VERSION
            self._v2 = None
            self._v3 = np.ndarray((), dtype=METADATA_V3_DTYPE, buffer=buffer)
            self._v3["magic"] = METADATA_MAGIC
            self._v3["version"] = METADATA_VERSION
            self._v3["header_size"] = METADATA_BYTES
            self._bind_hot_fields()
            return

        if bytes(buffer[: len(METADATA_MAGIC)]) == METADATA_MAGIC:
            self._v2 = None
            self._v3 = np.ndarray((), dtype=METADATA_V3_DTYPE, buffer=buffer)
            self.layout_version = int(self._v3["version"])
            if self.layout_version != METADATA_VERSION:
                raise ValueError(
                    f"unsupported pyshmem metadata version: "
                    f"{self.layout_version}"
                )
            if int(self._v3["header_size"]) != METADATA_BYTES:
                raise ValueError("invalid pyshmem metadata header size")
            self._bind_hot_fields()
            return

        self._v3 = None
        self._v2 = np.ndarray(
            (METADATA_SIZE,), dtype=np.float64, buffer=buffer
        )
        self.layout_version = int(self._v2[METADATA_INDEX_VERSION])
        if self.layout_version != LEGACY_METADATA_VERSION:
            raise ValueError(
                f"unsupported pyshmem metadata version: {self.layout_version}"
            )

    def _bind_hot_fields(self) -> None:
        """Bind scalar views of the per-publication v3 header fields.

        Structured NumPy field access (``self._v3["count"]``) and exporting
        the structured array to ctypes both cost far more than the load or
        store itself, and these fields are touched several times per read and
        write.  The views are bound once by address, exactly like the NumPy
        view they sit beside: neither holds a buffer export, so ``close()``
        still unmaps the segment, and neither may be used after it.
        """
        base = self._v3.ctypes.data
        fields = METADATA_V3_DTYPE.fields
        for attribute, field, ctype in _V3_HOT_FIELDS:
            setattr(
                self,
                attribute,
                ctype.__ctype_le__.from_address(base + fields[field][1]),
            )
        self._sequence_address = base + fields["write_sequence"][1]

    def _flags(self) -> int:
        return int(self._v3["flags"])

    def instance_id(self) -> bytes | None:
        if self._v3 is None:
            return None
        if not (self._flags() & METADATA_FLAG_INSTANCE_ID):
            return None
        return bytes(self._v3["instance_id"])

    def set_instance_id(self, value: bytes) -> None:
        if self._v3 is None or len(value) != 16:
            raise ValueError("instance_id requires a version 3 16-byte value")
        self._v3["instance_id"] = value
        self._v3["flags"] = self._flags() | METADATA_FLAG_INSTANCE_ID

    @property
    def native_atomics(self) -> bool:
        return self._v3 is not None and (
            _DIRECT_ATOMIC_ARCH or _NATIVE_ATOMICS is not None
        )

    def _atomic_address(self, field: str) -> int:
        offset = METADATA_V3_DTYPE.fields[field][1]
        return ctypes.addressof(ctypes.c_char.from_buffer(self._v3, offset))

    def load_publication_state_acquire(self) -> tuple[int, int] | None:
        if self._v3 is None:
            return None
        if _DIRECT_ATOMIC_ARCH:
            return self._sequence_field.value, self._count_field.value
        if _NATIVE_ATOMICS is None:
            return None
        sequence = _NATIVE_ATOMICS.load(self._sequence_address, signed=True)
        # The acquired final sequence publication makes the preceding ordinary
        # count and payload stores visible.
        return sequence, self._count_field.value

    def load_sequence_acquire(self) -> int:
        state = self.load_publication_state_acquire()
        if state is None:
            return int(self[METADATA_INDEX_WRITE_SEQUENCE])
        return state[0]

    def load_sequence_owned(self) -> int:
        """Load the sequence from inside the stream lock's critical section.

        Only the lock holder stores the sequence, and taking the
        process-shared lock already orders this load after the previous
        holder's final store, so the writer needs no atomic load (one ctypes
        call each) to read back its own counter.
        """
        if self._v3 is None:
            return int(self._v2[METADATA_INDEX_WRITE_SEQUENCE])
        return self._sequence_field.value

    def load_count_acquire(self) -> int:
        if self._v3 is None:
            return int(self._v2[METADATA_INDEX_COUNT])
        return self._count_field.value

    def store_sequence_release(
        self, value: int, *, write_started: bool = False
    ) -> None:
        if self._v3 is not None and _DIRECT_ATOMIC_ARCH:
            self._sequence_field.value = value
            return
        if self._v3 is not None and _NATIVE_ATOMICS is not None:
            _NATIVE_ATOMICS.store(
                self._sequence_address,
                value,
                order=_ATOMIC_SEQ_CST if write_started else _ATOMIC_RELEASE,
            )
            return
        self[METADATA_INDEX_WRITE_SEQUENCE] = value

    def store_count_release(self, value: int) -> None:
        if self._v3 is None:
            self._v2[METADATA_INDEX_COUNT] = value
            return
        self._count_field.value = value

    @property
    def write_time(self) -> float:
        """Return the completion time of the latest publication."""
        if self._v3 is None:
            return float(self._v2[METADATA_INDEX_WRITE_TIME])
        return self._write_time_field.value

    @write_time.setter
    def write_time(self, value: float) -> None:
        if self._v3 is None:
            self._v2[METADATA_INDEX_WRITE_TIME] = value
            return
        self._write_time_field.value = value

    def set_lock_owner(self, pid: int, depth: int) -> None:
        """Record the diagnostic lock owner PID and depth."""
        if self._v3 is None:
            self._v2[METADATA_INDEX_LOCK_OWNER_PID] = pid
            self._v2[METADATA_INDEX_LOCK_DEPTH] = depth
            return
        self._lock_owner_pid_field.value = pid
        self._lock_depth_field.value = depth

    @property
    def frame_id(self) -> int:
        """Return the user publication token (0 on legacy v2 metadata)."""
        if self._v3 is None:
            return 0
        return self._frame_id_field.value

    @frame_id.setter
    def frame_id(self, value: int) -> None:
        if self._v3 is None:
            return
        self._frame_id_field.value = int(value) & _UINT64_MASK

    def __getitem__(self, index: int):
        if self._v2 is not None:
            return self._v2[index]
        if index == METADATA_INDEX_GPU_ENABLED:
            return bool(self._flags() & METADATA_FLAG_GPU_ENABLED)
        if index == METADATA_INDEX_CPU_MIRROR_ENABLED:
            return bool(self._flags() & METADATA_FLAG_CPU_MIRROR_ENABLED)
        if index >= METADATA_INDEX_SHAPE_START:
            return self._v3["shape"][index - METADATA_INDEX_SHAPE_START]
        try:
            return self._v3[_V3_INDEX_FIELDS[index]]
        except KeyError as exc:
            raise IndexError(index) from exc

    def __setitem__(self, index: int, value) -> None:
        if self._v2 is not None:
            self._v2[index] = value
            return
        if index in (
            METADATA_INDEX_GPU_ENABLED,
            METADATA_INDEX_CPU_MIRROR_ENABLED,
        ):
            bit = (
                METADATA_FLAG_GPU_ENABLED
                if index == METADATA_INDEX_GPU_ENABLED
                else METADATA_FLAG_CPU_MIRROR_ENABLED
            )
            flags = self._flags()
            self._v3["flags"] = flags | bit if bool(value) else flags & ~bit
            return
        if index >= METADATA_INDEX_SHAPE_START:
            self._v3["shape"][index - METADATA_INDEX_SHAPE_START] = value
            return
        try:
            self._v3[_V3_INDEX_FIELDS[index]] = value
        except KeyError as exc:
            raise IndexError(index) from exc


def gpu_available() -> bool:
    """Return ``True`` when CUDA-backed PyTorch streams are available."""
    module = _load_torch()
    return bool(module is not None and module.cuda.is_available())


def _segment_base_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:14]
    return f"ps_{digest}"


def _data_name(name: str) -> str:
    return _segment_base_name(name)


def _metadata_name(name: str) -> str:
    return f"{_segment_base_name(name)}_meta"


def _gpu_handle_name(name: str) -> str:
    return f"{_segment_base_name(name)}_gpu"


def _encode_stream_name(name: str) -> bytes:
    encoded = name.encode("utf-8")
    if len(encoded) > METADATA_NAME_MAX:
        raise ValueError(
            "stream name is too long to store in metadata "
            f"(max {METADATA_NAME_MAX} UTF-8 bytes, got {len(encoded)})"
        )
    return encoded


def _write_stream_name(metadata_shm: shared_memory.SharedMemory, name: str):
    """Store the user-visible name in the name region of a metadata segment."""
    buf = metadata_shm.buf
    if len(buf) < METADATA_TOTAL_BYTES:
        return
    encoded = _encode_stream_name(name)
    buf[METADATA_BYTES:METADATA_TOTAL_BYTES] = b"\x00" * METADATA_NAME_MAX
    buf[METADATA_BYTES : METADATA_BYTES + len(encoded)] = encoded


def _header_crc(buf) -> int:
    """CRC-32 over the immutable header fields plus the name region.

    Mutable counters and the CRC slot itself are zeroed before hashing so the
    value is stable across writes and independent of the order in which it is
    computed.
    """
    header = bytearray(bytes(buf[:METADATA_BYTES]))
    for field in _CRC_EXCLUDED_FIELDS:
        sub_dtype, offset = METADATA_V3_DTYPE.fields[field]
        width = sub_dtype.itemsize
        header[offset : offset + width] = bytes(width)
    name_region = bytes(buf[METADATA_BYTES:METADATA_TOTAL_BYTES])
    return zlib.crc32(bytes(header) + name_region) & 0xFFFFFFFF


def _finalize_header_crc(metadata_shm: shared_memory.SharedMemory) -> None:
    """Stamp the header CRC and its feature flag onto a freshly created stream.

    Must run after every immutable field (including the name region) is
    written, since the CRC covers them.
    """
    buf = metadata_shm.buf
    if len(buf) < METADATA_TOTAL_BYTES:
        return
    v3 = np.ndarray((), dtype=METADATA_V3_DTYPE, buffer=buf)
    v3["flags"] = int(v3["flags"]) | METADATA_FLAG_HEADER_CRC
    v3["header_crc"] = 0
    v3["header_crc"] = _header_crc(buf)


def _read_stream_name(
    metadata_shm: shared_memory.SharedMemory,
) -> str | None:
    """Recover the user-visible name from a metadata segment, if present.

    Returns ``None`` for segments written by older pyshmem versions (which did
    not reserve the name region) or for any unreadable bytes.
    """
    buf = metadata_shm.buf
    if len(buf) < METADATA_TOTAL_BYTES:
        return None
    raw = bytes(buf[METADATA_BYTES:METADATA_TOTAL_BYTES]).split(b"\x00", 1)[0]
    if not raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _lock_path(name: str) -> str:
    env_dir = os.environ.get("PYSHMEM_LOCK_DIR")
    if env_dir:
        directory = env_dir
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        directory = os.path.join(tempfile.gettempdir(), f"pyshmem-locks-{uid}")
    return os.path.join(directory, f"{_segment_base_name(name)}.lock")


def _lock_state(name: str) -> _SharedLockState:
    path = _lock_path(name)
    with _THREAD_LOCK_GUARD:
        state = _THREAD_LOCKS.get(path)
        if state is not None:
            state.reference_count += 1
            return state
    # Open the lock file outside the guard: file I/O allocates, and a
    # finalizer run by garbage collection must be able to take the guard.
    created = _SharedLockState(path)
    with _THREAD_LOCK_GUARD:
        state = _THREAD_LOCKS.get(path)
        if state is None:
            state = created
            _THREAD_LOCKS[path] = state
            created = None
        state.reference_count += 1
    if created is not None:
        # Another thread registered this path first; drop our duplicate.
        created.file_handle.close()
    return state


def _release_lock_state(state: _SharedLockState) -> None:
    """Drop one handle reference and close unused per-name lock state."""
    with _THREAD_LOCK_GUARD:
        state.reference_count -= 1
        if state.reference_count > 0:
            return
        if state.reference_count < 0:
            raise RuntimeError("shared lock state reference count underflow")
        if state.owner_thread_id is not None:
            raise RuntimeError(
                "cannot discard a shared lock while it is owned"
            )
        current = _THREAD_LOCKS.get(state.path)
        if current is state:
            _THREAD_LOCKS.pop(state.path, None)
        state.file_handle.close()


def _reset_locks_after_fork() -> None:
    """Reset inherited lock state in a forked child.

    ``os.fork()`` duplicates every :class:`_SharedLockState`, including the
    lock file descriptor and any "held" flag.  A child that believed it
    inherited the parent's held lock would skip acquisition and corrupt data,
    and a shared file description would let a child release the parent's
    cross-process lock.  Runs single-threaded in the child (right after fork),
    so it manipulates the caches without taking the guard locks and replaces
    those guards in case they were held at fork time.
    """
    global _THREAD_LOCK_GUARD, _GPU_OPEN_LOCKS_GUARD
    _THREAD_LOCK_GUARD = threading.RLock()
    _GPU_OPEN_LOCKS_GUARD = threading.Lock()
    for state in list(_THREAD_LOCKS.values()):
        # Fresh RLock (an inherited one may look held) and a private open
        # file description so the child's advisory lock is independent of the
        # parent.
        state.thread_lock = threading.RLock()
        state.owner_thread_id = None
        state.depth = 0
        try:
            handle, inode = _open_lock_file(state.path)
        except OSError:
            continue
        try:
            state.file_handle.close()
        except Exception:
            pass
        state.file_handle = handle
        state.inode = inode
    # CUDA state does not survive fork; the child must not reuse the parent's
    # cached IPC tensors or per-name reconstruction locks.
    _GPU_OPEN_LOCKS.clear()
    _LOCAL_GPU_TENSORS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_locks_after_fork)


def _cache_gpu_tensor(name: str, gpu_tensor: Any) -> None:
    _LOCAL_GPU_TENSORS[name] = weakref.ref(gpu_tensor)


def _get_cached_gpu_tensor(name: str) -> Any | None:
    reference = _LOCAL_GPU_TENSORS.get(name)
    if reference is None:
        return None
    gpu_tensor = reference()
    if gpu_tensor is None:
        _LOCAL_GPU_TENSORS.pop(name, None)
    return gpu_tensor


def _acquire_file_lock(
    file_handle, *, timeout: float | None, poll_interval: float
) -> None:
    if fcntl is not None:
        _acquire_flock(
            file_handle.fileno(), timeout=timeout, poll_interval=poll_interval
        )
        return
    if timeout is None:
        portalocker.lock(file_handle, portalocker.LOCK_EX)
        return

    deadline = time.monotonic() + float(timeout)
    while True:
        try:
            portalocker.lock(
                file_handle,
                portalocker.LOCK_EX | portalocker.LOCK_NB,
            )
            return
        except portalocker.exceptions.LockException:
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for shared memory lock")
            time.sleep(poll_interval)


def _acquire_flock(
    fd: int, *, timeout: float | None, poll_interval: float
) -> None:
    """Take the POSIX lock with ``flock(2)`` directly.

    This is the same primitive portalocker uses on POSIX (its default
    ``LOCKER`` is ``fcntl.flock``), so handles from older pyshmem releases
    still exclude each other; it skips portalocker's per-call flag validation
    and dispatch, which cost several times the system call itself.
    """
    if timeout is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    deadline = time.monotonic() + float(timeout)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for shared memory lock")
            time.sleep(poll_interval)


def _release_file_lock(file_handle) -> None:
    if fcntl is not None:
        fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)
        return
    portalocker.unlock(file_handle)


def _shared_memory_supports_track() -> bool:
    """Whether ``SharedMemory`` exposes the public ``track`` argument.

    Python 3.13 added ``track=False`` so a segment can be kept out of the
    resource tracker without reaching into its private ``unregister`` API.
    """
    try:
        params = inspect.signature(shared_memory.SharedMemory).parameters
    except (TypeError, ValueError):
        return False
    return "track" in params


_SHM_SUPPORTS_TRACK = _shared_memory_supports_track()


def _unregister(shm: shared_memory.SharedMemory) -> None:
    if os.name == "nt":
        return
    name = getattr(shm, "_name", None)
    if not name:
        return
    try:
        resource_tracker.unregister(name, "shared_memory")
    except Exception:
        pass


def _attach_segment(
    name: str, *, create: bool = False, size: int = 0
) -> shared_memory.SharedMemory:
    """Open or create a segment kept out of the resource tracker.

    On Python 3.13+ this uses the public ``track=False`` argument so the
    segment is never registered.  On older versions it falls back to
    constructing the segment and unregistering it via the private
    ``resource_tracker`` API.
    """
    if _SHM_SUPPORTS_TRACK:
        return shared_memory.SharedMemory(
            name=name, create=create, size=size, track=False
        )
    shm = shared_memory.SharedMemory(name=name, create=create, size=size)
    _unregister(shm)
    return shm


def _can_directly_unlink_posix_segments() -> bool:
    return bool(
        os.name != "nt"
        and hasattr(shared_memory, "_posixshmem")
        and hasattr(shared_memory._posixshmem, "shm_unlink")
    )


def _normalize_segment_name(name: str) -> str:
    return name if name.startswith("/") else f"/{name}"


def _safe_posix_shm_unlink(name: str) -> None:
    try:
        shared_memory._posixshmem.shm_unlink(_normalize_segment_name(name))
    except FileNotFoundError:
        pass


def _safe_remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5


def _collect_cuda_ipc() -> None:
    """Force torch to release this process's freed CUDA IPC ref-count files.

    Torch shares GPU tensors across processes by ref-counting them through
    ``cuda.shm.*`` segments in ``/dev/shm``.  Calling ``ipc_collect`` lets
    torch reclaim the ones whose tensors have been dropped.  No-op sans CUDA,
    and in processes that never imported torch (they hold no CUDA tensors).
    """
    if _torch_module is _TORCH_UNSET or _torch_module is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _windows_pid_is_alive(pid: int) -> bool:
    """Return whether ``pid`` is a running process, via the Win32 API."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(
        _WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
    )
    if not handle:
        # Access denied means the process exists but belongs to someone else.
        return ctypes.get_last_error() == _WIN_ERROR_ACCESS_DENIED
    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(
            ctypes.c_void_p(handle), ctypes.byref(exit_code)
        ):
            return True  # be conservative: assume alive
        return exit_code.value == _WIN_STILL_ACTIVE
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is not a probe on Windows: signal 0 is
        # CTRL_C_EVENT, which interrupts the whole console process group.
        return _windows_pid_is_alive(pid)
    if os.path.isdir(f"/proc/{pid}"):
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    except OSError:
        return True  # be conservative: assume alive
    return True


def _cuda_ipc_file_producer_pid(base: str) -> int | None:
    """Parse the producer PID from a torch CUDA IPC filename.

    Torch names its ref-count segments ``cuda.shm.<id>.<pid_hex>.<seq>`` where
    ``<pid_hex>`` is the hex PID of the producer process.  Returns the PID, or
    ``None`` if the name does not match that layout.
    """
    parts = base.split(".")
    if len(parts) < 4 or parts[0] != "cuda" or parts[1] != "shm":
        return None
    try:
        return int(parts[-2], 16)
    except ValueError:
        return None


def _remove_orphaned_cuda_ipc_files() -> list[str]:
    """Unlink *orphaned* torch CUDA IPC ref-count files from ``/dev/shm``.

    When a producer process exits before releasing its shared CUDA tensors
    the ``cuda.shm.*`` ref-count segments it created are orphaned.  ``purge``
    sweeps these as part of clearing all pyshmem state.  A file is removed only
    when its producer PID (encoded in the filename) belongs to a process that
    is no longer alive — removing a *live* producer's ref-count file would
    corrupt that process's CUDA tensors.  Files whose name we cannot parse are
    left alone.  Returns the basenames removed.
    """
    if os.name == "nt":
        return []
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return []
    removed = []
    for path in glob.glob(os.path.join(shm_dir, "cuda.shm.*")):
        base = os.path.basename(path)
        producer_pid = _cuda_ipc_file_producer_pid(base)
        if producer_pid is None or _pid_is_alive(producer_pid):
            continue
        _safe_remove(path)
        removed.append(base)
    return sorted(removed)


def _normalize_shape(shape: Sequence[int]) -> tuple[int, ...]:
    if not shape:
        raise ValueError("shape must contain at least one dimension")
    normalized = tuple(int(axis) for axis in shape)
    if any(axis <= 0 for axis in normalized):
        raise ValueError("shape dimensions must be positive")
    if len(normalized) > METADATA_SIZE - METADATA_INDEX_SHAPE_START:
        raise ValueError("shape has too many dimensions for metadata storage")
    return normalized


def _normalize_dtype(dtype: Any) -> np.dtype:
    normalized = np.dtype(dtype)
    if normalized not in DTYPE_TO_CODE:
        raise ValueError(f"unsupported dtype: {normalized}")
    return normalized


def _normalize_cpu_mirror(
    resolved_gpu: Any | None, cpu_mirror: bool | None
) -> bool:
    if resolved_gpu is None:
        return True
    if cpu_mirror is None:
        return False
    return bool(cpu_mirror)


def _normalize_size(
    shape: tuple[int, ...], dtype: np.dtype, size: int | None
) -> int:
    expected = math.prod(shape) * dtype.itemsize
    if size is None:
        return expected
    if int(size) != expected:
        message = (
            "size does not match shape and dtype: "
            f"expected {expected}, got {size}"
        )
        raise ValueError(message)
    return expected


def _dtype_to_code(dtype: np.dtype) -> int:
    return DTYPE_TO_CODE[np.dtype(dtype)]


def _code_to_dtype(code: float) -> np.dtype:
    if not np.isfinite(code) or float(code) != int(code):
        raise ValueError(f"invalid dtype code in metadata: {code}")
    index = int(code)
    if index < 0 or index >= len(DTYPE_TABLE):
        raise ValueError(f"invalid dtype code in metadata: {code}")
    return DTYPE_TABLE[index]


def _metadata_integer(value, field: str) -> int:
    """Decode an integer metadata field without accepting truncation."""
    try:
        numeric = float(value)
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {field} in metadata: {value!r}") from exc
    if not np.isfinite(numeric) or numeric != result:
        raise ValueError(f"invalid {field} in metadata: {value!r}")
    return result


# How long open() keeps re-validating a header that looks inconsistent.  It
# must outlast a writer preempted between two metadata stores (for example the
# lock owner and lock depth); real corruption is still rejected afterwards.
_DECODE_RETRY_SECONDS = 0.05


def _decode_metadata_header(
    metadata_shm: shared_memory.SharedMemory,
    *,
    expected_name: str,
) -> dict[str, Any]:
    """Validate a stream's metadata and return a normalized description.

    A live writer updates the count, sequence, write time and lock fields while
    this runs.  Checking the shared header in place read those fields more than
    once (``float(view)`` then ``int(view)``) and saw the lock owner set before
    its depth, so ``open()`` rejected healthy streams that were being written.
    Each attempt validates a private copy instead, and a failure is retried on
    a fresh copy for ``_DECODE_RETRY_SECONDS``: a torn copy clears up once the
    writer finishes its update, real corruption persists.
    """
    deadline = time.monotonic() + _DECODE_RETRY_SECONDS
    while True:
        snapshot = _MetadataView(bytearray(metadata_shm.buf[:METADATA_BYTES]))
        try:
            return _validate_metadata_header(
                snapshot, metadata_shm, expected_name=expected_name
            )
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.001)


def _validate_metadata_header(
    metadata: _MetadataView,
    metadata_shm: shared_memory.SharedMemory,
    *,
    expected_name: str,
) -> dict[str, Any]:
    """Validate one metadata snapshot (see ``_decode_metadata_header``)."""
    if metadata.layout_version == METADATA_VERSION:
        # The segment must be *at least* the header + name region.  macOS and
        # Windows round shared-memory sizes up to a page, so an exact check
        # would spuriously reject every segment there; a larger mapping is
        # legitimate and only the leading bytes are used.
        if len(metadata_shm.buf) < METADATA_TOTAL_BYTES:
            raise ValueError(
                f"metadata segment too small: expected at least "
                f"{METADATA_TOTAL_BYTES}, got {len(metadata_shm.buf)}"
            )
        flags = int(metadata._v3["flags"])
        known_flags = (
            METADATA_FLAG_GPU_ENABLED
            | METADATA_FLAG_CPU_MIRROR_ENABLED
            | METADATA_FLAG_INSTANCE_ID
            | METADATA_FLAG_HEADER_CRC
            | METADATA_FLAG_NOTIFY
        )
        if flags & ~known_flags:
            raise ValueError(f"unsupported metadata flags: 0x{flags:x}")
        instance_id = metadata.instance_id()
        if flags & METADATA_FLAG_INSTANCE_ID:
            if instance_id is None or instance_id == b"\x00" * 16:
                raise ValueError("instance_id metadata cannot be zero")
        elif bytes(metadata._v3["instance_id"]) != b"\x00" * 16:
            raise ValueError("instance_id requires its metadata feature flag")
    else:
        instance_id = None

    stored_name = _read_stream_name(metadata_shm)
    if metadata.layout_version == METADATA_VERSION and stored_name is None:
        raise ValueError("version 3 metadata does not contain a stream name")
    if stored_name is not None and stored_name != expected_name:
        raise ValueError(
            f"metadata name mismatch: expected {expected_name!r}, "
            f"found {stored_name!r}"
        )

    dtype = _code_to_dtype(metadata[METADATA_INDEX_DTYPE])
    ndim = _metadata_integer(metadata[METADATA_INDEX_NDIM], "ndim")
    max_ndim = METADATA_SIZE - METADATA_INDEX_SHAPE_START
    if ndim <= 0 or ndim > max_ndim:
        raise ValueError(f"invalid ndim in metadata: {ndim}")
    shape = tuple(
        _metadata_integer(
            metadata[METADATA_INDEX_SHAPE_START + index],
            f"shape[{index}]",
        )
        for index in range(ndim)
    )
    if any(axis <= 0 for axis in shape):
        raise ValueError(f"invalid shape in metadata: {shape}")
    if metadata.layout_version == METADATA_VERSION:
        unused_shape = metadata._v3["shape"][ndim:]
        if np.any(unused_shape != 0):
            raise ValueError("unused shape entries in metadata must be zero")

    size = _metadata_integer(metadata[METADATA_INDEX_SIZE], "size")
    expected_size = math.prod(shape) * dtype.itemsize
    if size != expected_size:
        raise ValueError(
            f"metadata size does not match shape and dtype: "
            f"expected {expected_size}, got {size}"
        )

    gpu_raw = _metadata_integer(
        metadata[METADATA_INDEX_GPU_ENABLED], "gpu_enabled"
    )
    mirror_raw = _metadata_integer(
        metadata[METADATA_INDEX_CPU_MIRROR_ENABLED], "cpu_mirror"
    )
    if gpu_raw not in (0, 1) or mirror_raw not in (0, 1):
        raise ValueError("metadata boolean fields must be zero or one")
    gpu_enabled = bool(gpu_raw)
    cpu_mirror = bool(mirror_raw)
    device_index = _metadata_integer(
        metadata[METADATA_INDEX_DEVICE_INDEX], "device_index"
    )
    if gpu_enabled and device_index < 0:
        raise ValueError("GPU metadata requires a non-negative device index")
    if not gpu_enabled and device_index != -1:
        raise ValueError("CPU metadata requires device_index=-1")
    if not gpu_enabled and not cpu_mirror:
        raise ValueError("CPU metadata requires its shared payload")

    creator_pid = _metadata_integer(
        metadata[METADATA_INDEX_CREATOR_PID], "creator_pid"
    )
    if creator_pid <= 0:
        raise ValueError(f"invalid creator_pid in metadata: {creator_pid}")
    count = _metadata_integer(metadata[METADATA_INDEX_COUNT], "count")
    if count < 0:
        raise ValueError(f"invalid count in metadata: {count}")
    _metadata_integer(
        metadata[METADATA_INDEX_WRITE_SEQUENCE], "write_sequence"
    )
    write_time = float(metadata[METADATA_INDEX_WRITE_TIME])
    if not np.isfinite(write_time) or write_time < 0:
        raise ValueError(f"invalid write_time in metadata: {write_time}")
    lock_owner = _metadata_integer(
        metadata[METADATA_INDEX_LOCK_OWNER_PID], "lock_owner_pid"
    )
    lock_depth = _metadata_integer(
        metadata[METADATA_INDEX_LOCK_DEPTH], "lock_depth"
    )
    if lock_owner < 0 or lock_depth < 0:
        raise ValueError("lock metadata cannot be negative")
    if (lock_owner == 0) != (lock_depth == 0):
        raise ValueError("lock owner and depth metadata are inconsistent")

    # Final integrity backstop: the granular checks above give precise
    # diagnostics for individual fields; the CRC additionally catches silent
    # bit-flips or torn writes that leave every field individually plausible.
    if metadata.layout_version == METADATA_VERSION:
        stored_crc = int(metadata._v3["header_crc"])
        if int(metadata._v3["flags"]) & METADATA_FLAG_HEADER_CRC:
            if stored_crc != _header_crc(metadata_shm.buf):
                raise ValueError("metadata header checksum mismatch")
        elif stored_crc != 0:
            raise ValueError("header_crc requires its metadata feature flag")

    return {
        "dtype": dtype,
        "shape": shape,
        "size": size,
        "gpu_enabled": gpu_enabled,
        "device_index": device_index,
        "creator_pid": creator_pid,
        "cpu_mirror": cpu_mirror,
        "instance_id": instance_id,
    }


def _normalize_gpu_device(gpu_device: str | int | None) -> Any | None:
    if gpu_device is None:
        return None
    if _load_torch() is None:
        raise RuntimeError("PyTorch is required for GPU shared memory")
    device = torch.device(gpu_device)
    if device.type != "cuda":
        raise ValueError("only CUDA devices are currently supported")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in the current PyTorch installation"
        )
    index = 0 if device.index is None else int(device.index)
    return torch.device(f"cuda:{index}")


def _torch_dtype_for(dtype: np.dtype):
    torch_dtype = _torch_dtype_map().get(np.dtype(dtype))
    if torch_dtype is None:
        _supported = ", ".join(str(d) for d in _torch_dtype_map())
        raise ValueError(
            f"dtype {dtype} is not supported for GPU shared memory; "
            f"supported: {_supported}"
        )
    return torch_dtype


def _gpu_write_source(value: Any, torch_dtype):
    """Convert a write value without eagerly uploading host data to CUDA."""
    return torch.as_tensor(value, dtype=torch_dtype)


def _synchronize_cuda_operation(device, event_cache=None) -> None:
    """Wait for prior work in the active stream, reusing a safe event.

    A CUDA event may be recorded again after its previous synchronization has
    completed.  Cache keys include process, thread, and stream identity so two
    concurrent callers never mutate the same event and an inherited post-fork
    handle never reuses a parent CUDA object.
    """
    # Handles always carry an indexed ``cuda:N`` device; passing the bare
    # index skips torch's per-call device normalisation on this hot path.
    index = getattr(device, "index", None)
    stream = torch.cuda.current_stream(device if index is None else index)
    if event_cache is None:
        event = torch.cuda.Event()
    else:
        key = (os.getpid(), threading.get_ident(), int(stream.cuda_stream))
        event = event_cache.get(key)
        if event is None:
            event = torch.cuda.Event()
            event_cache[key] = event
    event.record(stream)
    event.synchronize()


def _resolve_open_target_device(
    name: str,
    device_index: int,
    gpu_device: str | int | None,
    cpu_mirror: bool,
):
    """Decide which CUDA device ``open()`` should attach a GPU stream to.

    ``open()`` reconstructs the stream as it was created, so by default
    (``gpu_device is None``) it attaches to the device recorded in metadata.

    Returns ``(device, strict)`` where ``device`` is a ``torch.device`` to
    attach to, or ``None`` to open without a GPU attachment — only viable when
    the stream carries a CPU mirror.  ``strict`` is ``True`` when the caller
    named a device explicitly, in which case a failed attach must propagate
    rather than fall back to the mirror.  Raises when the stream needs a GPU
    that this host cannot provide and there is no CPU mirror to fall back on.
    """
    if gpu_device is not None:
        resolved = _normalize_gpu_device(gpu_device)
        if device_index < 0:
            raise ValueError(
                f"{name!r} does not advertise a valid CUDA device"
            )
        if resolved.index != device_index:
            raise ValueError(
                f"requested GPU device {resolved} does not match stored "
                f"device cuda:{device_index}"
            )
        return resolved, True

    if device_index < 0:
        raise ValueError(
            f"{name!r} is GPU-backed but advertises no CUDA device"
        )
    if _load_torch() is None or not torch.cuda.is_available():
        if cpu_mirror:
            return None, False
        raise RuntimeError(
            f"{name!r} is a GPU stream on cuda:{device_index} but CUDA is not "
            "available in this process; install a CUDA-enabled torch, or "
            "recreate the stream with cpu_mirror=True for CPU access"
        )
    if device_index >= torch.cuda.device_count():
        if cpu_mirror:
            return None, False
        raise RuntimeError(
            f"{name!r} is on cuda:{device_index} but this host only has "
            f"{torch.cuda.device_count()} CUDA device(s)"
        )
    return torch.device(f"cuda:{device_index}"), False


def _open_existing_segment(name: str) -> shared_memory.SharedMemory | None:
    try:
        shm = _attach_segment(name)
    except FileNotFoundError:
        return None
    return shm


def _missing_name_error(name: str) -> FileNotFoundError:
    return FileNotFoundError(
        f"shared memory {name!r} does not exist; "
        f"create it with pyshmem.create({name!r}, ...) first"
    )


def _duplicate_name_error(name: str) -> FileExistsError:
    return FileExistsError(
        f"shared memory {name!r} already exists; "
        f"use pyshmem.open({name!r}) to attach to it"
    )


def purge(*, include_cuda_orphans: bool = False) -> list[str]:
    """Remove all pyshmem segments from shared memory.

    Scans ``/dev/shm`` for data segments whose metadata name hashes back to the
    same pyshmem segment id.  Only validated streams and their exact metadata,
    GPU-handle, and lock files are removed; unrelated ``ps_*`` objects are
    preserved.  Returns the user-visible names of the streams removed.

    By default this function does not touch PyTorch's process-global
    ``cuda.shm.*`` files.  Set ``include_cuda_orphans=True`` to explicitly
    sweep files whose encoded producer PID is no longer alive.  That operation
    is broader than pyshmem and may remove orphaned files from other PyTorch
    applications running under the same OS account.

    This is the correct tool for cleaning up after a test run or clearing a
    machine that has accumulated stale streams.  It is *not* reversible.

    Use ``purge`` when you want to remove every validated pyshmem stream
    without enumerating individual names.
    """
    if os.name == "nt":
        return []
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return []
    validated = []
    for path in glob.glob(os.path.join(shm_dir, "ps_*")):
        base = os.path.basename(path)
        if base.endswith("_meta") or base.endswith("_gpu"):
            continue
        stream_name = _validated_stream_name_for_base(base)
        if stream_name is not None:
            validated.append((base, stream_name))

    removed = []
    for _, stream_name in validated:
        unlink(stream_name)
        removed.append(stream_name)
    _collect_cuda_ipc()
    if include_cuda_orphans:
        _remove_orphaned_cuda_ipc_files()
    return sorted(removed)


def unlink_quiet(name: str) -> None:
    """Destroy a stream by name, silently succeeding when it does not exist.

    Identical to :func:`unlink` but explicitly documented as safe to call
    without first checking whether the stream exists.  Useful for shutdown
    and cleanup code that must be resilient to partially-created streams or
    double-unlink calls.
    """
    unlink(name)


@contextmanager
def _locked_stream_name(name: str):
    """Serialize name lifecycle operations without mutating stream metadata."""
    state = _lock_state(name)
    state.thread_lock.acquire()
    file_locked = False
    try:
        state.refresh_if_stale()
        _acquire_file_lock(state.file_handle, timeout=None, poll_interval=1e-3)
        file_locked = True
        yield
    finally:
        if file_locked:
            _release_file_lock(state.file_handle)
        state.thread_lock.release()
        _release_lock_state(state)


def _current_instance_id(name: str) -> bytes | None:
    metadata_shm = _open_existing_segment(_metadata_name(name))
    if metadata_shm is None:
        return None
    try:
        return _MetadataView(metadata_shm.buf).instance_id()
    finally:
        metadata_shm.close()


def _unlink_segments_unlocked(name: str) -> None:
    if _can_directly_unlink_posix_segments():
        for segment_name in (
            _data_name(name),
            _metadata_name(name),
            _gpu_handle_name(name),
        ):
            _safe_posix_shm_unlink(segment_name)
        return
    for segment_name in (
        _data_name(name),
        _metadata_name(name),
        _gpu_handle_name(name),
    ):
        shm = _open_existing_segment(segment_name)
        if shm is None:
            continue
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        finally:
            try:
                shm.close()
            except Exception:
                pass


def unlink(name: str, *, _expected_instance_id: bytes | None = None) -> None:
    """Destroy the current generation of a named stream.

    Handle-level calls pass their private generation id so an old handle cannot
    unlink a replacement stream created under the same user-visible name.
    Top-level calls intentionally target whichever generation is current.
    """
    with _locked_stream_name(name):
        current_instance_id = _current_instance_id(name)
        if (
            _expected_instance_id is not None
            and current_instance_id is not None
            and current_instance_id != _expected_instance_id
        ):
            raise StaleStreamError(
                f"stream {name!r} has been replaced by a newer generation"
            )
        _LOCAL_GPU_TENSORS.pop(name, None)
        _unlink_segments_unlocked(name)


def _stream_name_for_base(base: str) -> str | None:
    """Recover the user-visible name stored in a stream's metadata segment."""
    try:
        meta_shm = _attach_segment(f"{base}_meta")
    except FileNotFoundError:
        return None
    try:
        return _read_stream_name(meta_shm)
    finally:
        try:
            meta_shm.close()
        except Exception:
            pass


def _validated_stream_name_for_base(base: str) -> str | None:
    """Return a name only when metadata proves ``base`` is ours."""
    if (
        len(base) != 17
        or not base.startswith("ps_")
        or any(char not in "0123456789abcdef" for char in base[3:])
    ):
        return None
    try:
        meta_shm = _attach_segment(f"{base}_meta")
    except FileNotFoundError:
        return None
    try:
        if len(meta_shm.buf) < METADATA_TOTAL_BYTES:
            return None
        stream_name = _read_stream_name(meta_shm)
        if stream_name is None or _segment_base_name(stream_name) != base:
            return None
        _decode_metadata_header(meta_shm, expected_name=stream_name)
        return stream_name
    except (TypeError, ValueError, BufferError):
        return None
    finally:
        try:
            meta_shm.close()
        except Exception:
            pass


def list_streams() -> list[str]:
    """Return the user-visible names of all existing pyshmem streams.

    On Linux, scans ``/dev/shm/`` for ``ps_*`` data-segment files and recovers
    the original name passed to :func:`create` from each stream's metadata.
    A candidate is listed only when its stored name hashes back to the exact
    segment id; legacy or unrelated ``ps_*`` objects without validated metadata
    are ignored. Returns an empty list on platforms where scanning is not
    supported.
    """
    if os.name == "nt":
        return []
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return []
    result = []
    for path in glob.glob(os.path.join(shm_dir, "ps_*")):
        base = os.path.basename(path)
        if base.endswith("_meta") or base.endswith("_gpu"):
            continue
        stream_name = _validated_stream_name_for_base(base)
        if stream_name is not None:
            result.append(stream_name)
    return sorted(result)


def stat(name: str) -> dict[str, Any]:
    """Return validated stream metadata without attaching payload storage.

    Unlike :func:`open`, this helper never maps the CPU payload or CUDA IPC
    handle.  It is intended for managers that need to compare an existing
    stream with a declarative configuration before choosing to attach, replace,
    or report an ownership conflict.
    """
    try:
        metadata_shm = _attach_segment(_metadata_name(name))
    except FileNotFoundError as exc:
        raise _missing_name_error(name) from exc
    try:
        metadata = _MetadataView(metadata_shm.buf)
        decoded = _decode_metadata_header(metadata_shm, expected_name=name)
        flags = int(metadata._v3["flags"]) if metadata._v3 is not None else 0
        device_index = decoded["device_index"]
        return {
            "name": name,
            "shape": list(decoded["shape"]),
            "dtype": str(decoded["dtype"]),
            "size": decoded["size"],
            "gpu_enabled": decoded["gpu_enabled"],
            "gpu_device": (
                None if not decoded["gpu_enabled"] else f"cuda:{device_index}"
            ),
            "cpu_mirror": decoded["cpu_mirror"],
            "notify": bool(flags & METADATA_FLAG_NOTIFY),
            "instance_id": (
                None
                if decoded["instance_id"] is None
                else decoded["instance_id"].hex()
            ),
            "creator_pid": decoded["creator_pid"],
            "creator_alive": _pid_is_alive(decoded["creator_pid"]),
            "count": int(metadata.load_count_acquire()),
            "write_sequence": int(metadata.load_sequence_acquire()),
            "write_time": float(metadata[METADATA_INDEX_WRITE_TIME]),
        }
    finally:
        try:
            metadata_shm.close()
        except Exception:
            pass


def _guarded_read(method):
    """Count a read as in flight so close() can wake and wait for it.

    Non-blocking reads are guarded too: NumPy releases the GIL while it copies
    a large payload, so a close() in another thread could otherwise unmap the
    segment in the middle of the copy.
    """
    if inspect.iscoroutinefunction(method):

        @functools.wraps(method)
        async def _async_wrapper(self, *args, **kwargs):
            self._enter_read()
            try:
                return await method(self, *args, **kwargs)
            finally:
                self._exit_read()

        return _async_wrapper

    @functools.wraps(method)
    def _wrapper(self, *args, **kwargs):
        self._enter_read()
        try:
            return method(self, *args, **kwargs)
        finally:
            self._exit_read()

    return _wrapper


class _LockScope:
    """Context manager returned by :meth:`SharedMemory.locked`.

    A small class rather than a ``@contextmanager`` generator: the lock is
    taken on every write and pipeline frame, and a generator-based context
    costs more than the lock's own system calls.
    """

    __slots__ = ("_handle", "_timeout", "_poll_interval")

    def __init__(
        self,
        handle: SharedMemory,
        timeout: float | None,
        poll_interval: float,
    ) -> None:
        self._handle = handle
        self._timeout = timeout
        self._poll_interval = poll_interval

    def __enter__(self) -> SharedMemory:
        self._handle.acquire(
            timeout=self._timeout, poll_interval=self._poll_interval
        )
        return self._handle

    def __exit__(self, exc_type, exc, tb) -> None:
        self._handle.release()


class _WriteView:
    """Context manager returned by :meth:`SharedMemory.write_view_locked`.

    A class rather than a ``@contextmanager`` generator because shmpipeline
    opens one of these per output on every frame.  Entering validates the
    handle, marks the write in progress and returns the live payload view;
    a normal exit publishes it and an exception aborts the generation.
    """

    __slots__ = ("_handle", "_frame_id")

    def __init__(self, handle: SharedMemory, frame_id: int | None) -> None:
        self._handle = handle
        self._frame_id = frame_id

    def __enter__(self):
        return self._handle._begin_write_view(self._frame_id)

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._handle._commit_write_view()
        else:
            self._handle._abort_write()


class SharedMemory:
    """A named shared-memory stream.

    Instances are created via :func:`create` or attached to via
    :func:`open`. The object exposes shape and dtype metadata, lock
    management, read and write operations, and lifecycle helpers such as
    :meth:`close` and :meth:`unlink`.

    For GPU-backed streams, ``gpu_device`` identifies the attached CUDA device.
    When ``cpu_mirror`` is ``False``, CPU-only handles may still inspect
    metadata and take locks, but they cannot read the payload without
    reopening with a CUDA attachment.
    """

    def __init__(
        self,
        *,
        name: str,
        shape: tuple[int, ...],
        dtype: np.dtype,
        size: int,
        gpu_device: str | None,
        gpu_enabled: bool,
        cpu_mirror: bool,
        data_shm: shared_memory.SharedMemory,
        metadata_shm: shared_memory.SharedMemory,
        owner: bool,
        readonly: bool = False,
        instance_id: bytes | None = None,
        gpu_handle_shm: shared_memory.SharedMemory | None = None,
        gpu_tensor=None,
        torch_dtype=None,
    ) -> None:
        self.name = name
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.size = int(size)
        self.gpu_device = gpu_device
        self.gpu_enabled = bool(gpu_enabled)
        self.cpu_mirror = bool(cpu_mirror)
        self.owner = bool(owner)
        self.readonly = bool(readonly)
        self._instance_id = instance_id
        self._data_shm = data_shm
        self._metadata_shm = metadata_shm
        self._gpu_handle_shm = gpu_handle_shm
        self._array = np.ndarray(
            self.shape, dtype=self.dtype, buffer=self._data_shm.buf
        )
        self._metadata = _MetadataView(self._metadata_shm.buf)
        # Waitable notifications are opt-in per stream (the NOTIFY flag) and
        # only active where a futex is available; otherwise waiters poll.
        self._notify = (
            _FUTEX_AVAILABLE
            and self._metadata._v3 is not None
            and bool(self._metadata._flags() & METADATA_FLAG_NOTIFY)
        )
        self._seq_word_addr = (
            self._metadata._atomic_address("write_sequence")
            if self._notify
            else None
        )
        self._gpu_tensor = gpu_tensor
        self._torch_dtype = torch_dtype
        # Token to stamp onto the next completed write, consumed by
        # _finish_write inside the write-sequence bracket so a reader that
        # observes a stable sequence also observes the matching frame_id.
        self._pending_frame_id: int | None = None
        self._pinned_staging = None
        self._cuda_sync_events: dict[tuple[int, int, int], Any] = {}
        self._last_seen_count = int(self._metadata[METADATA_INDEX_COUNT])
        self._last_missed_writes = 0
        self._total_missed_writes = 0
        self._lock_state = _lock_state(name)
        self._lock_state_released = False
        # Lock levels acquired through *this* handle. The lock itself is
        # shared per name, so another handle's holder must not block close().
        # Every write holds the lock, so this also counts writes in progress.
        self._held_depth = 0
        # Reads in progress on this handle. close() waits for both counts
        # before unmapping, so no thread ever touches freed memory.
        self._inflight_reads = 0
        # The hot path takes the lock itself: entering the Condition runs
        # Python code and costs three times as much.
        self._inflight_lock = threading.RLock()
        self._inflight_cond = threading.Condition(self._inflight_lock)
        self._closing = False
        self._closed = False
        self._auto_unlink = False

    @property
    def instance_id(self) -> str | None:
        """Return the stream generation's hex identifier, if present."""
        return None if self._instance_id is None else self._instance_id.hex()

    @property
    def notify(self) -> bool:
        """Return whether kernel waitable notifications are active here.

        ``True`` only when the stream was created with ``notify=True`` *and* a
        futex is available on this platform; otherwise waiters poll.
        """
        return self._notify

    def __repr__(self) -> str:
        dtype_name = str(self.dtype)
        return (
            f"SharedMemory(name={self.name!r}, "
            f"shape={self.shape!r}, "
            f"dtype={dtype_name!r}, "
            f"gpu_device={self.gpu_device!r})"
        )

    @property
    def count(self) -> int:
        """Return the number of completed writes recorded on the stream."""
        self._ensure_open("read count from")
        return self._metadata.load_count_acquire()

    @property
    def last_read_count(self) -> int:
        """Return the count captured by the last successful read."""
        self._ensure_open("read last_read_count from")
        return self._last_seen_count

    @property
    def missed_writes(self) -> int:
        """Return publications skipped by the last successful read."""
        self._ensure_open("read missed_writes from")
        return self._last_missed_writes

    @property
    def total_missed_writes(self) -> int:
        """Return all publications this handle has observed as skipped."""
        self._ensure_open("read total_missed_writes from")
        return self._total_missed_writes

    def _record_read(self, count: int) -> None:
        missed = max(0, int(count) - self._last_seen_count - 1)
        self._last_missed_writes = missed
        self._total_missed_writes += missed
        self._last_seen_count = int(count)

    def _publication(
        self,
        payload: Any,
        *,
        count: int,
        frame_id: int,
        write_time: float,
    ) -> Publication:
        """Record a read and package metadata sampled in its seqlock scope."""
        missed = max(0, int(count) - self._last_seen_count - 1)
        self._record_read(count)
        return Publication(
            payload=payload,
            count=int(count),
            frame_id=int(frame_id),
            write_time=float(write_time),
            missed_publications=missed,
        )

    @property
    def write_time(self) -> float:
        """Return the UNIX timestamp of the most recent completed write."""
        self._ensure_open("read write_time from")
        return self._metadata.write_time

    @property
    def write_sequence(self) -> int:
        """Return the internal write sequence counter for the stream."""
        self._ensure_open("read write_sequence from")
        return self._metadata.load_sequence_acquire()

    @property
    def frame_id(self) -> int:
        """Return the user publication token of the most recent write.

        A writer sets this by passing ``frame_id=`` to :meth:`write`,
        :meth:`write_locked`, or :meth:`write_view`; it is published atomically
        with the write sequence. It defaults to ``0`` and is ``0`` on legacy v2
        streams. For a torn-free value paired with its payload, read it inside
        the same lock scope that snapshots the data (or verify the sequence did
        not change), exactly like a lock-free payload read.
        """
        self._ensure_open("read frame_id from")
        return int(self._metadata.frame_id)

    @property
    def creator_pid(self) -> int:
        """Return the PID of the process that created the stream."""
        self._ensure_open("read creator_pid from")
        return int(self._metadata[METADATA_INDEX_CREATOR_PID])

    @property
    def age(self) -> float:
        """Return seconds elapsed since the most recent completed write.

        Returns ``math.inf`` when the stream has never received a completed
        write. Lets consumers detect stale data from an idle or dead producer
        without any producer-side heartbeat thread — every completed write
        already stamps ``write_time``.
        """
        self._ensure_open("read age from")
        written = self._metadata.write_time
        if written <= 0.0:
            return math.inf
        return max(0.0, time.time() - written)

    def is_stale(self, max_age: float) -> bool:
        """Return ``True`` if the latest write is older than ``max_age`` s.

        A never-written stream is always stale. ``max_age`` must be positive.
        """
        if max_age <= 0:
            raise ValueError("max_age must be positive")
        return self.age > float(max_age)

    def producer_alive(self) -> bool:
        """Return whether the creating process is still running.

        Best-effort, single-host, POSIX liveness based on the recorded creator
        PID: it cannot observe producers on other hosts and can be fooled by
        PID reuse. It complements — does not replace — the seqlock/lock-owner
        machinery that detects a writer dying *mid-write*; use this to notice a
        producer that exited cleanly between writes.
        """
        self._ensure_open("check producer liveness for")
        return _pid_is_alive(int(self._metadata[METADATA_INDEX_CREATOR_PID]))

    def _ensure_open(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(
                f"cannot {operation} closed shared memory {self.name!r}; "
                f"reopen it with pyshmem.open({self.name!r})"
            )

    def _enter_read(self) -> None:
        with self._inflight_lock:
            self._ensure_open("read from")
            if self._closing:
                raise RuntimeError(
                    f"cannot read from shared memory {self.name!r} while it "
                    "is being closed"
                )
            self._inflight_reads += 1

    def _exit_read(self) -> None:
        with self._inflight_lock:
            self._inflight_reads -= 1
            # Only close() ever waits on the condition, and it sets _closing
            # under this same lock before waiting, so a reader that leaves
            # before then has nobody to wake.
            if self._closing:
                self._inflight_cond.notify_all()

    def _enter_lock_scope(self) -> None:
        """Count one lock level; the caller holds the per-name thread lock."""
        with self._inflight_lock:
            # close() may have run while this thread waited for the lock. A
            # nested level is still allowed while close() waits for the scope
            # around it to end.
            self._ensure_open("acquire")
            if self._closing and not self._held_depth:
                raise RuntimeError(
                    f"cannot acquire shared memory {self.name!r} while it is "
                    "being closed"
                )
            self._held_depth += 1

    def _exit_lock_scope(self) -> None:
        with self._inflight_lock:
            self._held_depth = max(0, self._held_depth - 1)
            if self._closing:
                self._inflight_cond.notify_all()

    def _raise_if_closing(self) -> None:
        if self._closing:
            raise RuntimeError(
                f"shared memory {self.name!r} was closed while a read was "
                "waiting on it"
            )

    def _ensure_writable(self, operation: str) -> None:
        if self.readonly:
            raise PermissionError(
                f"cannot {operation} read-only shared memory {self.name!r}"
            )

    def _lock_owned_by_current_thread(self) -> bool:
        return self._lock_state.owner_thread_id == threading.get_ident()

    def _sample_publication_state(
        self, *, timeout: float | None, poll_interval: float
    ) -> tuple[int, int]:
        """Load sequence/count behind an OS-lock acquire/release barrier.

        Writers hold the same process-shared file lock from the odd sequence
        publication through the payload copy and final even publication. A
        reader briefly acquiring that lock before each sequence sample creates
        an OS synchronization edge without holding the lock during the payload
        copy itself. The second sample detects a writer that raced with the
        copy, preserving seqlock retry behavior.
        """
        atomic_state = self._metadata.load_publication_state_acquire()
        if atomic_state is not None:
            return atomic_state
        if self._lock_owned_by_current_thread():
            return (
                int(self._metadata[METADATA_INDEX_WRITE_SEQUENCE]),
                int(self._metadata[METADATA_INDEX_COUNT]),
            )

        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        if deadline is None:
            acquired_thread_lock = self._lock_state.thread_lock.acquire()
        else:
            acquired_thread_lock = self._lock_state.thread_lock.acquire(
                timeout=max(0.0, deadline - time.monotonic())
            )
        if not acquired_thread_lock:
            raise TimeoutError("timed out waiting for publication barrier")

        file_locked = False
        try:
            self._lock_state.refresh_if_stale()
            _acquire_file_lock(
                self._lock_state.file_handle,
                timeout=(
                    None
                    if deadline is None
                    else max(0.0, deadline - time.monotonic())
                ),
                poll_interval=poll_interval,
            )
            file_locked = True
            return (
                int(self._metadata[METADATA_INDEX_WRITE_SEQUENCE]),
                int(self._metadata[METADATA_INDEX_COUNT]),
            )
        finally:
            if file_locked:
                _release_file_lock(self._lock_state.file_handle)
            self._lock_state.thread_lock.release()

    def _invalidate_abandoned_write(self, observed_sequence: int) -> bool:
        """Mark an odd generation invalid after its writer process died."""
        owner_pid = int(self._metadata[METADATA_INDEX_LOCK_OWNER_PID])
        if owner_pid <= 0 or _pid_is_alive(owner_pid):
            return False
        try:
            self.acquire(timeout=0.0)
        except TimeoutError:
            return False
        try:
            current = self._metadata.load_sequence_acquire()
            if current == observed_sequence and current > 0 and current % 2:
                self._metadata.store_sequence_release(-current)
                return True
            return current < 0
        finally:
            self.release()

    def _wait_for_stable_writer(
        self, poll_interval: float, timeout: float | None = None
    ) -> int:
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            sequence, _ = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if sequence < 0:
                raise InconsistentStreamError(
                    f"stream {self.name!r} contains an incomplete write; "
                    "a successful write is required before it can be read"
                )
            if sequence % 2 == 0:
                return sequence
            if self._invalidate_abandoned_write(sequence):
                raise InconsistentStreamError(
                    f"writer process for stream {self.name!r} exited during "
                    "a write; a successful write is required before it can "
                    "be read"
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for a stable write on {self.name!r}"
                )
            time.sleep(poll_interval)
            self._raise_if_closing()

    def _finish_write(self) -> None:
        count = self._metadata.load_count_acquire() + 1
        sequence = self._metadata.load_sequence_owned() + 1
        self._metadata.write_time = time.time()
        # Stamp the token before the releasing sequence store so it is covered
        # by the same publication bracket readers verify.
        if self._pending_frame_id is not None:
            self._metadata.frame_id = self._pending_frame_id
            self._pending_frame_id = None
        self._metadata.store_count_release(count)
        self._metadata.store_sequence_release(sequence)
        if self._notify:
            _futex_wake(self._seq_word_addr)

    def _mark_write_started(self) -> None:
        sequence = self._metadata.load_sequence_owned()
        if sequence < 0:
            # A previous copy failed or its writer died.  The new write fully
            # replaces the payload, so start a fresh odd generation beyond it.
            sequence = abs(sequence)
            self._metadata.store_sequence_release(
                sequence + 2 if sequence % 2 else sequence + 1,
                write_started=True,
            )
            return
        self._metadata.store_sequence_release(sequence + 1, write_started=True)

    def _abort_write(self) -> None:
        """Publish an invalid generation without claiming partial data."""
        self._pending_frame_id = None
        sequence = self._metadata.load_sequence_owned()
        if sequence >= 0:
            self._metadata.store_sequence_release(-max(sequence, 1))
        if self._notify:
            _futex_wake(self._seq_word_addr)

    def _park_cap(self, remaining: float | None) -> float:
        return (
            _NOTIFY_MAX_PARK
            if remaining is None
            else min(remaining, _NOTIFY_MAX_PARK)
        )

    def _park_once(self, cap: float, observed_sequence: int) -> None:
        # Block only while the futex word still holds the sequence the caller
        # evaluated its wait condition against.  A publication after that
        # sample changes the word, so the kernel's compare-and-block returns
        # at once instead of sleeping (no lost wakeup).  Re-reading the word
        # here instead would let a publication that landed between the
        # caller's check and this park go unnoticed until the cap expired.
        _futex_wait(self._seq_word_addr, observed_sequence, cap)

    def _wait_for_publication(
        self,
        poll_interval: float,
        remaining: float | None,
        observed_sequence: int,
    ) -> None:
        """Wait one step for a publication after ``observed_sequence``.

        On notify-enabled streams this parks in the kernel on the shared
        ``write_sequence`` word (waking the instant a producer publishes, or
        after a capped interval so dead-writer detection still runs); otherwise
        it sleeps for ``poll_interval``.  ``observed_sequence`` must be the
        sequence sampled before the caller decided to wait.
        """
        if self._notify and self._seq_word_addr is not None:
            cap = self._park_cap(remaining)
            if cap > 0:
                self._park_once(cap, observed_sequence)
        else:
            time.sleep(poll_interval)
        self._raise_if_closing()

    async def _wait_for_publication_async(
        self,
        poll_interval: float,
        remaining: float | None,
        observed_sequence: int,
    ) -> None:
        """Async counterpart of :meth:`_wait_for_publication`.

        The blocking futex park is offloaded to a worker thread so it never
        stalls the event loop.
        """
        if self._notify and self._seq_word_addr is not None:
            cap = self._park_cap(remaining)
            if cap > 0:
                await asyncio.to_thread(
                    self._park_once, cap, observed_sequence
                )
        else:
            await asyncio.sleep(poll_interval)
        self._raise_if_closing()

    def _lock_metadata_on_acquire(self) -> None:
        self._metadata.set_lock_owner(os.getpid(), self._lock_state.depth)

    def _lock_metadata_on_release(self) -> None:
        if self._lock_state.depth == 0:
            self._metadata.set_lock_owner(0, 0)
            return
        self._metadata[METADATA_INDEX_LOCK_DEPTH] = self._lock_state.depth

    def _read_consistent_cpu(
        self, poll_interval: float, out=None, timeout: float | None = None
    ):
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            start_sequence = self._wait_for_stable_writer(
                poll_interval, timeout=remaining
            )
            if out is not None:
                np.copyto(out, self._array)
                result = out
            else:
                result = np.copy(self._array)
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            end_sequence, end_count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if start_sequence == end_sequence:
                self._record_read(end_count)
                return result

    def _read_publication_consistent_cpu(
        self, poll_interval: float, out=None, timeout: float | None = None
    ) -> Publication:
        """Return a CPU payload and its metadata from one verified sequence."""
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            start_sequence = self._wait_for_stable_writer(
                poll_interval, timeout=remaining
            )
            if out is not None:
                np.copyto(out, self._array)
                payload = out
            else:
                payload = np.copy(self._array)
            # These fields are read before the closing sequence sample.  If a
            # writer races any part of this block, the sequence retry below
            # discards the whole candidate rather than mixing generations.
            frame_id = self._metadata.frame_id
            write_time = self._metadata.write_time
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            end_sequence, end_count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if start_sequence == end_sequence:
                return self._publication(
                    payload,
                    count=end_count,
                    frame_id=frame_id,
                    write_time=write_time,
                )

    def _read_consistent_gpu(
        self, poll_interval: float, timeout: float | None = None
    ):
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            start_sequence = self._wait_for_stable_writer(
                poll_interval, timeout=remaining
            )
            result = self._gpu_tensor.clone()
            _synchronize_cuda_operation(
                self.gpu_device, self._cuda_sync_events
            )
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            end_sequence, end_count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if start_sequence == end_sequence:
                self._record_read(end_count)
                return result

    def _read_publication_consistent_gpu(
        self, poll_interval: float, timeout: float | None = None
    ) -> Publication:
        """Return a CUDA payload and metadata from one verified sequence."""
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            start_sequence = self._wait_for_stable_writer(
                poll_interval, timeout=remaining
            )
            payload = self._gpu_tensor.clone()
            _synchronize_cuda_operation(
                self.gpu_device, self._cuda_sync_events
            )
            frame_id = self._metadata.frame_id
            write_time = self._metadata.write_time
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            end_sequence, end_count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if start_sequence == end_sequence:
                return self._publication(
                    payload,
                    count=end_count,
                    frame_id=frame_id,
                    write_time=write_time,
                )

    def acquire(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 1e-3,
    ) -> None:
        """Acquire the cross-process write lock for the stream.

        The lock is re-entrant within the current thread. When ``timeout`` is
        provided, a :class:`TimeoutError` is raised if the lock cannot be
        acquired before the deadline.
        """
        self._ensure_open("acquire")
        self._ensure_writable("acquire the write lock for")
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        if deadline is None:
            acquired_thread_lock = self._lock_state.thread_lock.acquire()
        else:
            remaining = max(0.0, deadline - time.monotonic())
            acquired_thread_lock = self._lock_state.thread_lock.acquire(
                timeout=remaining
            )
        if not acquired_thread_lock:
            raise TimeoutError("timed out waiting for shared memory lock")
        try:
            self._enter_lock_scope()
        except Exception:
            self._lock_state.thread_lock.release()
            raise
        thread_id = threading.get_ident()
        if self._lock_state.owner_thread_id == thread_id:
            self._lock_state.depth += 1
            self._lock_metadata_on_acquire()
            return

        # We hold thread_lock and own no file lock (depth 0), so it is safe to
        # rebind a stale handle left behind by an unlink()/recreate cycle
        # before we take the cross-process lock.
        try:
            self._lock_state.refresh_if_stale()
            _acquire_file_lock(
                self._lock_state.file_handle,
                timeout=(
                    None
                    if deadline is None
                    else max(0.0, deadline - time.monotonic())
                ),
                poll_interval=poll_interval,
            )
        except BaseException:
            self._exit_lock_scope()
            self._lock_state.thread_lock.release()
            raise

        self._lock_state.owner_thread_id = thread_id
        self._lock_state.depth = 1
        self._lock_metadata_on_acquire()

    def release(self) -> None:
        """Release one level of the current thread's re-entrant lock state."""
        self._ensure_open("release")
        thread_id = threading.get_ident()
        if self._lock_state.owner_thread_id is None:
            raise RuntimeError("cannot release an unlocked shared memory lock")
        if self._lock_state.owner_thread_id != thread_id:
            raise RuntimeError("cannot release a lock owned by another thread")

        self._lock_state.depth -= 1
        self._lock_metadata_on_release()
        if self._lock_state.depth == 0:
            self._lock_state.owner_thread_id = None
            _release_file_lock(self._lock_state.file_handle)
        # Last: close() may unmap the segments as soon as the count is zero.
        self._exit_lock_scope()
        self._lock_state.thread_lock.release()

    def locked(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 1e-3,
    ) -> _LockScope:
        """Return a context manager for the stream lock.

        Entering it acquires the lock (see :meth:`acquire`) and yields this
        handle; leaving it releases one lock level.
        """
        return _LockScope(self, timeout, poll_interval)

    @classmethod
    def _create(
        cls,
        name: str,
        *,
        shape: Sequence[int],
        dtype: Any = np.float32,
        size: int | None = None,
        gpu_device: str | int | None = None,
        cpu_mirror: bool | None = None,
        notify: bool = False,
    ) -> "SharedMemory":
        _encode_stream_name(name)  # validate length before allocating segments
        normalized_shape = _normalize_shape(shape)
        normalized_dtype = _normalize_dtype(dtype)
        normalized_size = _normalize_size(
            normalized_shape, normalized_dtype, size
        )
        resolved_gpu = _normalize_gpu_device(gpu_device)
        cpu_mirror_enabled = _normalize_cpu_mirror(resolved_gpu, cpu_mirror)
        torch_dtype = (
            _torch_dtype_for(normalized_dtype)
            if resolved_gpu is not None
            else None
        )

        try:
            data_shm = _attach_segment(
                _data_name(name), create=True, size=normalized_size
            )
        except FileExistsError as exc:
            raise _duplicate_name_error(name) from exc

        try:
            metadata_shm = _attach_segment(
                _metadata_name(name),
                create=True,
                size=METADATA_TOTAL_BYTES,
            )
        except FileExistsError as exc:
            try:
                data_shm.close()
                data_shm.unlink()
            except Exception:
                pass
            raise _duplicate_name_error(name) from exc

        gpu_handle_shm = None
        gpu_tensor = None
        try:
            array = np.ndarray(
                normalized_shape, dtype=normalized_dtype, buffer=data_shm.buf
            )
            array.fill(0)
            metadata = _MetadataView(metadata_shm.buf, initialize=True)
            instance_id = secrets.token_bytes(16)
            metadata.set_instance_id(instance_id)

            if resolved_gpu is not None:
                gpu_tensor, gpu_handle_shm = _create_gpu_tensor_and_handle(
                    name=name,
                    shape=normalized_shape,
                    torch_dtype=torch_dtype,
                    gpu_device=resolved_gpu,
                )

            metadata[METADATA_INDEX_VERSION] = METADATA_VERSION
            metadata[METADATA_INDEX_COUNT] = 0
            metadata[METADATA_INDEX_DTYPE] = _dtype_to_code(normalized_dtype)
            metadata[METADATA_INDEX_NDIM] = len(normalized_shape)
            metadata[METADATA_INDEX_SIZE] = normalized_size
            metadata[METADATA_INDEX_GPU_ENABLED] = (
                1 if resolved_gpu is not None else 0
            )
            metadata[METADATA_INDEX_DEVICE_INDEX] = (
                -1 if resolved_gpu is None else resolved_gpu.index
            )
            metadata[METADATA_INDEX_CREATOR_PID] = os.getpid()
            metadata[METADATA_INDEX_WRITE_TIME] = 0.0
            metadata[METADATA_INDEX_WRITE_SEQUENCE] = 0
            metadata[METADATA_INDEX_LOCK_OWNER_PID] = 0
            metadata[METADATA_INDEX_LOCK_DEPTH] = 0
            metadata[METADATA_INDEX_CPU_MIRROR_ENABLED] = (
                1 if cpu_mirror_enabled else 0
            )
            if notify:
                metadata._v3["flags"] = (
                    int(metadata._v3["flags"]) | METADATA_FLAG_NOTIFY
                )
            for index, axis in enumerate(normalized_shape):
                metadata[METADATA_INDEX_SHAPE_START + index] = axis
            _write_stream_name(metadata_shm, name)
            _finalize_header_crc(metadata_shm)
        except Exception:
            try:
                data_shm.close()
                data_shm.unlink()
            except Exception:
                pass
            try:
                metadata_shm.close()
                metadata_shm.unlink()
            except Exception:
                pass
            if gpu_handle_shm is not None:
                try:
                    gpu_handle_shm.close()
                    gpu_handle_shm.unlink()
                except Exception:
                    pass
            # Remove any stale weakref entry inserted by
            # _create_gpu_tensor_and_handle.
            _LOCAL_GPU_TENSORS.pop(name, None)
            raise

        return cls(
            name=name,
            shape=normalized_shape,
            dtype=normalized_dtype,
            size=normalized_size,
            gpu_device=None if resolved_gpu is None else str(resolved_gpu),
            gpu_enabled=resolved_gpu is not None,
            cpu_mirror=cpu_mirror_enabled,
            data_shm=data_shm,
            metadata_shm=metadata_shm,
            owner=True,
            instance_id=instance_id,
            gpu_handle_shm=gpu_handle_shm,
            gpu_tensor=gpu_tensor,
            torch_dtype=torch_dtype,
        )

    @classmethod
    def _open(
        cls,
        name: str,
        *,
        gpu_device: str | int | bool | None = None,
        readonly: bool = False,
    ) -> "SharedMemory":
        try:
            metadata_shm = _attach_segment(_metadata_name(name))
        except FileNotFoundError as exc:
            raise _missing_name_error(name) from exc
        try:
            _MetadataView(metadata_shm.buf)
        except ValueError as exc:
            metadata_shm.close()
            raise ValueError(
                f"{name!r} does not contain a supported pyshmem metadata block"
            ) from exc

        try:
            decoded = _decode_metadata_header(metadata_shm, expected_name=name)
        except ValueError:
            metadata_shm.close()
            raise
        dtype = decoded["dtype"]
        shape = decoded["shape"]
        size = decoded["size"]
        gpu_enabled = decoded["gpu_enabled"]
        device_index = decoded["device_index"]
        creator_pid = decoded["creator_pid"]
        cpu_mirror_enabled = decoded["cpu_mirror"]

        try:
            data_shm = _attach_segment(_data_name(name))
        except FileNotFoundError as exc:
            metadata_shm.close()
            raise _missing_name_error(name) from exc
        # The data segment must be large enough to hold the declared payload.
        # macOS and Windows round the mapping up to a page, so require "at
        # least" rather than an exact match; a corrupt metadata declaring a
        # payload larger than the physical mapping is still rejected.
        if data_shm.size < size:
            metadata_shm.close()
            data_shm.close()
            raise ValueError(
                f"data segment for {name!r} is smaller than its metadata "
                f"declares: need at least {size}, got {data_shm.size}"
            )

        resolved_gpu = None
        gpu_tensor = None
        gpu_handle_shm = None
        torch_dtype = None
        if gpu_enabled and gpu_device is False:
            # Explicit CPU-only attach: read the host mirror without mapping
            # the producer's CUDA tensor.  Only viable when a mirror exists.
            if not cpu_mirror_enabled:
                metadata_shm.close()
                data_shm.close()
                raise ValueError(
                    f"{name!r} is a GPU stream without a CPU mirror; cannot "
                    "open it CPU-only (recreate it with cpu_mirror=True)"
                )
        elif gpu_enabled:
            try:
                target_device, strict = _resolve_open_target_device(
                    name, device_index, gpu_device, cpu_mirror_enabled
                )
                if target_device is not None:
                    torch_dtype = _torch_dtype_for(dtype)
                    try:
                        gpu_tensor, gpu_handle_shm = (
                            _open_gpu_tensor_from_handle(
                                name=name,
                                shape=shape,
                                torch_dtype=torch_dtype,
                                creator_pid=creator_pid,
                            )
                        )
                        resolved_gpu = target_device
                    except Exception:
                        # The IPC handle could not be mapped (e.g. the producer
                        # process exited).  Fall back to the CPU mirror when
                        # the stream has one and the device was not requested
                        # explicitly; otherwise the failure is fatal.
                        if strict or not cpu_mirror_enabled:
                            raise
                        resolved_gpu = None
                        gpu_tensor = None
                        gpu_handle_shm = None
                        torch_dtype = None
            except Exception:
                metadata_shm.close()
                data_shm.close()
                raise

        return cls(
            name=name,
            shape=shape,
            dtype=dtype,
            size=size,
            gpu_device=None if resolved_gpu is None else str(resolved_gpu),
            gpu_enabled=gpu_enabled,
            cpu_mirror=cpu_mirror_enabled,
            data_shm=data_shm,
            metadata_shm=metadata_shm,
            owner=False,
            readonly=readonly,
            instance_id=decoded["instance_id"],
            gpu_handle_shm=gpu_handle_shm,
            gpu_tensor=gpu_tensor,
            torch_dtype=torch_dtype,
        )

    def close(self, *, timeout: float = 5.0) -> None:
        """Close this local handle without destroying the underlying stream.

        Reads blocked on this handle in other threads are woken and raise
        ``RuntimeError``; close waits up to ``timeout`` seconds for them, and
        for writes and lock scopes in progress on this handle, to end before
        unmapping the segments. Later calls raise ``RuntimeError``. When
        something is still in progress after ``timeout``, close raises
        ``RuntimeError`` and leaves the handle open.
        """
        if self._closed:
            return
        # Lock levels of this thread cannot end while it waits here; they are
        # released below.
        own_lock = self._lock_owned_by_current_thread()
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._inflight_cond:
            self._closing = True
            while self._inflight_reads or (self._held_depth and not own_lock):
                if self._notify and self._seq_word_addr is not None:
                    _futex_wake(self._seq_word_addr)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._closing = False
                    if self._inflight_reads:
                        raise RuntimeError(
                            f"cannot close shared memory {self.name!r}: "
                            f"{self._inflight_reads} read(s) did not finish"
                        )
                    raise RuntimeError(
                        "cannot close shared memory while another thread "
                        "owns its lock"
                    )
                self._inflight_cond.wait(min(remaining, 0.05))
            if self._closed:  # another thread closed it meanwhile
                return
            # Only this handle's levels: another handle that holds the
            # per-name lock keeps it, and keeps the shared lock state alive.
            while self._held_depth:
                self.release()
            self._closed = True
        for segment in (
            self._gpu_handle_shm,
            self._metadata_shm,
            self._data_shm,
        ):
            if segment is None:
                continue
            try:
                segment.close()
            except Exception:
                pass
        self._gpu_handle_shm = None
        self._metadata_shm = None
        self._data_shm = None
        # Release a *consumer's* mapped CUDA tensor here so torch decrements
        # the producer's cross-process IPC ref counter; without this the
        # producer can never reclaim the GPU allocation (the counter stays
        # non-zero) and GPU memory grows with every attach.  The owner keeps
        # its reference on close so the stream remains mappable and reopenable
        # in-process; the owner only releases it in :meth:`unlink`, when the
        # stream is destroyed.
        if self._gpu_tensor is not None and not self.owner:
            self._gpu_tensor = None
        self._pinned_staging = None
        self._cuda_sync_events.clear()
        if not self._lock_state_released:
            _release_lock_state(self._lock_state)
            self._lock_state_released = True

    def unlink(self) -> None:
        """Destroy the underlying named shared-memory stream."""
        self._ensure_writable("unlink")
        had_gpu_tensor = self._gpu_tensor is not None
        self.close()
        # The stream is being destroyed: drop the owner's CUDA tensor too
        # (close keeps it for the owner) so the producer memory can be freed,
        # then prompt torch to reclaim any IPC blocks whose consumers have
        # released them.
        self._gpu_tensor = None
        unlink(self.name, _expected_instance_id=self._instance_id)
        if had_gpu_tensor:
            _collect_cuda_ipc()

    def delete(self) -> None:
        """Alias for :meth:`unlink`."""
        self.unlink()

    def clear(self) -> None:
        """Reset the current payload to zeros and record a new write."""
        self._ensure_open("clear")
        self._ensure_writable("clear")
        if (
            self.gpu_enabled
            and self._gpu_tensor is None
            and not self.cpu_mirror
        ):
            raise RuntimeError(
                "cannot clear GPU shared memory without a GPU attachment; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )
        with self.locked():
            self._mark_write_started()
            try:
                if self._gpu_tensor is not None:
                    self._gpu_tensor.zero_()
                if self.cpu_mirror:
                    self._array.fill(0)
                if self._gpu_tensor is not None:
                    _synchronize_cuda_operation(
                        self.gpu_device, self._cuda_sync_events
                    )
            except BaseException:
                self._abort_write()
                raise
            else:
                self._finish_write()

    def pinned_buffer(self):
        """Return a reusable pinned CPU tensor for this GPU handle.

        Fill the returned tensor (or its zero-copy NumPy view) and pass it to
        :meth:`write` for a direct pinned host-to-device transfer. The buffer
        belongs to this handle and is released by :meth:`close`.
        """
        self._ensure_open("allocate a pinned buffer for")
        self._ensure_writable("allocate a pinned write buffer for")
        if self._gpu_tensor is None:
            raise RuntimeError(
                "pinned_buffer() requires a GPU-attached stream handle"
            )
        if self._pinned_staging is None:
            self._pinned_staging = torch.empty(
                self.shape,
                dtype=self._torch_dtype,
                device="cpu",
                pin_memory=True,
            )
        return self._pinned_staging

    def write(self, value: Any, *, frame_id: int | None = None) -> None:
        """Write a full payload into the stream.

        ``value`` must match the configured shape. CPU-backed streams accept
        values understood by :func:`numpy.asarray`; GPU-backed streams also
        accept CUDA tensors on the configured device.

        ``frame_id`` optionally stamps a user publication token onto this
        write, published atomically with the write sequence. It is left
        unchanged when omitted. See :attr:`frame_id`.
        """
        self._ensure_open("write to")
        self._ensure_writable("write to")
        tensor = None
        array = None
        if self._gpu_tensor is not None:
            tensor = _gpu_write_source(value, self._torch_dtype)
            if tuple(tensor.shape) != self.shape:
                message = (
                    f"expected shape {self.shape}, got {tuple(tensor.shape)}"
                )
                raise ValueError(message)
        elif self.gpu_enabled and not self.cpu_mirror:
            raise RuntimeError(
                "cannot write to GPU shared memory without a GPU attachment; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )
        else:
            array = np.asarray(value, dtype=self.dtype)
            if tuple(array.shape) != self.shape:
                message = (
                    f"expected shape {self.shape}, got {tuple(array.shape)}"
                )
                raise ValueError(message)

        with self.locked():
            self._pending_frame_id = frame_id
            self._mark_write_started()
            try:
                if tensor is not None:
                    # A CPU source copies directly into shared CUDA storage;
                    # avoid a temporary GPU allocation and second D2D copy.
                    self._gpu_tensor.copy_(tensor)
                    if self.cpu_mirror:
                        np.copyto(self._array, tensor.detach().cpu().numpy())
                    _synchronize_cuda_operation(
                        self.gpu_device, self._cuda_sync_events
                    )
                else:
                    np.copyto(self._array, array)
            except BaseException:
                self._abort_write()
                raise
            else:
                self._finish_write()

    @_guarded_read
    def read(
        self,
        *,
        safe: bool = True,
        poll_interval: float = 1e-6,
        out=None,
        timeout: float | None = None,
    ):
        """Read the current payload from the stream.

        When ``safe`` is ``True``, the method returns a consistent snapshot of
        the latest completed write. When ``safe`` is ``False``, the caller must
        already own the stream lock via :meth:`locked` or :meth:`acquire`.

        ``out`` may be a pre-allocated NumPy array with the correct shape and
        dtype; when supplied for CPU streams, the data is written into it
        directly without allocating a result.  ``out`` is not supported for
        GPU streams or in ``safe=False`` mode.

        ``timeout`` bounds how long a safe read waits for an in-progress write
        to finish.  A writer that exits mid-write raises
        :class:`InconsistentStreamError` immediately; a successful replacement
        write makes the stream readable again.
        """
        self._ensure_open("read from")
        if not safe:
            self._ensure_writable("take an unsafe shared view from")
        if out is not None and (self._gpu_tensor is not None or not safe):
            raise ValueError(
                "out is supported only for safe CPU reads; pass a NumPy "
                "destination buffer to a CPU-backed handle"
            )
        if not safe:
            if not self._lock_owned_by_current_thread():
                raise RuntimeError(
                    "safe=False requires an active 'with shm.locked()' block"
                )
            self._record_read(self.count)
            if self._gpu_tensor is not None:
                return self._gpu_tensor
            if self.gpu_enabled and not self.cpu_mirror:
                raise RuntimeError(
                    f"GPU stream {self.name!r} is not attached on this handle "
                    "and has no CPU mirror; open it from a process with "
                    "access to its CUDA device"
                )
            return self._array

        if self._gpu_tensor is not None:
            return self._read_consistent_gpu(poll_interval, timeout=timeout)
        if self.gpu_enabled and not self.cpu_mirror:
            raise RuntimeError(
                "GPU shared memory was created without cpu_mirror=True; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )
        return self._read_consistent_cpu(
            poll_interval, out=out, timeout=timeout
        )

    @_guarded_read
    def read_publication(
        self,
        *,
        safe: bool = True,
        poll_interval: float = 1e-6,
        out=None,
        timeout: float | None = None,
    ) -> Publication:
        """Read the current payload and its publication metadata atomically.

        The returned :class:`Publication` contains a matching payload,
        completed ``count``, user ``frame_id``, and ``write_time`` from one
        seqlock-verified publication.  It is the metadata-safe counterpart to
        calling :meth:`read` and then separate metadata properties.

        The safe default returns an owned CPU array or CUDA tensor snapshot.
        As with :meth:`read`, ``out`` is supported only for safe CPU reads.
        With ``safe=False`` the caller must hold :meth:`locked`; the returned
        payload is a borrowed backing view and is valid only within that lock
        scope.
        """
        self._ensure_open("read a publication from")
        if not safe:
            self._ensure_writable("take an unsafe publication view from")
        if out is not None and (self._gpu_tensor is not None or not safe):
            raise ValueError(
                "out is supported only for safe CPU publication reads; pass "
                "a NumPy destination buffer to a CPU-backed handle"
            )
        if not safe:
            if not self._lock_owned_by_current_thread():
                raise RuntimeError(
                    "safe=False requires an active 'with shm.locked()' block"
                )
            count = self.count
            payload = (
                self._gpu_tensor
                if self._gpu_tensor is not None
                else self._array
            )
            if (
                self.gpu_enabled
                and self._gpu_tensor is None
                and not self.cpu_mirror
            ):
                raise RuntimeError(
                    f"GPU stream {self.name!r} is not attached on this handle "
                    "and has no CPU mirror; open it from a process with "
                    "access to its CUDA device"
                )
            return self._publication(
                payload,
                count=count,
                frame_id=self._metadata.frame_id,
                write_time=self._metadata.write_time,
            )

        if self._gpu_tensor is not None:
            return self._read_publication_consistent_gpu(
                poll_interval, timeout=timeout
            )
        if self.gpu_enabled and not self.cpu_mirror:
            raise RuntimeError(
                "GPU shared memory was created without cpu_mirror=True; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )
        return self._read_publication_consistent_cpu(
            poll_interval, out=out, timeout=timeout
        )

    @_guarded_read
    def read_new(
        self,
        *,
        timeout: float | None = None,
        safe: bool = True,
        poll_interval: float = 1e-5,
        out=None,
    ):
        """Block until a new write arrives, then return its payload.

        ``out`` is forwarded to :meth:`read`: a pre-allocated NumPy array
        receives the payload directly (zero-alloc) for CPU streams.

        This is **edge-triggered relative to the moment it is called**: it
        snapshots the current publication count on entry and returns on the
        first write whose count differs. It answers "is there anything newer
        than *now*?", not "has the count reached *N*?" Consequences:

        * It never guarantees you observe *every* write. On a busy stream a
          single call returns the latest value and silently steps over any
          writes published between your previous read and this call — the
          capacity-one latest-value contract. Use ``missed_writes`` /
          ``total_missed_writes`` to see how many were skipped.
        * **Do not use it for synchronous request/response ("ping-pong")
          topologies** where the producer blocks waiting for your reply. If
          the request is published in the gap before this call snapshots its
          baseline, the write is folded into the baseline and this call waits
          for the *next* one, which never arrives because the producer is
          blocked — a deadlock. For lock-step exchanges, poll the level
          instead: capture ``n = shm.count`` before issuing the request, then
          wait until ``shm.count`` advances past ``n`` (a level check cannot
          miss an already-published edge).
        """
        self._ensure_open("read from")
        baseline = self.count
        start = time.monotonic()
        while True:
            # Skip polling count while a write is in progress (odd sequence).
            sequence = self.write_sequence
            count = self.count
            if sequence >= 0 and sequence % 2 == 0 and count == baseline:
                if timeout is not None and (time.monotonic() - start) >= float(
                    timeout
                ):
                    raise TimeoutError(
                        f"timed out waiting for a new write on {self.name!r}"
                    )
                remaining = (
                    None
                    if timeout is None
                    else max(0.0, float(timeout) - (time.monotonic() - start))
                )
                self._wait_for_publication(poll_interval, remaining, sequence)
                continue
            remaining = (
                None
                if timeout is None
                else max(0.0, float(timeout) - (time.monotonic() - start))
            )
            sequence, count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if sequence < 0:
                raise InconsistentStreamError(
                    f"stream {self.name!r} contains an incomplete write; "
                    "a successful write is required before it can be read"
                )
            if sequence % 2 == 1 and self._invalidate_abandoned_write(
                sequence
            ):
                raise InconsistentStreamError(
                    f"writer process for stream {self.name!r} exited during "
                    "a write; a successful write is required before it can "
                    "be read"
                )
            if sequence % 2 == 0 and count != baseline:
                break
            if timeout is not None and (time.monotonic() - start) >= float(
                timeout
            ):
                raise TimeoutError(
                    f"timed out waiting for a new write on {self.name!r}"
                )
            remaining = (
                None
                if timeout is None
                else max(0.0, float(timeout) - (time.monotonic() - start))
            )
            self._wait_for_publication(poll_interval, remaining, sequence)
        remaining = (
            None
            if timeout is None
            else max(0.0, float(timeout) - (time.monotonic() - start))
        )
        return self.read(safe=safe, out=out, timeout=remaining)

    @_guarded_read
    def read_new_publication(
        self,
        *,
        timeout: float | None = None,
        safe: bool = True,
        poll_interval: float = 1e-5,
        out=None,
    ) -> Publication:
        """Wait for a new write, then return its atomic publication snapshot.

        This has the same edge-triggered, capacity-one semantics as
        :meth:`read_new`; intermediate publications may be skipped and are
        reported in ``Publication.missed_publications``.
        """
        self._ensure_open("read a publication from")
        baseline = self.count
        start = time.monotonic()
        self._wait_for_count(baseline, timeout, poll_interval)
        remaining = (
            None
            if timeout is None
            else max(0.0, float(timeout) - (time.monotonic() - start))
        )
        return self.read_publication(
            safe=safe,
            poll_interval=poll_interval,
            out=out,
            timeout=remaining,
        )

    @_guarded_read
    def wait_for_count(
        self,
        *,
        after: int,
        timeout: float | None = None,
        poll_interval: float = 1e-5,
    ) -> int:
        """Wait until a completed publication count is greater than ``after``.

        This is the level-triggered counterpart to :meth:`read_new`.  It is
        safe for lock-step pipelines and request/reply exchanges because a
        publication that happened before this method was called still
        satisfies the level check.  On notify-enabled Linux streams the wait
        parks on the shared futex; other platforms use the normal polling
        fallback.
        """
        self._ensure_open("wait for a write on")
        try:
            baseline = int(after)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("after must be an integer") from exc
        if baseline < 0:
            raise ValueError("after must be non-negative")
        return self._wait_for_count(baseline, timeout, poll_interval)

    def _wait_for_count(
        self, baseline: int, timeout: float | None, poll_interval: float
    ) -> int:
        """Body of :meth:`wait_for_count` for callers already guarded.

        The ``read_after*`` methods count themselves as in-flight reads, so
        they call this directly rather than re-entering the read guard.
        """
        if timeout is not None and float(timeout) < 0.0:
            raise ValueError("timeout must be non-negative")

        start = time.monotonic()
        deadline = None if timeout is None else start + float(timeout)
        while True:
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            sequence, count = self._sample_publication_state(
                timeout=remaining, poll_interval=poll_interval
            )
            if sequence < 0:
                raise InconsistentStreamError(
                    f"stream {self.name!r} contains an incomplete write; "
                    "a successful write is required before it can be read"
                )
            if sequence % 2 == 1:
                if self._invalidate_abandoned_write(sequence):
                    raise InconsistentStreamError(
                        f"writer process for stream {self.name!r} exited "
                        "during a write; a successful write is required "
                        "before it can be read"
                    )
            elif count > baseline:
                return count

            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for stream {self.name!r} to pass "
                    f"count {baseline}"
                )
            remaining = (
                None
                if deadline is None
                else max(0.0, deadline - time.monotonic())
            )
            self._wait_for_publication(poll_interval, remaining, sequence)

    @_guarded_read
    def read_after(
        self,
        after: int,
        *,
        timeout: float | None = None,
        safe: bool = True,
        poll_interval: float = 1e-5,
        out=None,
    ):
        """Read the first completed publication after ``after``.

        The return value has the same type as :meth:`read`; the associated
        publication count is available as :attr:`last_read_count`, and skipped
        generations are reported by :attr:`missed_writes`.  The count wait and
        snapshot share one deadline, so this method is suitable for a
        level-triggered worker loop without reimplementing pyshmem's sequence
        and abandoned-writer handling.
        """
        self._ensure_open("read from")
        try:
            baseline = int(after)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("after must be an integer") from exc
        if baseline < 0:
            raise ValueError("after must be non-negative")
        start = time.monotonic()
        self._wait_for_count(baseline, timeout, poll_interval)
        remaining = (
            None
            if timeout is None
            else max(0.0, float(timeout) - (time.monotonic() - start))
        )
        return self.read(
            safe=safe,
            poll_interval=poll_interval,
            out=out,
            timeout=remaining,
        )

    @_guarded_read
    def read_after_publication(
        self,
        after: int,
        *,
        timeout: float | None = None,
        safe: bool = True,
        poll_interval: float = 1e-5,
        out=None,
    ) -> Publication:
        """Read a publication after ``after`` with matching metadata.

        This is the metadata-safe counterpart to :meth:`read_after`; it keeps
        that method's level-triggered semantics for lock-step exchanges.
        """
        self._ensure_open("read a publication from")
        try:
            baseline = int(after)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("after must be an integer") from exc
        if baseline < 0:
            raise ValueError("after must be non-negative")
        start = time.monotonic()
        self._wait_for_count(baseline, timeout, poll_interval)
        remaining = (
            None
            if timeout is None
            else max(0.0, float(timeout) - (time.monotonic() - start))
        )
        return self.read_publication(
            safe=safe,
            poll_interval=poll_interval,
            out=out,
            timeout=remaining,
        )

    def write_locked(self, value: Any, *, frame_id: int | None = None) -> None:
        """Write a payload without acquiring the lock.

        Identical to :meth:`write` but skips the internal ``with
        self.locked()`` acquisition.  The caller must already own the lock via
        :meth:`locked` or :meth:`acquire`.  This is the intended public
        replacement for the private ``_mark_write_started`` / ``_finish_write``
        pattern used in high-performance consumers such as shmpipeline.

        ``frame_id`` optionally stamps a publication token; see :meth:`write`.
        """
        self._ensure_open("write to")
        self._ensure_writable("write to")
        if not self._lock_owned_by_current_thread():
            raise RuntimeError(
                "write_locked() requires an active 'with shm.locked()' block"
            )
        self._pending_frame_id = frame_id
        if self._gpu_tensor is not None:
            tensor = _gpu_write_source(value, self._torch_dtype)
            if tuple(tensor.shape) != self.shape:
                raise ValueError(
                    f"expected shape {self.shape}, got {tuple(tensor.shape)}"
                )
            self._mark_write_started()
            try:
                self._gpu_tensor.copy_(tensor)
                if self.cpu_mirror:
                    np.copyto(self._array, tensor.detach().cpu().numpy())
                _synchronize_cuda_operation(
                    self.gpu_device, self._cuda_sync_events
                )
            except BaseException:
                self._abort_write()
                raise
            else:
                self._finish_write()
        elif self.gpu_enabled and not self.cpu_mirror:
            raise RuntimeError(
                "cannot write to GPU shared memory without a GPU attachment; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )
        else:
            array = np.asarray(value, dtype=self.dtype)
            if tuple(array.shape) != self.shape:
                raise ValueError(
                    f"expected shape {self.shape}, got {tuple(array.shape)}"
                )
            self._mark_write_started()
            try:
                np.copyto(self._array, array)
            except BaseException:
                self._abort_write()
                raise
            else:
                self._finish_write()

    @contextmanager
    def write_view(
        self, *, timeout: float | None = None, frame_id: int | None = None
    ):
        """Yield a live writable payload view and publish it on success.

        The stream lock is held for the complete lifetime of the context.  A
        NumPy array is yielded for CPU streams and an attached CUDA tensor for
        GPU streams.  The sequence is marked in-progress before yielding;
        normal exit publishes the payload, while any exception aborts the
        generation so readers receive :class:`InconsistentStreamError` rather
        than a torn value.  GPU CPU mirrors and CUDA stream synchronization are
        handled here rather than by consumers.

        ``frame_id`` optionally stamps a publication token; see :meth:`write`.
        """
        self._ensure_open("write to")
        self._ensure_writable("write to")
        with self.locked(timeout=timeout):
            with self.write_view_locked(frame_id=frame_id) as view:
                yield view

    def write_view_locked(self, *, frame_id: int | None = None) -> _WriteView:
        """Yield a writable view while the caller-owned lock is held.

        This is the zero-copy publication primitive for callers that already
        acquire several stream locks in a deterministic order.  It never
        acquires or releases the process-shared lock itself; use
        :meth:`write_view` for a standalone write.  The returned context
        manager marks the write in progress on entry and publishes it on a
        normal exit; an exception aborts the generation instead.

        ``frame_id`` optionally stamps a publication token; see :meth:`write`.
        """
        return _WriteView(self, frame_id)

    def _begin_write_view(self, frame_id: int | None):
        """Validate and open a :meth:`write_view_locked` transaction."""
        self._ensure_open("write to")
        self._ensure_writable("write to")
        if not self._lock_owned_by_current_thread():
            raise RuntimeError(
                "write_view_locked() requires an active 'with shm.locked()' "
                "block"
            )
        if (
            self._gpu_tensor is None
            and self.gpu_enabled
            and not self.cpu_mirror
        ):
            raise RuntimeError(
                "cannot write to GPU shared memory without a GPU attachment; "
                "reopen it with "
                f"pyshmem.open({self.name!r}, gpu_device='cuda:N')"
            )

        self._pending_frame_id = frame_id
        self._mark_write_started()
        return (
            self._gpu_tensor if self._gpu_tensor is not None else self._array
        )

    def _commit_write_view(self) -> None:
        """Publish a :meth:`write_view_locked` transaction's payload."""
        try:
            if self._gpu_tensor is not None:
                if self.cpu_mirror:
                    np.copyto(
                        self._array,
                        self._gpu_tensor.detach().cpu().numpy(),
                    )
                _synchronize_cuda_operation(
                    self.gpu_device, self._cuda_sync_events
                )
        except BaseException:
            self._abort_write()
            raise
        self._finish_write()

    @_guarded_read
    async def read_new_async(
        self,
        *,
        timeout: float | None = None,
        safe: bool = True,
        poll_interval: float = 1e-5,
        out=None,
    ):
        """Async variant of :meth:`read_new` that yields to the event loop.

        Uses :func:`asyncio.sleep` instead of :func:`time.sleep` so the
        caller's event loop is not blocked while waiting for a new write.
        """
        self._ensure_open("read from")
        baseline = self.count
        start = time.monotonic()
        while True:
            sequence = self.write_sequence
            count = self.count
            if sequence >= 0 and sequence % 2 == 0 and count == baseline:
                if timeout is not None and (time.monotonic() - start) >= float(
                    timeout
                ):
                    raise TimeoutError(
                        f"timed out waiting for a new write on {self.name!r}"
                    )
                elapsed = time.monotonic() - start
                remaining = (
                    None
                    if timeout is None
                    else max(0.0, float(timeout) - elapsed)
                )
                await self._wait_for_publication_async(
                    poll_interval, remaining, sequence
                )
                continue
            remaining = (
                None
                if timeout is None
                else max(0.0, float(timeout) - (time.monotonic() - start))
            )
            sequence, count = await asyncio.to_thread(
                self._sample_publication_state,
                timeout=remaining,
                poll_interval=poll_interval,
            )
            if sequence < 0:
                raise InconsistentStreamError(
                    f"stream {self.name!r} contains an incomplete write; "
                    "a successful write is required before it can be read"
                )
            if sequence % 2 == 1 and self._invalidate_abandoned_write(
                sequence
            ):
                raise InconsistentStreamError(
                    f"writer process for stream {self.name!r} exited during "
                    "a write; a successful write is required before it can "
                    "be read"
                )
            if sequence % 2 == 0 and count != baseline:
                break
            if timeout is not None and (time.monotonic() - start) >= float(
                timeout
            ):
                raise TimeoutError(
                    f"timed out waiting for a new write on {self.name!r}"
                )
            remaining = (
                None
                if timeout is None
                else max(0.0, float(timeout) - (time.monotonic() - start))
            )
            await self._wait_for_publication_async(
                poll_interval, remaining, sequence
            )
        remaining = (
            None
            if timeout is None
            else max(0.0, float(timeout) - (time.monotonic() - start))
        )
        return self.read(safe=safe, out=out, timeout=remaining)

    def describe(self) -> str:
        """Return a human-readable summary of the stream's metadata."""
        self._ensure_open("describe")
        lines = [
            f"name:         {self.name}",
            f"shape:        {self.shape}",
            f"dtype:        {self.dtype}",
            f"size:         {self.size} bytes",
            f"gpu_enabled:  {self.gpu_enabled}",
            f"gpu_device:   {self.gpu_device}",
            f"cpu_mirror:   {self.cpu_mirror}",
            f"count:        {self.count}",
            f"write_time:   {self.write_time}",
            f"write_seq:    {self.write_sequence}",
            f"owner:        {self.owner}",
            f"readonly:     {self.readonly}",
            f"creator_pid:  {self.creator_pid}",
            f"producer:     {'alive' if self.producer_alive() else 'dead'}",
            f"age:          {self.age:.3f} s",
            f"notify:       {self.notify}",
        ]
        return "\n".join(lines)

    def to_config(self) -> dict:
        """Export stream configuration as a plain dictionary.

        The returned dict can be passed to :meth:`create_from_config` to
        recreate an identically-configured stream.
        """
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "gpu_device": self.gpu_device,
            "cpu_mirror": self.cpu_mirror,
            # Capture the stored intent (the flag), not the platform-derived
            # active state, so it round-trips even on non-futex hosts.
            "notify": bool(
                self._metadata._v3 is not None
                and self._metadata._flags() & METADATA_FLAG_NOTIFY
            ),
        }

    @classmethod
    def create_from_config(cls, config: dict) -> "SharedMemory":
        """Create a new stream from a configuration dictionary.

        Accepts dicts produced by :meth:`to_config` or hand-written configs
        with ``name``, ``shape``, and optionally ``dtype``, ``gpu_device``,
        and ``cpu_mirror`` keys.
        """
        return create(
            config["name"],
            shape=config["shape"],
            dtype=config.get("dtype", "float32"),
            gpu_device=config.get("gpu_device"),
            cpu_mirror=config.get("cpu_mirror"),
            notify=config.get("notify", False),
        )

    def __dlpack_device__(self) -> tuple[int, int]:
        """Return the DLPack ``(device_type, device_id)`` of this stream.

        ``(1, 0)`` for CPU streams (``kDLCPU``); the attached CUDA tensor's own
        device for GPU streams. Consumers call this before :meth:`__dlpack__`.
        """
        self._ensure_open("read the DLPack device of")
        if self._gpu_tensor is not None:
            return self._gpu_tensor.__dlpack_device__()
        return (1, 0)  # kDLCPU

    def __dlpack__(self, *, stream=None, **kwargs):
        """Export a consistent snapshot as a DLPack capsule.

        Makes the stream directly consumable by any framework that implements
        the DLPack protocol, e.g. ``np.from_dlpack(shm)``,
        ``torch.from_dlpack(shm)``, ``cupy.from_dlpack(shm)`` — no
        pyshmem-specific code and no framework lock-in.

        The capsule wraps a seqlock-consistent snapshot (exactly what
        :meth:`read` returns), **not** a live view of shared memory: it is
        therefore safe for read-only handles and free of torn reads, and the
        snapshot's buffer is owned by the capsule so it outlives this handle.
        For a genuine zero-copy live view (valid only under a held lock) use
        ``read(safe=False)`` instead.
        """
        self._ensure_open("export DLPack from")
        snapshot = self.read()
        dlpack_kwargs = dict(kwargs)
        if self._gpu_tensor is not None and stream is not None:
            dlpack_kwargs["stream"] = stream
        try:
            return snapshot.__dlpack__(**dlpack_kwargs)
        except TypeError:
            # Older array __dlpack__ implementations reject the newer optional
            # protocol kwargs; retry with the minimal signature.
            return snapshot.__dlpack__()

    def __enter__(self) -> "SharedMemory":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._auto_unlink:
            self.unlink()
        else:
            self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# torch's official CUDA reduction pickles ``(rebuild_cuda_tensor, args)`` where
# every arg is a primitive or one of a small, fixed set of torch types.  The
# GPU handle segment is writable (mode 0600), so any same-account process that
# can alter it could otherwise make a later attacher ``pickle.loads`` arbitrary
# code.  We reconstruct through a restricted unpickler that only resolves those
# known globals, turning tampering into a clean ``UnpicklingError`` instead of
# code execution while keeping torch's official, version-portable format.
_ALLOWED_CUDA_GLOBALS = frozenset(
    {
        ("torch.multiprocessing.reductions", "rebuild_cuda_tensor"),
        ("torch", "Tensor"),
        ("torch", "Size"),
        ("torch.storage", "TypedStorage"),
        ("torch.storage", "_TypedStorage"),
        ("collections", "OrderedDict"),
    }
)


class _RestrictedCudaUnpickler(pickle.Unpickler):
    """Unpickler that only permits torch's CUDA rebuild globals."""

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED_CUDA_GLOBALS:
            return super().find_class(module, name)
        # torch dtype singletons (e.g. ``torch.float32``) are inert data values
        # referenced as globals by the reduction payload.
        if module == "torch" and _load_torch() is not None:
            candidate = getattr(torch, name, None)
            if isinstance(candidate, torch.dtype):
                return candidate
        raise pickle.UnpicklingError(
            f"disallowed global in GPU handle payload: {module}.{name}"
        )


def _loads_cuda_handle(data: bytes):
    """Deserialize a CUDA IPC handle payload via the restricted unpickler."""
    return _RestrictedCudaUnpickler(io.BytesIO(data)).load()


def _create_gpu_tensor_and_handle(
    *, name: str, shape: tuple[int, ...], torch_dtype, gpu_device: Any
):
    from torch.multiprocessing.reductions import reduce_tensor

    gpu_tensor = torch.empty(shape, dtype=torch_dtype, device=gpu_device)
    # Export the CUDA IPC handle through torch's official tensor reduction
    # rather than calling ``storage._share_cuda_()`` directly.  reduce_tensor
    # registers the storage in torch's ``shared_cache`` and wires up the
    # cross-process ref counter, which is what lets the producer's GPU memory
    # actually be reclaimed by ``torch.cuda.ipc_collect()`` once consumers
    # release the tensor and the stream is unlinked.  The direct
    # ``_share_cuda_()`` path bypasses that bookkeeping and leaks the
    # allocation for the lifetime of the producer process.
    rebuild_fn, rebuild_args = reduce_tensor(gpu_tensor)
    handle_payload = pickle.dumps((rebuild_fn, rebuild_args), protocol=4)
    handle_shm = _attach_segment(
        _gpu_handle_name(name), create=True, size=len(handle_payload)
    )

    handle_shm.buf[: len(handle_payload)] = handle_payload
    _cache_gpu_tensor(name, gpu_tensor)

    return gpu_tensor, handle_shm


def _open_gpu_tensor_from_handle(
    *, name: str, shape: tuple[int, ...], torch_dtype, creator_pid: int
):
    # Acquire a per-name lock to serialise handle reconstruction across
    # threads; without it two threads could both find an empty cache and
    # independently reconstruct tensors from the same IPC handle, producing
    # two GPU tensors aliasing the same CUDA memory.
    with _GPU_OPEN_LOCKS_GUARD:
        if name not in _GPU_OPEN_LOCKS:
            _GPU_OPEN_LOCKS[name] = threading.Lock()
        name_lock = _GPU_OPEN_LOCKS[name]

    with name_lock:
        if creator_pid == os.getpid():
            gpu_tensor = _get_cached_gpu_tensor(name)
            if gpu_tensor is None:
                raise RuntimeError(
                    "cannot reopen GPU shared memory in the creator process "
                    "after all local GPU handles have been released"
                )
            return gpu_tensor, None

        # Non-creator path: check the cache first (another thread may have
        # already reconstructed the tensor while we waited for the lock).
        gpu_tensor = _get_cached_gpu_tensor(name)
        if gpu_tensor is not None:
            return gpu_tensor, None

        handle_shm = _attach_segment(_gpu_handle_name(name))
        rebuild_fn, rebuild_args = _loads_cuda_handle(bytes(handle_shm.buf))

        torch.cuda._lazy_init()
        # ``rebuild_fn`` is torch's ``rebuild_cuda_tensor``; it maps the IPC
        # handle and installs the consumer-side ref-counted storage whose
        # finalizer decrements the producer's counter on release.  That
        # decrement is what eventually lets the producer reclaim the memory.
        tensor = rebuild_fn(*rebuild_args)
        if tuple(tensor.shape) != tuple(shape) or tensor.dtype != torch_dtype:
            raise ValueError(
                f"reconstructed GPU tensor for {name!r} does not match the "
                f"stream geometry (expected shape {tuple(shape)} dtype "
                f"{torch_dtype}, got shape {tuple(tensor.shape)} dtype "
                f"{tensor.dtype})"
            )
        _cache_gpu_tensor(name, tensor)
        return tensor, handle_shm


def create(
    name: str,
    *,
    shape: Sequence[int],
    dtype: Any = np.float32,
    size: int | None = None,
    gpu_device: str | int | None = None,
    cpu_mirror: bool | None = None,
    auto_unlink: bool = False,
    notify: bool = False,
) -> SharedMemory:
    """Create a new named shared-memory stream.

    Parameters
    ----------
    name:
        User-visible stream name.
    shape:
        Payload shape.
    dtype:
        NumPy dtype stored in the stream.
    size:
        Optional explicit size check. When provided, it must exactly match the
        size implied by ``shape`` and ``dtype``.
    gpu_device:
        Optional CUDA device identifier such as ``"cuda:0"``.
    cpu_mirror:
        Controls whether GPU-backed streams also maintain a CPU mirror.
        Defaults to ``True`` for CPU streams and ``False`` for GPU streams.
    auto_unlink:
        When ``True`` the stream is destroyed (not just closed) when used as
        a context manager.  Equivalent to calling :meth:`~SharedMemory.unlink`
        instead of :meth:`~SharedMemory.close` on ``__exit__``.  See also the
        :func:`stream` helper which sets this flag automatically.
    notify:
        When ``True`` the stream supports kernel-level waitable notifications:
        writers wake parked :meth:`~SharedMemory.read_new` consumers the moment
        they publish (Linux futex), instead of the consumers busy-polling. It
        falls back to polling on non-Linux/big-endian platforms. Opt-in because
        it adds one wakeup syscall per write; default streams are unaffected.
    """
    # Keep the name lock inode stable across generations and serialize the
    # metadata/data replacement with handle-level unlink checks.
    with _locked_stream_name(name):
        shm = SharedMemory._create(
            name,
            shape=shape,
            dtype=dtype,
            size=size,
            gpu_device=gpu_device,
            cpu_mirror=cpu_mirror,
            notify=notify,
        )
    shm._auto_unlink = auto_unlink
    return shm


def open(
    name: str,
    *,
    gpu_device: str | int | bool | None = None,
    readonly: bool = False,
) -> SharedMemory:
    """Attach to an existing named shared-memory stream.

    For a GPU stream, ``gpu_device=None`` (the default) auto-attaches to the
    CUDA device recorded in metadata; an explicit ``gpu_device='cuda:N'`` must
    match the stored device.  Pass ``gpu_device=False`` to open a GPU stream
    *CPU-only* — the producer's CUDA tensor is not mapped and :meth:`read`
    returns the host mirror as a NumPy array.  This requires the stream to have
    been created with ``cpu_mirror=True`` and is the way to consume a GPU
    stream's mirror from a process that also has CUDA available (where the
    default would otherwise attach to the GPU).

    Pass ``readonly=True`` for a consumer handle that rejects writes, clears,
    write-lock acquisition, unsafe shared views, and handle-level unlink.
    """
    return SharedMemory._open(name, gpu_device=gpu_device, readonly=readonly)


def locked_many(
    streams: Sequence[SharedMemory],
    *,
    timeout: float | None = None,
    poll_interval: float = 1e-3,
) -> _LockedMany:
    """Acquire several streams in deterministic name order.

    The handles are yielded in the caller's original order.  Acquisition uses
    one deadline across all locks, which prevents a multi-stream pipeline from
    accidentally waiting longer than its configured timeout while collecting
    locks one at a time.  Each handle remains locked until the context exits.
    """
    return _LockedMany(streams, timeout, poll_interval)


class _LockedMany:
    """Context manager returned by :func:`locked_many`.

    shmpipeline enters one of these on every frame.  Plain
    :class:`SharedMemory` handles are acquired and released directly, which
    is exactly what their :meth:`~SharedMemory.locked` scope does, without a
    generator and ExitStack per frame.  Any other handle type keeps the
    original duck-typed path through its own ``locked()`` context manager.
    Arguments are validated on entry, as they were by the generator form.
    """

    __slots__ = ("_streams", "_timeout", "_poll_interval", "_exit")

    def __init__(
        self,
        streams: Sequence[SharedMemory],
        timeout: float | None,
        poll_interval: float,
    ) -> None:
        self._streams = streams
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._exit: Any = None

    def __enter__(self) -> tuple[SharedMemory, ...]:
        handles = tuple(self._streams)
        ordered = sorted(handles, key=_handle_name)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.name == current.name:
                raise ValueError("locked_many() requires unique stream names")
        timeout = self._timeout
        if timeout is not None and float(timeout) < 0.0:
            raise ValueError("timeout must be non-negative")
        poll_interval = float(self._poll_interval)
        if not math.isfinite(poll_interval) or poll_interval <= 0.0:
            raise ValueError("poll_interval must be positive")
        deadline = (
            None if timeout is None else time.monotonic() + float(timeout)
        )
        if all(type(handle) is SharedMemory for handle in ordered):
            acquired: list[SharedMemory] = []
            self._exit = acquired
            try:
                for handle in ordered:
                    handle.acquire(
                        timeout=_remaining(deadline),
                        poll_interval=poll_interval,
                    )
                    acquired.append(handle)
            except BaseException:
                _release_in_reverse(acquired)
                raise
            return handles
        with ExitStack() as stack:
            for handle in ordered:
                stack.enter_context(
                    handle.locked(
                        timeout=_remaining(deadline),
                        poll_interval=poll_interval,
                    )
                )
            self._exit = stack.pop_all()
        return handles

    def __exit__(self, exc_type, exc, tb):
        if isinstance(self._exit, ExitStack):
            return self._exit.__exit__(exc_type, exc, tb)
        _release_in_reverse(self._exit)
        return None


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


def _release_in_reverse(handles: list[SharedMemory]) -> None:
    """Release and forget ``handles`` last-first.

    If one release raises, the remaining handles are still released before
    the error propagates, as ExitStack would.
    """
    while handles:
        handle = handles.pop()
        try:
            handle.release()
        except BaseException:
            _release_in_reverse(handles)
            raise


def _handle_name(handle: SharedMemory) -> str:
    return handle.name


@contextmanager
def stream(
    name: str,
    *,
    shape: Sequence[int],
    dtype: Any = np.float32,
    size: int | None = None,
    gpu_device: str | int | None = None,
    cpu_mirror: bool | None = None,
):
    """Context manager that creates a stream and unlinks it on exit.

    Equivalent to ``pyshmem.create(..., auto_unlink=True)`` used as a ``with``
    block; intended for temporary streams in tests and one-shot pipelines.

    Example::

        with pyshmem.stream("my_stream", shape=(100,)) as shm:
            shm.write(data)
            result = shm.read()
        # stream is destroyed here
    """
    shm = create(
        name,
        shape=shape,
        dtype=dtype,
        size=size,
        gpu_device=gpu_device,
        cpu_mirror=cpu_mirror,
        auto_unlink=True,
    )
    try:
        yield shm
    finally:
        shm.unlink()
