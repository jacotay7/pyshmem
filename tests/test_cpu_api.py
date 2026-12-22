from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from importlib.metadata import version
import math
import multiprocessing as mp
import os
from pathlib import Path
import types
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import pyshmem
import pyshmem._shared as pyshmem_shared


pytestmark = pytest.mark.cpu
WINDOWS_SHARED_MEMORY_IS_EPHEMERAL = sys.platform == "win32"
TEST_SRC_PATH = str(Path(__file__).resolve().parents[1] / "src")


def test_public_version_matches_installed_distribution():
    assert pyshmem.__version__ == version("pyshmem")


def _run_python_child(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join((TEST_SRC_PATH, pythonpath))
    else:
        env["PYTHONPATH"] = TEST_SRC_PATH
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _read_cpu_payload(name: str, queue) -> None:
    shm = pyshmem.open(name)
    payload = shm.read()
    queue.put(
        {
            "shape": shm.shape,
            "dtype": str(shm.dtype),
            "size": shm.size,
            "values": payload.tolist(),
        }
    )
    shm.close()


def _hold_lock(name: str, queue, hold_seconds: float) -> None:
    shm = pyshmem.open(name)
    with shm.locked(timeout=1.0):
        queue.put("locked")
        time.sleep(hold_seconds)
    shm.close()


def _crash_while_holding_lock(name: str, event) -> None:
    shm = pyshmem.open(name)
    shm.acquire(timeout=1.0)
    event.set()
    os._exit(0)


def _crash_during_write(name: str, event) -> None:
    shm = pyshmem.open(name)
    shm.acquire(timeout=1.0)
    shm._mark_write_started()
    event.set()
    os._exit(0)


def _create_write_and_exit(name: str, event) -> None:
    shm = pyshmem.create(name, shape=(2, 2), dtype=np.float32)
    shm.write(np.full((2, 2), 7.0, dtype=np.float32))
    event.set()
    shm.close()


def test_import_exposes_public_api():
    assert callable(pyshmem.create)
    assert callable(pyshmem.open)
    assert pyshmem.SharedMemory is not None


def test_instance_does_not_expose_module_factory_methods(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)

    assert not hasattr(shm, "create")
    assert not hasattr(shm, "open")


def test_public_shmpipeline_integration_contract(shm_name):
    """The zero-copy integration surface is public and exception-safe."""
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        with shm.write_view() as view:
            assert isinstance(view, np.ndarray)
            view[...] = np.arange(4, dtype=np.float32)
        np.testing.assert_array_equal(
            shm.read(), np.arange(4, dtype=np.float32)
        )
        assert shm.wait_for_count(after=0, timeout=1.0) == 1
        info = pyshmem.stat(shm_name)
        assert info["shape"] == [4]
        assert info["dtype"] == "float32"
    finally:
        shm.unlink()


def test_locked_many_acquires_unique_handles_and_rejects_duplicates(shm_name):
    first = pyshmem.create(f"{shm_name}_a", shape=(1,), dtype=np.float32)
    second = pyshmem.create(f"{shm_name}_b", shape=(1,), dtype=np.float32)

    with pyshmem.locked_many([second, first], timeout=1.0) as handles:
        assert handles == (second, first)
        with first.write_view_locked() as view:
            view[...] = [1.0]
        with second.write_view_locked() as view:
            view[...] = [2.0]

    with pytest.raises(ValueError, match="unique"):
        with pyshmem.locked_many([first, first]):
            pass

    first.unlink()
    second.unlink()


def test_locked_many_validates_and_honors_poll_interval(shm_name):
    stream = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    try:
        with pyshmem.locked_many([stream], timeout=1.0, poll_interval=2e-5):
            assert stream._lock_state.depth == 1
        with pytest.raises(ValueError, match="poll_interval"):
            with pyshmem.locked_many([stream], poll_interval=0.0):
                pass
    finally:
        stream.unlink()


def test_create_write_read_round_trip_cpu(shm_name):
    shm = pyshmem.create(shm_name, shape=(2, 3), dtype=np.float32)

    assert shm.name == shm_name
    assert shm.shape == (2, 3)
    assert shm.dtype == np.dtype(np.float32)
    assert shm.size == 24
    assert shm.gpu_device is None

    payload = np.arange(6, dtype=np.float32).reshape(2, 3)
    shm.write(payload)
    received = shm.read()

    assert isinstance(received, np.ndarray)
    np.testing.assert_array_equal(received, payload)

    shm.close()


def test_open_reports_clear_error_for_missing_name(shm_name):
    with pytest.raises(FileNotFoundError, match="does not exist") as exc_info:
        pyshmem.open(shm_name)

    assert f"pyshmem.create({shm_name!r}, ...)" in str(exc_info.value)


def test_open_reconstructs_shape_dtype_and_contents(shm_name):
    writer = pyshmem.create(shm_name, shape=(4,), dtype=np.int32)
    payload = np.array([1, 2, 3, 4], dtype=np.int32)
    writer.write(payload)

    reader = pyshmem.open(shm_name)

    assert reader.name == shm_name
    assert reader.shape == (4,)
    assert reader.dtype == np.dtype(np.int32)
    assert reader.size == payload.nbytes
    assert reader.gpu_device is None
    np.testing.assert_array_equal(reader.read(), payload)

    reader.close()
    writer.close()


def test_read_new_waits_for_next_write(shm_name):
    writer = pyshmem.create(shm_name, shape=(2, 2), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    writer.write(np.zeros((2, 2), dtype=np.float32))
    np.testing.assert_array_equal(
        reader.read(), np.zeros((2, 2), dtype=np.float32)
    )

    def delayed_write():
        time.sleep(0.05)
        writer.write(np.ones((2, 2), dtype=np.float32))

    thread = threading.Thread(target=delayed_write)
    thread.start()
    start = time.monotonic()
    received = reader.read_new(timeout=1.0)
    elapsed = time.monotonic() - start
    thread.join()

    assert elapsed >= 0.04
    np.testing.assert_array_equal(received, np.ones((2, 2), dtype=np.float32))

    reader.close()
    writer.close()


def test_read_new_times_out_when_no_new_write_arrives(shm_name):
    writer = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    reader = pyshmem.open(shm_name)

    with pytest.raises(TimeoutError):
        reader.read_new(timeout=0.05)

    reader.close()
    writer.close()


def test_readonly_handle_rejects_shared_mutations(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    writer.write(np.array([1, 2], dtype=np.float32))
    reader = pyshmem.open(shm_name, readonly=True)
    try:
        assert reader.readonly is True
        np.testing.assert_array_equal(reader.read(), np.array([1, 2]))
        for operation in (
            lambda: reader.write(np.zeros(2, dtype=np.float32)),
            reader.clear,
            reader.acquire,
            lambda: reader.read(safe=False),
            reader.unlink,
        ):
            with pytest.raises(PermissionError, match="read-only"):
                operation()

        np.testing.assert_array_equal(writer.read(), np.array([1, 2]))
    finally:
        reader.close()
        writer.unlink()


def test_read_reports_skipped_capacity_one_publications(shm_name):
    writer = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    reader = pyshmem.open(shm_name)

    for value in range(1, 4):
        writer.write(np.array([value], dtype=np.int64))

    np.testing.assert_array_equal(reader.read(), np.array([3]))
    assert reader.last_read_count == 3
    assert reader.missed_writes == 2
    assert reader.total_missed_writes == 2

    writer.write(np.array([4], dtype=np.int64))
    np.testing.assert_array_equal(reader.read(), np.array([4]))
    assert reader.last_read_count == 4
    assert reader.missed_writes == 0
    assert reader.total_missed_writes == 2

    reader.close()
    writer.close()


def test_safe_reads_stay_consistent_during_concurrent_writes(shm_name):
    writer = pyshmem.create(shm_name, shape=(32, 32), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    stop_event = threading.Event()
    failures: list[str] = []

    def write_loop() -> None:
        for value in range(1, 200):
            writer.write(np.full((32, 32), value, dtype=np.float32))
        stop_event.set()

    thread = threading.Thread(target=write_loop)
    thread.start()

    while not stop_event.is_set():
        snapshot = reader.read()
        if not np.all(snapshot == snapshot[0, 0]):
            failures.append("inconsistent snapshot")
            break

    thread.join()
    assert failures == []

    reader.close()
    writer.close()


def test_cpu_stream_can_be_opened_in_another_process(shm_name):
    writer = pyshmem.create(shm_name, shape=(2, 3), dtype=np.float32)
    payload = np.arange(6, dtype=np.float32).reshape(2, 3)
    writer.write(payload)

    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_read_cpu_payload, args=(shm_name, queue))
    process.start()
    process.join(timeout=20)

    assert process.exitcode == 0
    message = queue.get(timeout=5)
    assert message["shape"] == (2, 3)
    assert message["dtype"] == "float32"
    assert message["size"] == payload.nbytes
    assert message["values"] == payload.tolist()

    writer.close()


def _write_until_stopped(name: str, started, stop) -> None:
    shm = pyshmem.open(name)
    payload = np.zeros(64, dtype=np.float32)
    started.set()
    while not stop.is_set():
        shm.write(payload)
    shm.close()


def test_open_succeeds_while_another_process_writes(shm_name):
    # Validating the live header in place rejected about 4% of opens against a
    # tight writer loop ("lock owner and depth metadata are inconsistent",
    # "invalid count in metadata: array(662)").
    owner = pyshmem.create(shm_name, shape=(64,), dtype=np.float32)
    owner.write(np.zeros(64, dtype=np.float32))
    context = mp.get_context("spawn")
    started, stop = context.Event(), context.Event()
    writer = context.Process(
        target=_write_until_stopped, args=(shm_name, started, stop)
    )
    writer.start()
    failures = []
    opens = 0
    try:
        assert started.wait(timeout=20)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                pyshmem.open(shm_name, readonly=True).close()
                opens += 1
            except ValueError as exc:
                failures.append(str(exc))
    finally:
        stop.set()
        writer.join(timeout=20)
        owner.close()
    assert writer.exitcode == 0
    assert opens > 0
    assert failures == []


@pytest.mark.skipif(
    WINDOWS_SHARED_MEMORY_IS_EPHEMERAL,
    reason=(
        "Windows destroys named shared memory when the last handle closes, "
        "so attach persistence after another process exits is not meaningful"
    ),
)
def test_attached_process_exit_keeps_stream_attachable(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    payload = np.array([1.0, 2.0], dtype=np.float32)
    writer.write(payload)

    child = _run_python_child(
        "import pyshmem; "
        f"shm = pyshmem.open({shm_name!r}); "
        "print(shm.read().tolist())"
    )

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == str(payload.tolist())
    assert "resource_tracker" not in child.stderr

    reopened = pyshmem.open(shm_name)
    np.testing.assert_array_equal(reopened.read(), payload)

    reopened.close()
    writer.close()


def test_unregister_uses_platform_expected_shared_memory_name(monkeypatch):
    calls: list[tuple[str, str]] = []

    def fake_unregister(name: str, rtype: str) -> None:
        calls.append((name, rtype))

    monkeypatch.setattr(
        pyshmem_shared.resource_tracker, "unregister", fake_unregister
    )

    shm = types.SimpleNamespace(_name="/ps_test_meta")

    pyshmem_shared._unregister(shm)

    if os.name == "nt":
        assert calls == []
    else:
        assert calls == [("/ps_test_meta", "shared_memory")]


def test_supports_track_matches_shared_memory_signature():
    import inspect
    from multiprocessing import shared_memory

    params = inspect.signature(shared_memory.SharedMemory).parameters
    assert pyshmem_shared._shared_memory_supports_track() == (
        "track" in params
    )


def test_attach_segment_uses_track_false_when_supported(monkeypatch):
    captured: dict = {}

    class _FakeShm:
        def __init__(self, *, name, create, size, track):
            captured["name"] = name
            captured["create"] = create
            captured["size"] = size
            captured["track"] = track

    def _fail_unregister(shm):
        raise AssertionError("must not fall back to resource_tracker")

    monkeypatch.setattr(pyshmem_shared, "_SHM_SUPPORTS_TRACK", True)
    monkeypatch.setattr(pyshmem_shared.shared_memory, "SharedMemory", _FakeShm)
    monkeypatch.setattr(pyshmem_shared, "_unregister", _fail_unregister)

    result = pyshmem_shared._attach_segment("ps_probe", create=True, size=8)
    assert isinstance(result, _FakeShm)
    assert captured == {
        "name": "ps_probe",
        "create": True,
        "size": 8,
        "track": False,
    }


def test_attach_segment_falls_back_to_unregister_when_unsupported(monkeypatch):
    unregistered: list = []

    class _FakeShm:
        def __init__(self, *, name, create, size):
            self._name = name

    monkeypatch.setattr(pyshmem_shared, "_SHM_SUPPORTS_TRACK", False)
    monkeypatch.setattr(pyshmem_shared.shared_memory, "SharedMemory", _FakeShm)
    monkeypatch.setattr(
        pyshmem_shared, "_unregister", lambda shm: unregistered.append(shm)
    )

    result = pyshmem_shared._attach_segment("ps_probe")
    assert isinstance(result, _FakeShm)
    assert unregistered == [result]


def test_restricted_cuda_unpickler_rejects_dangerous_globals():
    import pickle

    # A payload that would execute code under raw pickle.loads must be refused
    # by the restricted unpickler used for GPU handle reconstruction.  This
    # path is torch-independent, so it is exercised even on CPU-only runners.
    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo tampered",))

    evil = pickle.dumps(_Evil(), protocol=4)
    with pytest.raises(pyshmem_shared.pickle.UnpicklingError) as exc_info:
        pyshmem_shared._loads_cuda_handle(evil)
    assert "disallowed global" in str(exc_info.value)

    # An explicitly dangerous builtin is likewise rejected.
    eval_ref = pickle.dumps(eval, protocol=4)
    with pytest.raises(pyshmem_shared.pickle.UnpicklingError):
        pyshmem_shared._loads_cuda_handle(eval_ref)


def test_cross_process_lock_blocks_explicit_acquire_until_release(shm_name):
    writer = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    payload = np.arange(4, dtype=np.float32)
    writer.write(payload)
    reader = pyshmem.open(shm_name)

    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_hold_lock, args=(shm_name, queue, 0.2))
    process.start()

    assert queue.get(timeout=5) == "locked"
    start = time.monotonic()
    reader.acquire(timeout=1.0)
    elapsed = time.monotonic() - start
    received = reader.read()
    reader.release()

    process.join(timeout=20)
    assert process.exitcode == 0
    assert elapsed >= 0.15
    np.testing.assert_array_equal(received, payload)

    reader.close()
    writer.close()


def test_unsafe_read_requires_explicit_lock(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    writer.write(np.array([1.0, 2.0], dtype=np.float32))

    with pytest.raises(RuntimeError, match="safe=False requires"):
        writer.read(safe=False)

    with writer.locked():
        raw = writer.read(safe=False)
        np.testing.assert_array_equal(
            raw, np.array([1.0, 2.0], dtype=np.float32)
        )

    writer.close()


def test_clear_resets_contents_to_zero(shm_name):
    shm = pyshmem.create(shm_name, shape=(2, 2), dtype=np.float32)
    shm.write(np.ones((2, 2), dtype=np.float32))

    initial_count = shm.count
    shm.clear()

    np.testing.assert_array_equal(
        shm.read(), np.zeros((2, 2), dtype=np.float32)
    )
    assert shm.count == initial_count + 1

    shm.close()


def test_delete_alias_unlinks_shared_memory(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.write(np.array([1.0, 2.0], dtype=np.float32))

    shm.delete()

    with pytest.raises(FileNotFoundError):
        pyshmem.open(shm_name)


def test_closed_handle_operations_raise_clear_errors(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.close()

    operations = (
        lambda: shm.read(),
        lambda: shm.read_new(timeout=0.01),
        lambda: shm.write(np.array([1.0, 2.0], dtype=np.float32)),
        lambda: shm.acquire(),
        lambda: shm.release(),
        lambda: shm.clear(),
        lambda: shm.count,
        lambda: shm.write_time,
        lambda: shm.write_sequence,
    )

    for operation in operations:
        with pytest.raises(RuntimeError, match="closed shared memory"):
            operation()


def test_close_is_idempotent(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    shm.close()
    shm.close()


def test_process_crash_releases_lock(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.write(np.array([1.0, 2.0], dtype=np.float32))

    context = mp.get_context("spawn")
    event = context.Event()
    process = context.Process(
        target=_crash_while_holding_lock,
        args=(shm_name, event),
    )
    process.start()

    assert event.wait(timeout=5)
    process.join(timeout=20)
    assert process.exitcode == 0

    start = time.monotonic()
    shm.acquire(timeout=1.0)
    elapsed = time.monotonic() - start
    payload = shm.read()
    shm.release()

    assert elapsed < 0.5
    np.testing.assert_array_equal(
        payload, np.array([1.0, 2.0], dtype=np.float32)
    )

    shm.close()


@pytest.mark.skipif(
    WINDOWS_SHARED_MEMORY_IS_EPHEMERAL,
    reason=(
        "Windows destroys named shared memory when the last handle closes, "
        "so a segment cannot outlive its creator when no other handle is open"
    ),
)
def test_creator_exit_leaves_shared_memory_usable(shm_name):
    context = mp.get_context("spawn")
    event = context.Event()
    process = context.Process(
        target=_create_write_and_exit,
        args=(shm_name, event),
    )
    process.start()

    assert event.wait(timeout=5)
    process.join(timeout=20)
    assert process.exitcode == 0

    shm = pyshmem.open(shm_name)
    np.testing.assert_array_equal(
        shm.read(), np.full((2, 2), 7.0, dtype=np.float32)
    )
    shm.delete()


def test_release_without_acquire_reports_unlocked_state(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    with pytest.raises(RuntimeError, match="unlocked"):
        shm.release()

    shm.close()


def test_reentrant_acquire_requires_balanced_release(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    shm.acquire()
    shm.acquire()
    shm.write(np.array([3.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(
        shm.read(safe=False), np.array([3.0, 4.0], dtype=np.float32)
    )
    shm.release()
    np.testing.assert_array_equal(
        shm.read(safe=False), np.array([3.0, 4.0], dtype=np.float32)
    )
    shm.release()

    with pytest.raises(RuntimeError, match="unlocked"):
        shm.release()

    shm.close()


@pytest.mark.skipif(
    WINDOWS_SHARED_MEMORY_IS_EPHEMERAL,
    reason=(
        "Windows destroys named shared memory when the last handle closes, "
        "so close-then-reopen is not possible without another live handle"
    ),
)
def test_close_and_reopen_preserves_repr_and_metadata(shm_name):
    writer = pyshmem.create(shm_name, shape=(3, 3), dtype=np.float32)
    writer.write(np.ones((3, 3), dtype=np.float32))
    writer.close()

    reopened = pyshmem.open(shm_name)

    assert repr(reopened) == (
        "SharedMemory(name='{}', shape=(3, 3), dtype='float32', "
        "gpu_device=None)"
    ).format(shm_name)
    assert reopened.shape == (3, 3)
    assert reopened.dtype == np.dtype(np.float32)
    assert reopened.count == 1

    reopened.close()


def test_create_rejects_mismatched_size(shm_name):
    with pytest.raises(ValueError, match="size does not match"):
        pyshmem.create(shm_name, shape=(2, 2), dtype=np.float32, size=12)


def test_create_reports_clear_error_for_existing_name(shm_name):
    writer = pyshmem.create(shm_name, shape=(2, 2), dtype=np.float32)

    with pytest.raises(FileExistsError, match="already exists") as exc_info:
        pyshmem.create(shm_name, shape=(2, 2), dtype=np.float32)

    assert f"use pyshmem.open({shm_name!r})" in str(exc_info.value)

    writer.close()


# ---------------------------------------------------------------------------
# GPU_SUPPORTED_DTYPES (#4)
# ---------------------------------------------------------------------------


def test_gpu_supported_dtypes_is_public_frozenset():
    assert isinstance(pyshmem.GPU_SUPPORTED_DTYPES, frozenset)


def test_gpu_supported_dtypes_contains_torch_mapped_types():
    expected = {
        dtype
        for dtype in pyshmem_shared.DTYPE_TABLE
        if getattr(pyshmem_shared.torch, dtype.name, None) is not None
    }
    assert pyshmem.GPU_SUPPORTED_DTYPES == expected


def test_cpu_round_trip_supports_bool_and_complex(shm_name):
    for dtype, values in (
        (np.bool_, [True, False]),
        (np.complex64, [1 + 2j, 3 + 4j]),
        (np.complex128, [1 + 2j, 3 + 4j]),
    ):
        shm = pyshmem.create(shm_name, shape=(2,), dtype=dtype)
        payload = np.asarray(values, dtype=dtype)
        shm.write(payload)
        np.testing.assert_array_equal(shm.read(), payload)
        shm.unlink()


# ---------------------------------------------------------------------------
# list_streams (#5)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="list_streams is not supported on Windows",
)
def test_list_streams_returns_list():
    result = pyshmem.list_streams()
    assert isinstance(result, list)
    assert all(isinstance(s, str) for s in result)


@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="list_streams requires /dev/shm (Linux only)",
)
def test_list_streams_includes_user_visible_name_of_created_stream(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        streams = pyshmem.list_streams()
        # list() reports the friendly name, not the hashed segment id.
        assert shm_name in streams
        assert pyshmem_shared._segment_base_name(shm_name) not in streams
    finally:
        shm.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="list_streams is not supported on Windows",
)
def test_list_streams_segment_absent_after_unlink(shm_name):
    expected_base = pyshmem_shared._segment_base_name(shm_name)

    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.unlink()

    streams = pyshmem.list_streams()
    assert shm_name not in streams
    assert expected_base not in streams


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="list_streams is not supported on Windows",
)
def test_list_streams_does_not_include_meta_or_gpu_segments(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        streams = pyshmem.list_streams()
        assert not any(s.endswith("_meta") for s in streams)
        assert not any(s.endswith("_gpu") for s in streams)
    finally:
        shm.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="list_streams is not supported on Windows",
)
def test_list_streams_returns_sorted_results(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        streams = pyshmem.list_streams()
        assert streams == sorted(streams)
    finally:
        shm.close()


# ---------------------------------------------------------------------------
# user-visible name stored in metadata (list + CLI work off the name)
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="metadata name region requires /dev/shm (Linux only)",
)
def test_metadata_round_trips_user_visible_name(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        base = pyshmem_shared._segment_base_name(shm_name)
        assert pyshmem_shared._stream_name_for_base(base) == shm_name
    finally:
        shm.close()


def test_new_stream_uses_fixed_width_v3_metadata(shm_name):
    shm = pyshmem.create(shm_name, shape=(2, 3), dtype=np.int16)
    try:
        raw = shm._metadata_shm.buf
        assert bytes(raw[:8]) == pyshmem_shared.METADATA_MAGIC
        assert shm._metadata.layout_version == 3
        header = np.ndarray(
            (), dtype=pyshmem_shared.METADATA_V3_DTYPE, buffer=raw
        )
        assert header["version"] == 3
        assert header["header_size"] == pyshmem_shared.METADATA_BYTES
        assert header.dtype.fields["count"][0] == np.dtype("<u8")
        assert header.dtype.fields["write_sequence"][0] == np.dtype("<i8")
        assert header.dtype.fields["shape"][0].base == np.dtype("<u8")
        assert tuple(header["shape"][:2]) == (2, 3)
    finally:
        shm.close()


def test_open_accepts_legacy_v2_metadata(shm_name):
    from multiprocessing import shared_memory

    data = shared_memory.SharedMemory(
        name=pyshmem_shared._data_name(shm_name), create=True, size=16
    )
    meta = shared_memory.SharedMemory(
        name=pyshmem_shared._metadata_name(shm_name),
        create=True,
        size=pyshmem_shared.METADATA_TOTAL_BYTES,
    )
    pyshmem_shared._unregister(data)
    pyshmem_shared._unregister(meta)
    try:
        payload = np.ndarray((4,), dtype=np.float32, buffer=data.buf)
        payload[:] = [1.0, 2.0, 3.0, 4.0]
        legacy = np.ndarray(
            (pyshmem_shared.METADATA_SIZE,),
            dtype=np.float64,
            buffer=meta.buf,
        )
        legacy.fill(0)
        legacy[pyshmem_shared.METADATA_INDEX_VERSION] = 2
        legacy[pyshmem_shared.METADATA_INDEX_DTYPE] = (
            pyshmem_shared._dtype_to_code(np.dtype(np.float32))
        )
        legacy[pyshmem_shared.METADATA_INDEX_NDIM] = 1
        legacy[pyshmem_shared.METADATA_INDEX_SIZE] = 16
        legacy[pyshmem_shared.METADATA_INDEX_DEVICE_INDEX] = -1
        legacy[pyshmem_shared.METADATA_INDEX_CREATOR_PID] = os.getpid()
        legacy[pyshmem_shared.METADATA_INDEX_CPU_MIRROR_ENABLED] = 1
        legacy[pyshmem_shared.METADATA_INDEX_SHAPE_START] = 4
        pyshmem_shared._write_stream_name(meta, shm_name)

        opened = pyshmem.open(shm_name)
        try:
            assert opened._metadata.layout_version == 2
            np.testing.assert_array_equal(opened.read(), payload)
            publication = opened.read_publication()
            np.testing.assert_array_equal(publication.payload, payload)
            assert publication.frame_id == 0
            assert publication.count == 0
            # Publishing through the legacy layout updates its float64 slots.
            replacement = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
            opened.write(replacement, frame_id=9)
            publication = opened.read_publication()
            np.testing.assert_array_equal(publication.payload, replacement)
            assert publication.count == 1
            assert publication.frame_id == 0
            assert publication.write_time > 0.0
            assert opened.write_sequence == 2
            assert legacy[pyshmem_shared.METADATA_INDEX_LOCK_OWNER_PID] == 0
        finally:
            opened.close()
    finally:
        data.close()
        meta.close()
        pyshmem.unlink(shm_name)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("flags", 1 << 7, "unsupported metadata flags"),
        ("ndim", 0, "invalid ndim"),
        ("size", 1, "does not match shape and dtype"),
        ("creator_pid", 0, "invalid creator_pid"),
        ("lock_depth", 1, "lock owner and depth"),
    ],
)
def test_open_rejects_corrupt_v3_metadata(shm_name, field, value, message):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    header = np.ndarray(
        (),
        dtype=pyshmem_shared.METADATA_V3_DTYPE,
        buffer=owner._metadata_shm.buf,
    )
    header[field] = value
    try:
        with pytest.raises(ValueError, match=message):
            pyshmem.open(shm_name)
    finally:
        owner.close()


def test_open_rejects_unused_shape(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    header = np.ndarray(
        (),
        dtype=pyshmem_shared.METADATA_V3_DTYPE,
        buffer=owner._metadata_shm.buf,
    )
    try:
        header["shape"][1] = 9
        with pytest.raises(ValueError, match="unused shape"):
            pyshmem.open(shm_name)
    finally:
        owner.close()


def test_frame_id_defaults_zero_and_round_trips_across_handles(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        assert owner.frame_id == 0
        owner.write(np.ones(4, dtype=np.float32), frame_id=42)
        assert owner.frame_id == 42
        assert owner.count == 1
        consumer = pyshmem.open(shm_name)
        try:
            # The token is visible to any handle that maps the segment.
            assert consumer.frame_id == 42
            # A write without frame_id leaves the token unchanged.
            owner.write(np.full(4, 2.0, dtype=np.float32))
            assert consumer.frame_id == 42
            # write_view and write_locked also stamp the token.
            with owner.write_view(frame_id=7) as view:
                view[:] = 3.0
            assert consumer.frame_id == 7
            with owner.locked():
                owner.write_locked(
                    np.full(4, 5.0, dtype=np.float32), frame_id=99
                )
            assert consumer.frame_id == 99
            # Full uint64 range round-trips.
            token = 2**64 - 1
            owner.write(np.zeros(4, dtype=np.float32), frame_id=token)
            assert consumer.frame_id == token
        finally:
            consumer.close()
    finally:
        owner.close()


def test_publication_snapshot_keeps_payload_and_metadata_together(shm_name):
    owner = pyshmem.create(shm_name, shape=(3,), dtype=np.int64)
    try:
        owner.write(np.full(3, 1, dtype=np.int64), frame_id=2**63 + 3)
        first = owner.read_publication()
        assert isinstance(first, pyshmem.Publication)
        np.testing.assert_array_equal(first.payload, np.full(3, 1))
        assert first.count == 1
        assert first.frame_id == 2**63 + 3
        assert first.write_time > 0
        assert first.missed_publications == 0
        with pytest.raises(FrozenInstanceError):
            first.count = 2

        owner.write(np.full(3, 2, dtype=np.int64), frame_id=4)
        owner.write(np.full(3, 3, dtype=np.int64), frame_id=5)
        latest = owner.read_publication()
        np.testing.assert_array_equal(latest.payload, np.full(3, 3))
        assert latest.count == 3
        assert latest.frame_id == 5
        assert latest.missed_publications == 1
        assert owner.missed_writes == 1
    finally:
        owner.unlink()


def test_publication_read_variants_and_timeout(shm_name):
    owner = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    try:
        with pytest.raises(TimeoutError):
            owner.read_new_publication(timeout=0.001)

        def writer() -> None:
            time.sleep(0.01)
            owner.write(np.array([8], dtype=np.int64), frame_id=12)

        thread = threading.Thread(target=writer)
        thread.start()
        current = owner.read_new_publication(timeout=1.0)
        thread.join(timeout=1.0)
        assert not thread.is_alive()
        assert current.count == 1
        assert current.frame_id == 12
        np.testing.assert_array_equal(current.payload, [8])

        owner.write(np.array([9], dtype=np.int64), frame_id=13)
        after = owner.read_after_publication(1, timeout=1.0)
        assert after.count == 2
        assert after.frame_id == 13
        np.testing.assert_array_equal(after.payload, [9])
    finally:
        owner.unlink()


def test_publication_snapshot_does_not_mix_a_racing_writer(shm_name):
    owner = pyshmem.create(shm_name, shape=(128,), dtype=np.uint64)
    started = threading.Event()
    finished = threading.Event()

    def writer() -> None:
        started.set()
        for token in range(1, 401):
            owner.write(np.full(128, token, dtype=np.uint64), frame_id=token)
        finished.set()

    thread = threading.Thread(target=writer)
    try:
        thread.start()
        assert started.wait(timeout=1.0)
        while not finished.is_set():
            publication = owner.read_publication(timeout=1.0)
            assert publication.frame_id == int(publication.payload[0])
            assert np.all(publication.payload == publication.frame_id)
        thread.join(timeout=1.0)
        assert not thread.is_alive()
        publication = owner.read_publication()
        assert publication.frame_id == 400
        assert np.all(publication.payload == 400)
    finally:
        thread.join(timeout=1.0)
        owner.unlink()


def test_frame_id_writes_do_not_disturb_header_crc(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        original = int(
            np.ndarray(
                (),
                dtype=pyshmem_shared.METADATA_V3_DTYPE,
                buffer=owner._metadata_shm.buf,
            )["header_crc"]
        )
        for token in range(1, 6):
            owner.write(np.full(4, token, dtype=np.float32), frame_id=token)
        assert int(owner.frame_id) == 5
        # frame_id is excluded from the CRC, so stamping tokens never
        # invalidates the stored checksum.
        assert original == pyshmem_shared._header_crc(owner._metadata_shm.buf)
        header = np.ndarray(
            (),
            dtype=pyshmem_shared.METADATA_V3_DTYPE,
            buffer=owner._metadata_shm.buf,
        )
        assert int(header["header_crc"]) == original
    finally:
        owner.close()


def test_open_rejects_metadata_name_mismatch(shm_name):
    owner = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    pyshmem_shared._write_stream_name(owner._metadata_shm, "different-name")
    try:
        with pytest.raises(ValueError, match="metadata name mismatch"):
            pyshmem.open(shm_name)
    finally:
        owner.close()


def test_new_stream_stamps_header_crc(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        header = np.ndarray(
            (),
            dtype=pyshmem_shared.METADATA_V3_DTYPE,
            buffer=owner._metadata_shm.buf,
        )
        flags = int(header["flags"])
        assert flags & pyshmem_shared.METADATA_FLAG_HEADER_CRC
        assert int(header["header_crc"]) == pyshmem_shared._header_crc(
            owner._metadata_shm.buf
        )
    finally:
        owner.close()


def test_header_crc_survives_writes_and_locking(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        # Writes (count/sequence/write_time) and lock churn must not disturb
        # the CRC, since those fields are excluded from it.
        for value in range(5):
            owner.write(np.full(4, value, dtype=np.float32))
        with owner.locked():
            owner.write_locked(np.ones(4, dtype=np.float32))
        reader = pyshmem.open(shm_name)
        try:
            np.testing.assert_array_equal(reader.read(), np.ones(4))
        finally:
            reader.close()
    finally:
        owner.unlink()


def test_open_rejects_silent_bitflip_via_header_crc(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    header = np.ndarray(
        (),
        dtype=pyshmem_shared.METADATA_V3_DTYPE,
        buffer=owner._metadata_shm.buf,
    )
    try:
        # creator_pid stays a valid positive value, so every granular check
        # passes; only the CRC backstop can detect the tampering.
        header["creator_pid"] = int(header["creator_pid"]) + 1
        with pytest.raises(ValueError, match="header checksum mismatch"):
            pyshmem.open(shm_name)
    finally:
        owner.close()


def test_header_crc_flag_required_when_checksum_present(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    header = np.ndarray(
        (),
        dtype=pyshmem_shared.METADATA_V3_DTYPE,
        buffer=owner._metadata_shm.buf,
    )
    try:
        header["flags"] = int(header["flags"]) & ~(
            pyshmem_shared.METADATA_FLAG_HEADER_CRC
        )
        with pytest.raises(ValueError, match="requires its metadata feature"):
            pyshmem.open(shm_name)
    finally:
        owner.close()


@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="discovery requires /dev/shm (Linux only)",
)
def test_discovery_ignores_corrupt_header_crc(shm_name):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    header = np.ndarray(
        (),
        dtype=pyshmem_shared.METADATA_V3_DTYPE,
        buffer=owner._metadata_shm.buf,
    )
    try:
        assert shm_name in pyshmem.list_streams()
        header["creator_pid"] = int(header["creator_pid"]) + 1
        assert shm_name not in pyshmem.list_streams()
    finally:
        owner.close()


def test_age_reports_inf_before_write_and_small_after(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        assert shm.age == math.inf
        assert shm.is_stale(0.5) is True
        shm.write(np.zeros(2, dtype=np.float32))
        assert 0.0 <= shm.age < 5.0
        assert shm.is_stale(60.0) is False
        with pytest.raises(ValueError, match="max_age must be positive"):
            shm.is_stale(0)
    finally:
        shm.unlink()


def test_producer_alive_true_for_own_stream(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    try:
        assert shm.creator_pid == os.getpid()
        assert shm.producer_alive() is True
        assert f"creator_pid:  {os.getpid()}" in shm.describe()
        assert "producer:     alive" in shm.describe()
    finally:
        shm.unlink()


@pytest.mark.skipif(
    WINDOWS_SHARED_MEMORY_IS_EPHEMERAL,
    reason="Windows frees named shared memory when the last handle closes",
)
def test_producer_alive_false_after_creator_exits(shm_name):
    result = _run_python_child(
        "import numpy as np, pyshmem\n"
        f"shm = pyshmem.create({shm_name!r}, shape=(1,), dtype=np.float32)\n"
        "shm.write(np.ones(1, dtype=np.float32))\n"
        "shm.close()\n"
    )
    assert result.returncode == 0, result.stderr
    reader = pyshmem.open(shm_name)
    try:
        assert reader.creator_pid > 0
        assert reader.creator_pid != os.getpid()
        assert reader.producer_alive() is False
        # Data is still readable even though the producer has exited.
        np.testing.assert_array_equal(reader.read(), np.ones(1))
    finally:
        reader.unlink()


def test_pid_liveness_never_signals_on_windows(monkeypatch):
    # On Windows os.kill(pid, 0) sends CTRL_C_EVENT to the console process
    # group, so the liveness probe must use the Win32 API instead.
    def _forbidden_kill(pid, sig):
        raise AssertionError("os.kill must not be used on Windows")

    monkeypatch.setattr(pyshmem_shared.os, "name", "nt")
    monkeypatch.setattr(pyshmem_shared.os, "kill", _forbidden_kill)
    monkeypatch.setattr(
        pyshmem_shared, "_windows_pid_is_alive", lambda pid: pid == 1234
    )
    assert pyshmem_shared._pid_is_alive(1234) is True
    assert pyshmem_shared._pid_is_alive(4321) is False


@pytest.mark.skipif(os.name != "nt", reason="Win32 process probe")
def test_windows_pid_probe_detects_live_and_exited_processes():
    assert pyshmem_shared._windows_pid_is_alive(os.getpid()) is True
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert pyshmem_shared._windows_pid_is_alive(int(child.stdout)) is False


def test_dlpack_cpu_snapshot_roundtrip_and_independence(shm_name):
    shm = pyshmem.create(shm_name, shape=(3,), dtype=np.float32)
    try:
        shm.write(np.array([1, 2, 3], dtype=np.float32))
        assert tuple(shm.__dlpack_device__()) == (1, 0)  # kDLCPU
        view = np.from_dlpack(shm)
        np.testing.assert_array_equal(view, [1, 2, 3])
        # A DLPack export is a consistent snapshot, not a live view, so a later
        # write must not mutate the already-exported array.
        shm.write(np.array([9, 9, 9], dtype=np.float32))
        np.testing.assert_array_equal(view, [1, 2, 3])
    finally:
        shm.unlink()


def test_dlpack_export_allowed_on_readonly_handle(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    writer.write(np.array([5, 6], dtype=np.float32))
    reader = pyshmem.open(shm_name, readonly=True)
    try:
        np.testing.assert_array_equal(np.from_dlpack(reader), [5, 6])
    finally:
        reader.close()
        writer.unlink()


def test_dlpack_on_closed_handle_raises(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.close()
    with pytest.raises(RuntimeError, match="closed"):
        shm.__dlpack__()
    with pytest.raises(RuntimeError, match="closed"):
        shm.__dlpack_device__()


def test_notify_defaults_off_and_config_roundtrips(shm_name):
    default = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        assert default.notify is False
        assert default.to_config().get("notify") is False
    finally:
        default.unlink()

    notified = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    try:
        # notify is active only where a futex is available.
        assert notified.notify is pyshmem_shared._FUTEX_AVAILABLE
        cfg = notified.to_config()
        assert cfg["notify"] is True  # stored intent, platform-independent
        assert "notify:" in notified.describe()
    finally:
        notified.unlink()

    rebuilt = pyshmem.SharedMemory.create_from_config(cfg)
    try:
        assert rebuilt.notify is pyshmem_shared._FUTEX_AVAILABLE
        reopened = pyshmem.open(shm_name)
        try:
            assert reopened.notify is pyshmem_shared._FUTEX_AVAILABLE
        finally:
            reopened.close()
    finally:
        rebuilt.unlink()


def test_notify_wakes_parked_reader(shm_name):
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    reader = pyshmem.open(shm_name)
    result = {}

    def consume():
        payload = reader.read_new(timeout=5.0)
        result["value"] = payload.tolist()

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        time.sleep(0.2)  # let the consumer park in the kernel
        writer.write(np.array([7, 8], dtype=np.float32))
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "parked reader was not woken"
        assert result["value"] == [7.0, 8.0]
    finally:
        thread.join(timeout=5.0)
        reader.close()
        writer.unlink()


def test_notify_read_new_timeout_is_honored(shm_name):
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    reader = pyshmem.open(shm_name)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            reader.read_new(timeout=0.2)
        assert time.monotonic() - started < 2.0
    finally:
        reader.close()
        writer.unlink()


@pytest.mark.skipif(
    not pyshmem_shared._FUTEX_AVAILABLE,
    reason="kernel notifications need a Linux futex",
)
def test_notify_wait_sees_publication_between_check_and_park(
    shm_name, monkeypatch
):
    # A publication that lands after wait_for_count samples the count but
    # before it parks must not be slept through until the park cap expires:
    # the park has to compare against the sequence the check observed.
    monkeypatch.setattr(pyshmem_shared, "_NOTIFY_MAX_PARK", 10.0)
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    reader = pyshmem.open(shm_name)
    sample = reader._sample_publication_state
    published = []

    def sample_then_publish(**kwargs):
        state = sample(**kwargs)
        if not published:
            published.append(True)
            writer.write(np.ones(2, dtype=np.float32))
        return state

    monkeypatch.setattr(
        reader, "_sample_publication_state", sample_then_publish
    )
    try:
        started = time.monotonic()
        assert reader.wait_for_count(after=0, timeout=5.0) == 1
        assert time.monotonic() - started < 1.0
    finally:
        reader.close()
        writer.unlink()


@pytest.mark.skipif(
    not pyshmem_shared._FUTEX_AVAILABLE,
    reason="kernel notifications need a Linux futex",
)
def test_notify_read_new_sees_publication_between_check_and_park(
    shm_name, monkeypatch
):
    monkeypatch.setattr(pyshmem_shared, "_NOTIFY_MAX_PARK", 10.0)
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    reader = pyshmem.open(shm_name)
    wait = reader._wait_for_publication
    published = []

    def publish_then_wait(*args):
        if not published:
            published.append(True)
            writer.write(np.full(2, 3.0, dtype=np.float32))
        return wait(*args)

    monkeypatch.setattr(reader, "_wait_for_publication", publish_then_wait)
    try:
        started = time.monotonic()
        assert reader.read_new(timeout=5.0).tolist() == [3.0, 3.0]
        assert time.monotonic() - started < 1.0
    finally:
        reader.close()
        writer.unlink()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="crash recovery relies on POSIX process-shared locks",
)
def test_notify_read_new_detects_writer_crash_mid_write(shm_name):
    # A parked read_new must not hang forever on a producer that died holding
    # an odd (write-in-progress) sequence; the capped park lets dead-writer
    # detection surface InconsistentStreamError.
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32, notify=True)
    context = mp.get_context("spawn")
    event = context.Event()
    process = context.Process(
        target=_crash_during_write, args=(shm_name, event)
    )
    process.start()
    assert event.wait(timeout=5)
    process.join(timeout=20)
    assert process.exitcode == 0
    try:
        with pytest.raises(pyshmem.InconsistentStreamError, match="exited"):
            shm.read_new(timeout=2.0)
    finally:
        shm.unlink()


def test_open_rejects_data_segment_size_mismatch(shm_name):
    from multiprocessing import shared_memory

    # Declare a large payload but back it with a tiny data segment.  macOS and
    # Windows round mappings up to a page, so the declared size is chosen large
    # enough that the physical mapping is undersized on every platform.
    count = 1_000_000
    payload_bytes = count * np.dtype(np.float32).itemsize
    data = shared_memory.SharedMemory(
        name=pyshmem_shared._data_name(shm_name), create=True, size=8
    )
    meta = shared_memory.SharedMemory(
        name=pyshmem_shared._metadata_name(shm_name),
        create=True,
        size=pyshmem_shared.METADATA_TOTAL_BYTES,
    )
    pyshmem_shared._unregister(data)
    pyshmem_shared._unregister(meta)
    metadata = pyshmem_shared._MetadataView(meta.buf, initialize=True)
    metadata[pyshmem_shared.METADATA_INDEX_DTYPE] = (
        pyshmem_shared._dtype_to_code(np.dtype(np.float32))
    )
    metadata[pyshmem_shared.METADATA_INDEX_NDIM] = 1
    metadata[pyshmem_shared.METADATA_INDEX_SIZE] = payload_bytes
    metadata[pyshmem_shared.METADATA_INDEX_DEVICE_INDEX] = -1
    metadata[pyshmem_shared.METADATA_INDEX_CREATOR_PID] = os.getpid()
    metadata[pyshmem_shared.METADATA_INDEX_CPU_MIRROR_ENABLED] = 1
    metadata[pyshmem_shared.METADATA_INDEX_SHAPE_START] = count
    pyshmem_shared._write_stream_name(meta, shm_name)
    try:
        with pytest.raises(ValueError, match="smaller than its metadata"):
            pyshmem.open(shm_name)
    finally:
        data.close()
        meta.close()
        pyshmem.unlink(shm_name)


@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="macOS/Windows round shared memory up to a page; a sub-header "
    "segment cannot be created there",
)
def test_open_rejects_truncated_metadata_segment(shm_name):
    from multiprocessing import shared_memory

    # A metadata segment smaller than the header must fail cleanly rather than
    # crash when open() constructs a view over it.
    meta = shared_memory.SharedMemory(
        name=pyshmem_shared._metadata_name(shm_name), create=True, size=64
    )
    pyshmem_shared._unregister(meta)
    try:
        with pytest.raises(
            ValueError, match="supported pyshmem metadata block"
        ):
            pyshmem.open(shm_name)
    finally:
        meta.close()
        meta.unlink()


@pytest.mark.parametrize("field", ["count", "write_sequence"])
def test_hot_path_counters_are_8_byte_aligned(field):
    """The documented memory model relies on single-copy atomicity of the
    hot-path counters, which requires 8-byte width on an 8-byte boundary.
    Guard the layout so a future header edit cannot silently break it."""
    fields = pyshmem_shared.METADATA_V3_DTYPE.fields
    subdtype, offset = fields[field][0], fields[field][1]
    assert subdtype.itemsize == 8, f"{field} must be 8 bytes wide"
    assert offset % 8 == 0, f"{field} offset {offset} must be 8-byte aligned"


def test_native_publication_path_avoids_file_barrier(shm_name, monkeypatch):
    if pyshmem_shared._NATIVE_ATOMICS is None:
        pytest.skip("libatomic is not available")
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    owner.write(np.arange(4, dtype=np.float32))
    monkeypatch.setattr(pyshmem_shared, "_DIRECT_ATOMIC_ARCH", False)

    def unexpected_file_lock(*args, **kwargs):
        raise AssertionError("native atomic reads must not take the file lock")

    monkeypatch.setattr(
        pyshmem_shared, "_acquire_file_lock", unexpected_file_lock
    )
    try:
        np.testing.assert_array_equal(reader.read(), np.arange(4))
    finally:
        reader.close()
        owner.close()


def test_publication_file_barrier_fallback(shm_name, monkeypatch):
    owner = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    owner.write(np.arange(4, dtype=np.float32))
    monkeypatch.setattr(pyshmem_shared, "_DIRECT_ATOMIC_ARCH", False)
    monkeypatch.setattr(pyshmem_shared, "_NATIVE_ATOMICS", None)
    original_acquire = pyshmem_shared._acquire_file_lock
    calls = []

    def recording_file_lock(*args, **kwargs):
        calls.append(1)
        return original_acquire(*args, **kwargs)

    monkeypatch.setattr(
        pyshmem_shared, "_acquire_file_lock", recording_file_lock
    )
    try:
        np.testing.assert_array_equal(reader.read(), np.arange(4))
        assert len(calls) >= 2
    finally:
        reader.close()
        owner.close()


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="metadata name region requires /dev/shm (Linux only)",
)
def test_metadata_round_trips_unicode_name():
    name = "strëam-π-名前"
    shm = pyshmem.create(name, shape=(2,), dtype=np.float32)
    try:
        assert name in pyshmem.list_streams()
    finally:
        shm.unlink()


@pytest.mark.cpu
def test_create_rejects_name_too_long_for_metadata():
    too_long = "x" * (pyshmem_shared.METADATA_NAME_MAX + 1)
    with pytest.raises(ValueError, match="too long"):
        pyshmem.create(too_long, shape=(2,), dtype=np.float32)
    # No segments should have leaked from the rejected create.
    base = pyshmem_shared._segment_base_name(too_long)
    assert base not in pyshmem.list_streams()


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="metadata name region requires /dev/shm (Linux only)",
)
def test_read_stream_name_returns_none_for_legacy_short_segment(shm_name):
    # Segments written by older pyshmem reserved no name region; emulate one
    # by creating a metadata-sized segment without the name bytes.
    from multiprocessing import shared_memory

    meta = shared_memory.SharedMemory(
        name=pyshmem_shared._metadata_name(shm_name),
        create=True,
        size=pyshmem_shared.METADATA_BYTES,
    )
    pyshmem_shared._unregister(meta)
    try:
        assert pyshmem_shared._read_stream_name(meta) is None
    finally:
        meta.close()
        meta.unlink()


# ---------------------------------------------------------------------------
# purge: stream segments + orphaned CUDA IPC files
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="purge sweeps /dev/shm (Linux only)",
)
def test_purge_removes_stream_segments_and_reports_name(shm_name):
    pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    base = pyshmem_shared._segment_base_name(shm_name)

    removed = pyshmem.purge()

    # purge reports the user-visible name, not the hashed segment id.
    assert shm_name in removed
    assert base not in removed
    assert pyshmem.list_streams() == []
    for suffix in ("", "_meta", "_gpu"):
        assert not os.path.exists(f"/dev/shm/{base}{suffix}")


def _dead_pid():
    """Return a PID that is guaranteed not to be alive."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="purge sweeps /dev/shm (Linux only)",
)
def test_purge_only_removes_cuda_orphans_when_explicitly_requested():
    # A torch CUDA IPC ref-count file left behind by a dead producer.  The
    # filename encodes the producer PID in hex: cuda.shm.<id>.<pid>.<seq>.
    # Use a distinctive <id> so we never clobber a real torch ref-count file.
    fake = f"/dev/shm/cuda.shm.pyshmemtest.{_dead_pid():x}.1"
    with open(fake, "wb") as handle:
        handle.write(b"\x00")
    assert os.path.exists(fake)

    pyshmem.purge()

    assert os.path.exists(fake)

    pyshmem.purge(include_cuda_orphans=True)

    assert not os.path.exists(fake)


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="purge sweeps /dev/shm (Linux only)",
)
def test_purge_preserves_unvalidated_ps_prefixed_segments():
    from multiprocessing import shared_memory

    name = "ps_0123456789abcd"
    segment = shared_memory.SharedMemory(name=name, create=True, size=8)
    pyshmem_shared._unregister(segment)
    segment.close()
    try:
        pyshmem.purge()
        reopened = shared_memory.SharedMemory(name=name)
        reopened.close()
    finally:
        try:
            cleanup = shared_memory.SharedMemory(name=name)
            cleanup.unlink()
            cleanup.close()
        except FileNotFoundError:
            pass


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="cuda ipc sweep requires /dev/shm (Linux only)",
)
def test_remove_orphaned_cuda_ipc_files_returns_removed_basenames():
    fake = f"/dev/shm/cuda.shm.pyshmemtest.{_dead_pid():x}.2"
    with open(fake, "wb") as handle:
        handle.write(b"\x00")
    try:
        removed = pyshmem_shared._remove_orphaned_cuda_ipc_files()
        assert os.path.basename(fake) in removed
        assert not os.path.exists(fake)
    finally:
        if os.path.exists(fake):
            os.remove(fake)


@pytest.mark.cpu
@pytest.mark.skipif(
    sys.platform in ("win32", "darwin"),
    reason="cuda ipc sweep requires /dev/shm (Linux only)",
)
def test_remove_orphaned_cuda_ipc_files_skips_live_producer_files():
    # A cuda.shm.* file whose producer PID is still alive must NOT be removed:
    # yanking a live CUDA IPC ref-count file corrupts the owning process's
    # tensors.  Our own PID is, by definition, alive.  Use a distinctive <id>
    # so we never collide with a real torch ref-count file for this process.
    fake = f"/dev/shm/cuda.shm.pyshmemtest.{os.getpid():x}.3"
    with open(fake, "wb") as handle:
        handle.write(b"\x00")
    try:
        removed = pyshmem_shared._remove_orphaned_cuda_ipc_files()
        assert os.path.basename(fake) not in removed
        assert os.path.exists(fake)
    finally:
        if os.path.exists(fake):
            os.remove(fake)


@pytest.mark.cpu
def test_cuda_ipc_file_producer_pid_parsing():
    parse = pyshmem_shared._cuda_ipc_file_producer_pid
    assert parse("cuda.shm.3e9.52f2.1") == 0x52F2
    assert parse("cuda.shm.abc.deadbeef.7") == 0xDEADBEEF
    # Unparseable names yield None (and are therefore never swept).
    assert parse("cuda.shm.nothex") is None
    assert parse("ps_abcdef123456") is None
    assert parse("cuda.shm.3e9.nothex.1") is None


# ---------------------------------------------------------------------------
# auto_unlink / stream() context manager (#6)
# ---------------------------------------------------------------------------


def test_create_auto_unlink_true_destroys_stream_on_context_exit(shm_name):
    with pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, auto_unlink=True
    ):
        pass

    with pytest.raises(FileNotFoundError):
        pyshmem.open(shm_name)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows named shared memory is freed when the last handle closes",
)
def test_create_auto_unlink_false_only_closes_on_context_exit(shm_name):
    with pyshmem.create(shm_name, shape=(2,), dtype=np.float32):
        pass  # auto_unlink defaults to False

    # Stream should still be accessible (POSIX keeps it alive until unlink).
    reopened = pyshmem.open(shm_name)
    reopened.close()


def test_stream_context_manager_unlinks_on_normal_exit(shm_name):
    with pyshmem.stream(shm_name, shape=(3,), dtype=np.float32) as shm:
        shm.write(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    with pytest.raises(FileNotFoundError):
        pyshmem.open(shm_name)


def test_stream_context_manager_unlinks_on_exception(shm_name):
    with pytest.raises(ValueError):
        with pyshmem.stream(shm_name, shape=(2,), dtype=np.float32):
            raise ValueError("deliberate")

    with pytest.raises(FileNotFoundError):
        pyshmem.open(shm_name)


def test_stream_context_manager_exposes_writable_shm(shm_name):
    payload = np.array([9.0, 8.0, 7.0], dtype=np.float32)

    with pyshmem.stream(shm_name, shape=(3,), dtype=np.float32) as shm:
        shm.write(payload)
        np.testing.assert_array_equal(shm.read(), payload)


# ---------------------------------------------------------------------------
# write_locked (#8)
# ---------------------------------------------------------------------------


def test_write_locked_writes_payload_when_lock_held(shm_name):
    shm = pyshmem.create(shm_name, shape=(3,), dtype=np.float32)

    with shm.locked():
        shm.write_locked(np.array([7.0, 8.0, 9.0], dtype=np.float32))

    np.testing.assert_array_equal(shm.read(), [7.0, 8.0, 9.0])
    shm.close()


def test_write_locked_increments_count(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    baseline = shm.count

    with shm.locked():
        shm.write_locked(np.array([1.0, 2.0], dtype=np.float32))

    assert shm.count == baseline + 1
    shm.close()


def test_write_locked_raises_without_active_lock(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    with pytest.raises(RuntimeError, match="write_locked"):
        shm.write_locked(np.array([1.0, 2.0], dtype=np.float32))

    shm.close()


def test_write_locked_rejects_wrong_shape(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    with shm.locked():
        with pytest.raises(ValueError, match="shape"):
            shm.write_locked(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    shm.close()


def test_write_locked_is_visible_to_safe_read(shm_name):
    writer = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    reader = pyshmem.open(shm_name)

    with writer.locked():
        writer.write_locked(np.arange(4, dtype=np.float32))

    np.testing.assert_array_equal(reader.read(), [0.0, 1.0, 2.0, 3.0])

    reader.close()
    writer.close()


def test_write_view_publishes_zero_copy_payload(shm_name):
    writer = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    reader = pyshmem.open(shm_name, readonly=True)

    with writer.write_view() as view:
        assert isinstance(view, np.ndarray)
        view[...] = [4.0, 3.0, 2.0, 1.0]

    np.testing.assert_array_equal(reader.read(), [4.0, 3.0, 2.0, 1.0])
    reader.close()
    writer.unlink()


def test_write_view_aborts_publication_on_exception(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    reader = pyshmem.open(shm_name)

    with pytest.raises(RuntimeError, match="boom"):
        with writer.write_view() as view:
            view[...] = [8.0, 9.0]
            raise RuntimeError("boom")

    with pytest.raises(pyshmem.InconsistentStreamError):
        reader.read(timeout=0.1)
    with pytest.raises(pyshmem.InconsistentStreamError):
        reader.read_publication(timeout=0.1)

    reader.close()
    writer.unlink()


def test_write_view_locked_requires_lock_and_publishes(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)

    with pytest.raises(RuntimeError, match="write_view_locked"):
        with shm.write_view_locked():
            pass

    with shm.locked():
        with shm.write_view_locked() as view:
            view[...] = [1.5, 2.5]

    np.testing.assert_array_equal(shm.read(), [1.5, 2.5])
    shm.unlink()


def test_wait_for_count_is_level_triggered(shm_name):
    writer = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    writer.write(np.array([7.0], dtype=np.float32))

    assert reader.wait_for_count(after=0, timeout=1.0) == 1
    np.testing.assert_array_equal(reader.read_after(0, timeout=1.0), [7.0])
    assert reader.last_read_count == 1

    reader.close()
    writer.unlink()


def test_stat_reads_metadata_without_attaching_payload(shm_name):
    shm = pyshmem.create(
        shm_name,
        shape=(2, 3),
        dtype=np.float32,
        notify=True,
    )
    info = pyshmem.stat(shm_name)

    assert info["name"] == shm_name
    assert info["shape"] == [2, 3]
    assert info["dtype"] == "float32"
    assert info["gpu_enabled"] is False
    assert info["notify"] is True
    assert info["creator_pid"] == os.getpid()
    assert info["creator_alive"] is True

    shm.unlink()


# ---------------------------------------------------------------------------
# read(out=) (#9)
# ---------------------------------------------------------------------------


def test_read_with_out_writes_data_into_supplied_buffer(shm_name):
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    payload = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    shm.write(payload)

    buf = np.zeros(4, dtype=np.float32)
    shm.read(out=buf)

    np.testing.assert_array_equal(buf, payload)
    shm.close()


def test_read_with_out_returns_the_same_buffer_object(shm_name):
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    shm.write(np.zeros(4, dtype=np.float32))

    buf = np.zeros(4, dtype=np.float32)
    result = shm.read(out=buf)

    assert result is buf
    shm.close()


def test_read_with_out_stays_consistent_during_concurrent_writes(shm_name):
    writer = pyshmem.create(shm_name, shape=(16,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    stop_event = threading.Event()
    buf = np.zeros(16, dtype=np.float32)
    failures: list[str] = []

    def write_loop() -> None:
        for value in range(1, 200):
            writer.write(np.full(16, value, dtype=np.float32))
        stop_event.set()

    thread = threading.Thread(target=write_loop)
    thread.start()

    while not stop_event.is_set():
        snapshot = reader.read(out=buf)
        if not np.all(snapshot == snapshot[0]):
            failures.append("inconsistent")
            break

    thread.join()
    assert failures == []

    reader.close()
    writer.close()


# ---------------------------------------------------------------------------
# Lock directory isolation (#11)
# ---------------------------------------------------------------------------


def test_lock_path_default_includes_uid_prefix():
    uid = getattr(os, "getuid", lambda: 0)()
    path = pyshmem_shared._lock_path("any_stream")
    assert f"pyshmem-locks-{uid}" in path


def test_lock_path_uses_pyshmem_lock_dir_env_var(monkeypatch, tmp_path):
    custom_dir = str(tmp_path / "custom_locks")
    monkeypatch.setenv("PYSHMEM_LOCK_DIR", custom_dir)
    path = pyshmem_shared._lock_path("any_stream")
    assert path.startswith(custom_dir + os.sep)


def test_stream_still_lockable_with_custom_lock_dir(
    shm_name, monkeypatch, tmp_path
):
    custom_dir = str(tmp_path / "locks")
    monkeypatch.setenv("PYSHMEM_LOCK_DIR", custom_dir)

    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.write(np.array([1.0, 2.0], dtype=np.float32))

    with shm.locked():
        result = shm.read(safe=False)
    np.testing.assert_array_equal(result, [1.0, 2.0])

    shm.close()


# ---------------------------------------------------------------------------
# describe (#13)
# ---------------------------------------------------------------------------


def test_describe_returns_string_containing_all_expected_fields(shm_name):
    shm = pyshmem.create(shm_name, shape=(3,), dtype=np.float32)
    shm.write(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    desc = shm.describe()

    assert isinstance(desc, str)
    for field in (
        "name:",
        "shape:",
        "dtype:",
        "size:",
        "gpu_enabled:",
        "gpu_device:",
        "cpu_mirror:",
        "count:",
        "write_time:",
        "write_seq:",
        "owner:",
    ):
        assert field in desc, f"missing field {field!r}"
    assert shm_name in desc

    shm.close()


def test_describe_reflects_current_write_count(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.write(np.zeros(2, dtype=np.float32))

    desc = shm.describe()
    assert "count:        1" in desc

    shm.close()


def test_describe_raises_on_closed_stream(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.close()

    with pytest.raises(RuntimeError, match="closed shared memory"):
        shm.describe()


# ---------------------------------------------------------------------------
# read_new write_sequence check (#3)
# ---------------------------------------------------------------------------


def test_read_new_waits_for_in_progress_write_to_complete(shm_name):
    """read_new must not return early when write_sequence is odd.

    (write in progress)
    """
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    shm.write(np.zeros(2, dtype=np.float32))

    # Manually start a write without finishing it — sequence is now odd.
    shm._mark_write_started()
    assert shm.write_sequence % 2 == 1

    def finish_write_after_delay() -> None:
        time.sleep(0.05)
        np.copyto(shm._array, np.array([3.0, 4.0], dtype=np.float32))
        shm._finish_write()

    thread = threading.Thread(target=finish_write_after_delay)
    thread.start()

    start = time.monotonic()
    result = shm.read_new(timeout=1.0)
    elapsed = time.monotonic() - start
    thread.join()

    assert elapsed >= 0.04, "read_new returned before write completed"
    np.testing.assert_array_equal(result, [3.0, 4.0])

    shm.close()


# ---------------------------------------------------------------------------
# read_new_async (#15)
# ---------------------------------------------------------------------------


def test_read_new_async_returns_new_payload(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    writer.write(np.zeros(2, dtype=np.float32))

    async def _run():
        def delayed_write() -> None:
            time.sleep(0.05)
            writer.write(np.array([5.0, 6.0], dtype=np.float32))

        thread = threading.Thread(target=delayed_write)
        thread.start()
        start = time.monotonic()
        result = await reader.read_new_async(timeout=1.0)
        elapsed = time.monotonic() - start
        thread.join()

        assert elapsed >= 0.04
        np.testing.assert_array_equal(result, [5.0, 6.0])

    asyncio.run(_run())

    reader.close()
    writer.close()


def test_read_new_async_returns_new_payload_on_notify_stream(shm_name):
    # Exercises the async futex-park path: the offloaded kernel wait must not
    # block the event loop and must still deliver the payload.
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=True
    )
    reader = pyshmem.open(shm_name)
    writer.write(np.zeros(2, dtype=np.float32))

    async def _run():
        def delayed_write() -> None:
            time.sleep(0.05)
            writer.write(np.array([5.0, 6.0], dtype=np.float32))

        thread = threading.Thread(target=delayed_write)
        thread.start()
        result = await reader.read_new_async(timeout=1.0)
        thread.join()
        np.testing.assert_array_equal(result, [5.0, 6.0])

    asyncio.run(_run())

    reader.close()
    writer.unlink()


def test_read_new_async_times_out_when_no_write_arrives(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)

    async def _run():
        with pytest.raises(TimeoutError):
            await shm.read_new_async(timeout=0.05)

    asyncio.run(_run())

    shm.close()


def test_read_new_async_raises_on_closed_stream(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    shm.close()

    async def _run():
        with pytest.raises(RuntimeError, match="closed shared memory"):
            await shm.read_new_async(timeout=0.01)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# to_config / create_from_config (#16)
# ---------------------------------------------------------------------------


def test_to_config_contains_expected_keys_and_values(shm_name):
    shm = pyshmem.create(shm_name, shape=(2, 3), dtype=np.float64)

    cfg = shm.to_config()

    assert cfg["name"] == shm_name
    assert cfg["shape"] == [2, 3]
    assert cfg["dtype"] == "float64"
    assert cfg["gpu_device"] is None
    assert cfg["cpu_mirror"] is True

    shm.close()


def test_to_config_dtype_is_plain_string(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.int32)

    cfg = shm.to_config()

    assert isinstance(cfg["dtype"], str)
    assert cfg["dtype"] == "int32"

    shm.close()


def test_create_from_config_round_trip(shm_name):
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.int32)
    cfg = shm.to_config()
    shm.unlink()

    recreated = pyshmem.SharedMemory.create_from_config(cfg)

    assert recreated.name == shm_name
    assert recreated.shape == (4,)
    assert recreated.dtype == np.dtype(np.int32)
    assert recreated.gpu_device is None

    recreated.close()


def test_create_from_config_defaults_dtype_to_float32(shm_name):
    shm = pyshmem.SharedMemory.create_from_config(
        {"name": shm_name, "shape": [3]}
    )

    assert shm.dtype == np.dtype(np.float32)

    shm.close()


def test_create_from_config_write_read_round_trip(shm_name):
    original = pyshmem.create(shm_name, shape=(3,), dtype=np.float32)
    cfg = original.to_config()
    original.unlink()

    payload = np.array([1.1, 2.2, 3.3], dtype=np.float32)
    shm = pyshmem.SharedMemory.create_from_config(cfg)
    shm.write(payload)
    np.testing.assert_array_almost_equal(shm.read(), payload)

    shm.close()


# ---------------------------------------------------------------------------
# CLI (#12)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="CLI list requires /dev/shm (Linux only)",
)
def test_cli_list_shows_created_stream_name(shm_name, capsys):
    import pyshmem._cli as cli

    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    try:
        exit_code = cli.main(["list"])
        assert exit_code == 0
        captured = capsys.readouterr()
        # CLI list reports the user-visible name, not the hashed segment id.
        assert shm_name in captured.out
        assert pyshmem_shared._segment_base_name(shm_name) not in captured.out
    finally:
        shm.close()


def test_cli_unlink_destroys_named_stream(shm_name):
    import pyshmem._cli as cli

    pyshmem.create(shm_name, shape=(2,), dtype=np.float32).close()

    exit_code = cli.main(["unlink", shm_name])
    assert exit_code == 0

    with pytest.raises(FileNotFoundError):
        pyshmem.open(shm_name)


def test_cli_unlink_multiple_names(shm_name):
    import pyshmem._cli as cli

    name_a = f"{shm_name}_a"
    name_b = f"{shm_name}_b"
    pyshmem.create(name_a, shape=(2,), dtype=np.float32).close()
    pyshmem.create(name_b, shape=(2,), dtype=np.float32).close()

    try:
        exit_code = cli.main(["unlink", name_a, name_b])
        assert exit_code == 0

        with pytest.raises(FileNotFoundError):
            pyshmem.open(name_a)
        with pytest.raises(FileNotFoundError):
            pyshmem.open(name_b)
    finally:
        pyshmem.unlink(name_a)
        pyshmem.unlink(name_b)


def test_cli_no_command_exits_nonzero(capsys):
    import pyshmem._cli as cli

    exit_code = cli.main([])
    assert exit_code == 1


def test_cli_purge_cuda_orphans_requires_explicit_flag(monkeypatch):
    import pyshmem._cli as cli

    calls = []

    def fake_purge(*, include_cuda_orphans=False):
        calls.append(include_cuda_orphans)
        return []

    monkeypatch.setattr(pyshmem, "purge", fake_purge)
    assert cli.main(["purge"]) == 0
    assert cli.main(["purge", "--include-cuda-orphans"]) == 0
    assert calls == [False, True]


def test_read_new_writes_into_preallocated_out_buffer(shm_name):
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    try:
        shm.write(np.zeros(4, dtype=np.float32))
        buffer = np.empty(4, dtype=np.float32)

        writer = threading.Thread(
            target=lambda: (
                time.sleep(0.05),
                shm.write(np.arange(4, dtype=np.float32)),
            )
        )
        writer.start()
        result = shm.read_new(timeout=5.0, out=buffer)
        writer.join()

        assert result is buffer
        assert np.array_equal(buffer, np.arange(4, dtype=np.float32))
    finally:
        shm.close()


def test_read_new_async_forwards_out_buffer(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float64)
    try:
        buffer = np.empty(2, dtype=np.float64)

        async def scenario():
            writer = threading.Thread(
                target=lambda: (
                    time.sleep(0.05),
                    shm.write(np.array([5.0, 6.0])),
                )
            )
            writer.start()
            result = await shm.read_new_async(timeout=5.0, out=buffer)
            writer.join()
            return result

        result = asyncio.run(scenario())
        assert result is buffer
        assert np.array_equal(buffer, [5.0, 6.0])
    finally:
        shm.close()


def test_failed_write_is_invalid_until_replaced(shm_name, monkeypatch):
    shm = pyshmem.create(shm_name, shape=(4,), dtype=np.float32)
    original_copyto = pyshmem_shared.np.copyto

    def fail_copy(*args, **kwargs):
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(pyshmem_shared.np, "copyto", fail_copy)
    with pytest.raises(RuntimeError, match="injected copy failure"):
        shm.write(np.ones(4, dtype=np.float32))
    monkeypatch.setattr(pyshmem_shared.np, "copyto", original_copyto)

    assert shm.write_sequence < 0
    with pytest.raises(pyshmem.InconsistentStreamError):
        shm.read()

    replacement = np.arange(4, dtype=np.float32)
    shm.write(replacement)
    assert shm.write_sequence > 0 and shm.write_sequence % 2 == 0
    np.testing.assert_array_equal(shm.read(), replacement)
    shm.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="crash recovery relies on POSIX process-shared locks",
)
def test_reader_detects_writer_process_crash_mid_write(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    context = mp.get_context("spawn")
    event = context.Event()
    process = context.Process(
        target=_crash_during_write, args=(shm_name, event)
    )
    process.start()
    assert event.wait(timeout=5)
    process.join(timeout=20)
    assert process.exitcode == 0

    with pytest.raises(pyshmem.InconsistentStreamError, match="exited"):
        shm.read(timeout=1.0)

    shm.write(np.array([8.0, 9.0], dtype=np.float32))
    np.testing.assert_array_equal(shm.read(), [8.0, 9.0])
    shm.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="crash recovery relies on POSIX process-shared locks",
)
def test_repeated_writer_kills_recover_each_time(shm_name):
    shm = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    context = mp.get_context("spawn")
    try:
        for i in range(3):
            event = context.Event()
            process = context.Process(
                target=_crash_during_write, args=(shm_name, event)
            )
            process.start()
            assert event.wait(timeout=5)
            process.join(timeout=20)
            assert process.exitcode == 0

            with pytest.raises(pyshmem.InconsistentStreamError):
                shm.read(timeout=1.0)

            payload = np.array([float(i), float(i + 1)], dtype=np.float32)
            shm.write(payload)
            np.testing.assert_array_equal(shm.read(), payload)
    finally:
        shm.close()


def test_concurrent_writers_and_reader_stay_consistent(shm_name):
    shm = pyshmem.create(shm_name, shape=(128,), dtype=np.int64)
    stop = threading.Event()
    errors: list[str] = []

    def writer(value: int) -> None:
        handle = pyshmem.open(shm_name)
        try:
            payload = np.full(128, value, dtype=np.int64)
            while not stop.is_set():
                handle.write(payload)
        except Exception as exc:  # pragma: no cover - surfaced via assert
            errors.append(f"writer {value}: {exc!r}")
        finally:
            handle.close()

    threads = [
        threading.Thread(target=writer, args=(value,))
        for value in (1, 2, 3, 4)
    ]
    for thread in threads:
        thread.start()

    reader = pyshmem.open(shm_name)
    deadline = time.monotonic() + 1.0
    reads = 0
    try:
        while time.monotonic() < deadline:
            snapshot = reader.read()
            # A seqlock snapshot must never mix two writers' payloads.
            if not np.all(snapshot == snapshot[0]):
                errors.append("torn snapshot")
                break
            reads += 1
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive(), "writer thread deadlocked"
        reader.close()
        shm.close()

    assert errors == []
    assert reads > 0


STRESS_ELEMENTS = 16_384


def _stress_writer(name, value, start, stop, results) -> None:
    shm = pyshmem.open(name)
    payload = np.full(STRESS_ELEMENTS, value, dtype=np.int64)
    writes = 0
    try:
        start.wait(10.0)
        while not stop.is_set():
            if writes % 2:
                shm.write(payload, frame_id=value)
            else:
                with shm.write_view(frame_id=value) as view:
                    view[: STRESS_ELEMENTS // 2] = value
                    view[STRESS_ELEMENTS // 2 :] = value
            writes += 1
    finally:
        shm.close()
        results.put(("writer", writes))


def _stress_reader(name, start, stop, results) -> None:
    shm = pyshmem.open(name, readonly=True)
    out = np.empty(STRESS_ELEMENTS, dtype=np.int64)
    reads = torn = regressions = 0
    last_count = 0
    try:
        start.wait(10.0)
        while not stop.is_set():
            publication = shm.read_publication(out=out)
            # Every writer fills the whole payload with its own value and
            # stamps the same value as frame_id, so any mix of generations
            # (payload halves, or payload vs. token) is a torn snapshot.
            if not (out == out[0]).all() or publication.frame_id != out[0]:
                torn += 1
            if publication.count < last_count:
                regressions += 1
            last_count = publication.count
            reads += 1
    finally:
        shm.close()
        results.put(("reader", (reads, torn, regressions)))


def test_cross_process_writers_and_readers_never_tear(shm_name):
    # Spawned writers contend for the process-shared lock while spawned
    # readers take lock-free seqlock snapshots.  Mutual exclusion must keep
    # every completed write counted, and readers must never accept a torn
    # payload/token pair or see the count go backwards.
    shm = pyshmem.create(shm_name, shape=(STRESS_ELEMENTS,), dtype=np.int64)
    context = mp.get_context("spawn")
    start = context.Event()
    stop = context.Event()
    results = context.Queue()
    processes = [
        context.Process(
            target=_stress_writer,
            args=(shm_name, value, start, stop, results),
        )
        for value in (1, 2, 3)
    ] + [
        context.Process(
            target=_stress_reader, args=(shm_name, start, stop, results)
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    try:
        start.set()
        time.sleep(1.5)
        stop.set()
        reports = [results.get(timeout=30.0) for _ in processes]
        for process in processes:
            process.join(timeout=30.0)
            assert process.exitcode == 0
    finally:
        stop.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
    writes = sum(value for kind, value in reports if kind == "writer")
    readers = [value for kind, value in reports if kind == "reader"]
    try:
        assert shm.count == writes
        assert all(reads > 0 for reads, _, _ in readers)
        assert [(torn, regressions) for _, torn, regressions in readers] == [
            (0, 0),
            (0, 0),
        ]
    finally:
        shm.unlink()


def test_locked_releases_the_lock_when_the_block_raises(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    scope = shm.locked(timeout=1.0)
    try:
        with pytest.raises(KeyError):
            with scope as handle:
                assert handle is shm
                assert shm._lock_state.depth == 1
                raise KeyError("boom")
        assert shm._lock_state.depth == 0
        assert shm._lock_state.owner_thread_id is None
        # The lock is free again for a fresh scope.
        with shm.locked(timeout=1.0):
            shm.write_locked(np.ones(1, dtype=np.float32))
        assert shm.count == 1
    finally:
        shm.unlink()


def test_locked_many_releases_acquired_locks_when_one_times_out(shm_name):
    first = pyshmem.create(f"{shm_name}_a", shape=(1,), dtype=np.float32)
    second = pyshmem.create(f"{shm_name}_b", shape=(1,), dtype=np.float32)
    blocker = threading.Event()
    release = threading.Event()

    def hold_second():
        with second.locked():
            blocker.set()
            release.wait(5.0)

    thread = threading.Thread(target=hold_second)
    thread.start()
    try:
        assert blocker.wait(5.0)
        with pytest.raises(TimeoutError):
            with pyshmem.locked_many([second, first], timeout=0.05):
                pass
        # The first lock (taken before the timeout) was released again.
        assert first._lock_state.depth == 0
        assert first._lock_state.owner_thread_id is None
    finally:
        release.set()
        thread.join(5.0)
        first.unlink()
        second.unlink()


def test_locked_many_accepts_duck_typed_handles(shm_name):
    # Anything with a name and a locked() context manager still works (test
    # doubles in downstream projects rely on this), and exceptions from the
    # block reach each handle's own context manager.
    events: list[tuple[str, str]] = []

    class Handle:
        def __init__(self, name):
            self.name = name

        @contextmanager
        def locked(self, *, timeout=None, poll_interval=1e-3):
            events.append(("enter", self.name))
            try:
                yield self
            except KeyError:
                events.append(("saw KeyError", self.name))
                raise
            finally:
                events.append(("exit", self.name))

    real = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    fakes = [Handle(f"{shm_name}_b"), Handle(f"{shm_name}_a")]
    try:
        with pytest.raises(KeyError):
            with pyshmem.locked_many([*fakes, real], timeout=1.0) as handles:
                assert handles == (*fakes, real)
                assert real._lock_state.depth == 1
                raise KeyError("boom")
        assert real._lock_state.depth == 0
        assert events == [
            ("enter", f"{shm_name}_a"),
            ("enter", f"{shm_name}_b"),
            ("saw KeyError", f"{shm_name}_b"),
            ("exit", f"{shm_name}_b"),
            ("saw KeyError", f"{shm_name}_a"),
            ("exit", f"{shm_name}_a"),
        ]
    finally:
        real.unlink()


def test_read_timeout_bounds_in_progress_write(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    shm._mark_write_started()
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="stable write"):
        shm.read(timeout=0.05)
    assert time.monotonic() - start < 0.25
    shm._abort_write()
    shm.close()


def test_lock_timeout_includes_same_process_thread_wait(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    ready = threading.Event()

    def hold_lock():
        with shm.locked():
            ready.set()
            time.sleep(0.3)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    assert ready.wait(timeout=1)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        shm.acquire(timeout=0.05)
    elapsed = time.monotonic() - start
    holder.join()
    assert elapsed < 0.2
    shm.close()


def test_last_close_releases_per_name_lock_file_descriptor(shm_name):
    first = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    second = pyshmem.open(shm_name)
    state = first._lock_state
    assert state.reference_count == 2

    first.close()
    assert state.reference_count == 1
    assert not state.file_handle.closed
    second.close()

    assert state.reference_count == 0
    assert state.file_handle.closed
    assert state.path not in pyshmem_shared._THREAD_LOCKS


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="inode generation semantics require POSIX",
)
def test_refresh_if_stale_rebinds_new_inode(tmp_path):
    path = str(tmp_path / "sub" / "probe.lock")
    state = pyshmem_shared._SharedLockState(path)
    original_inode = state.inode
    try:
        # Unchanged inode: refresh is a no-op and keeps the same handle.
        handle_before = state.file_handle
        state.refresh_if_stale()
        assert state.file_handle is handle_before
        assert state.inode == original_inode

        # Simulate an unlink()/recreate: a new inode now lives at the path.
        os.unlink(path)
        fresh_handle, fresh_inode = pyshmem_shared._open_lock_file(path)
        try:
            assert fresh_inode != original_inode
            state.refresh_if_stale()
            assert state.file_handle is not handle_before
            assert handle_before.closed
            assert state.inode == fresh_inode
            assert state.inode == os.stat(path).st_ino
        finally:
            fresh_handle.close()
    finally:
        state.file_handle.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="inode generation semantics require POSIX",
)
def test_refresh_if_stale_recreates_a_removed_lock_file(tmp_path):
    path = str(tmp_path / "probe.lock")
    state = pyshmem_shared._SharedLockState(path)
    handle_before = state.file_handle
    try:
        # The lock file was unlinked and nothing recreated it yet: the stale
        # descriptor is replaced by a fresh file at the same pathname.
        os.unlink(path)
        state.refresh_if_stale()
        assert state.file_handle is not handle_before
        assert handle_before.closed
        assert state.inode == os.stat(path).st_ino
    finally:
        state.file_handle.close()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="inode generation semantics require POSIX",
)
def test_acquire_reconverges_after_unlink_recreate(shm_name):
    # Handle A keeps the original lock inode open, as a live process would.
    a = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    a.acquire()
    a.release()
    lock_path = a._lock_state.path
    original_inode = a._lock_state.inode
    assert os.stat(lock_path).st_ino == original_inode

    # Model another process destroying and recreating the stream: the lock
    # file is unlinked and a new inode appears at the same pathname.
    os.unlink(lock_path)
    fresh_handle, fresh_inode = pyshmem_shared._open_lock_file(lock_path)
    try:
        assert fresh_inode != original_inode
        # A's handle is now stale.  Acquiring must rebind it to the current
        # inode so A and the other process serialise on the same lock file.
        a.acquire()
        try:
            assert a._lock_state.inode == fresh_inode
            assert a._lock_state.inode == os.stat(lock_path).st_ino
        finally:
            a.release()
    finally:
        fresh_handle.close()
        a.close()
        pyshmem.unlink(shm_name)


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX lifecycle semantics"
)
def test_unlink_recreate_preserves_name_lock_inode(shm_name):
    original = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    lock_path = original._lock_state.path
    original_inode = os.stat(lock_path).st_ino
    original.unlink()

    replacement = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    try:
        assert os.stat(lock_path).st_ino == original_inode
        assert replacement._lock_state.inode == original_inode
    finally:
        replacement.unlink()


def test_recreated_stream_has_new_instance_id(shm_name):
    original = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    original_id = original.instance_id
    assert original_id is not None
    assert len(original_id) == 32
    original.unlink()

    replacement = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    try:
        assert replacement.instance_id is not None
        assert replacement.instance_id != original_id
    finally:
        replacement.unlink()


@pytest.mark.skipif(
    WINDOWS_SHARED_MEMORY_IS_EPHEMERAL,
    reason="Windows keeps a name alive while any handle is open, so a "
    "replacement generation cannot be created under a stale handle",
)
def test_stale_handle_cannot_unlink_replacement(shm_name):
    original = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    stale = pyshmem.open(shm_name)
    original.write(np.array([11], dtype=np.int64))

    pyshmem.unlink(shm_name)
    replacement = pyshmem.create(shm_name, shape=(1,), dtype=np.int64)
    replacement.write(np.array([22], dtype=np.int64))
    try:
        # POSIX keeps the old mapping alive and isolated from the new stream.
        np.testing.assert_array_equal(stale.read(), np.array([11]))
        stale.write(np.array([33], dtype=np.int64))
        np.testing.assert_array_equal(replacement.read(), np.array([22]))

        with pytest.raises(pyshmem.StaleStreamError, match="newer generation"):
            stale.unlink()

        current = pyshmem.open(shm_name)
        try:
            np.testing.assert_array_equal(current.read(), np.array([22]))
        finally:
            current.close()
    finally:
        stale.close()
        replacement.unlink()


@pytest.mark.skipif(
    not hasattr(os, "fork"), reason="fork-state hardening requires os.fork"
)
@pytest.mark.filterwarnings(
    "ignore:.*multi-threaded.*fork.*:DeprecationWarning"
)
def test_fork_resets_inherited_lock_state(shm_name):
    shm = pyshmem.create(shm_name, shape=(1,), dtype=np.float32)
    shm.acquire()  # parent holds the cross-process lock across the fork
    try:
        pid = os.fork()
        if pid == 0:
            # Child: it must not inherit the parent's held-lock state, and its
            # lock file description must be independent (so real acquisition is
            # attempted and blocks on the parent's still-held cross-process
            # lock rather than falsely succeeding).
            try:
                state = shm._lock_state
                reset = state.owner_thread_id is None and state.depth == 0
                blocked = False
                if reset:
                    try:
                        shm.acquire(timeout=0.1)
                    except TimeoutError:
                        blocked = True
                os._exit(0 if (reset and blocked) else 1)
            except BaseException:
                os._exit(2)
        else:
            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status)
            assert os.WEXITSTATUS(status) == 0
    finally:
        shm.release()
        shm.close()


def _finishes_within(target, seconds=5.0):
    errors = []

    def _run():
        try:
            target()
        except BaseException as exc:  # surfaced by the assertion below
            errors.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), "deadlocked"
    assert not errors, errors


def test_finalizer_during_lock_setup_does_not_deadlock(shm_name, monkeypatch):
    # Garbage collection can run a SharedMemory finalizer inside any
    # allocation, including pyshmem's own lock-file setup for another stream.
    owner = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    stale = pyshmem.open(shm_name)
    other_name = f"{shm_name}_other"
    original_open = pyshmem_shared._open_lock_file

    def _open_with_finalizer(path):
        stale.__del__()
        return original_open(path)

    monkeypatch.setattr(
        pyshmem_shared, "_open_lock_file", _open_with_finalizer
    )
    try:
        _finishes_within(
            lambda: pyshmem.create(
                other_name, shape=(2,), dtype=np.float32
            ).unlink()
        )
    finally:
        monkeypatch.undo()
        owner.unlink()


def test_finalizer_under_lock_guard_does_not_deadlock(shm_name):
    owner = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    stale = pyshmem.open(shm_name)

    def _finalize_while_guarded():
        with pyshmem_shared._THREAD_LOCK_GUARD:
            stale.__del__()

    try:
        _finishes_within(_finalize_while_guarded)
    finally:
        owner.unlink()


def _hold_lock_in_thread(handle):
    acquired, release = threading.Event(), threading.Event()

    def _hold():
        with handle.locked():
            acquired.set()
            release.wait(5.0)

    worker = threading.Thread(target=_hold, daemon=True)
    worker.start()
    assert acquired.wait(5.0)
    return worker, release


def test_close_succeeds_while_another_handle_holds_the_lock(shm_name):
    # The lock is shared per name; a reader closing its own handle must not
    # fail because a writer thread is mid-write through a different handle.
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    reader = pyshmem.open(shm_name)
    worker, release = _hold_lock_in_thread(writer)
    try:
        reader.close()
    finally:
        release.set()
        worker.join(5.0)
        writer.unlink()


def test_close_refuses_a_handle_locked_by_another_thread(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    worker, release = _hold_lock_in_thread(writer)
    try:
        with pytest.raises(RuntimeError, match="another thread owns its lock"):
            writer.close(timeout=0.05)
        # The failed close leaves the handle usable.
        assert writer.count == 0
        np.testing.assert_array_equal(writer.read(), np.zeros(2))
    finally:
        release.set()
        worker.join(5.0)
        writer.unlink()


def test_close_waits_for_a_lock_scope_in_another_thread(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    worker, release = _hold_lock_in_thread(writer)
    timer = threading.Timer(0.1, release.set)
    timer.start()
    try:
        writer.close(timeout=10.0)
        assert release.is_set()
        with pytest.raises(RuntimeError, match="closed"):
            writer.read()
    finally:
        release.set()
        worker.join(5.0)
        pyshmem.unlink(shm_name)


def test_close_keeps_the_lock_this_thread_holds_on_another_handle(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    other = pyshmem.open(shm_name)
    try:
        with writer.locked():
            other.close()
            writer.write_locked(np.ones(2))
        assert writer.count == 1
    finally:
        writer.unlink()


def test_write_waiting_for_the_lock_fails_when_the_handle_closes(shm_name):
    # The write passes its closed check, then waits for the lock that another
    # handle holds. Continuing after close() would write to unmapped memory.
    holder = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    writer = pyshmem.open(shm_name)
    worker, release = _hold_lock_in_thread(holder)
    errors = []

    def _write():
        try:
            writer.write(np.ones(2))
        except Exception as exc:
            errors.append(exc)

    waiting = threading.Thread(target=_write, daemon=True)
    try:
        waiting.start()
        time.sleep(0.1)
        writer.close()
        release.set()
        waiting.join(5.0)
        assert not waiting.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
        assert "closed shared memory" in str(errors[0])
        assert holder.count == 0
    finally:
        release.set()
        worker.join(5.0)
        holder.unlink()


_CLOSE_RACE = """
import sys, threading, time
import numpy as np
import pyshmem

name, call = sys.argv[1:]
payload = np.ones((1024, 1024), dtype=np.float32)
out = np.empty_like(payload)
owner = pyshmem.create(name, shape=payload.shape, dtype=np.float32)
try:
    for attempt in range(60):
        handle = pyshmem.open(name)
        started = threading.Event()

        def run():
            try:
                while True:
                    if call == "write":
                        handle.write(payload)
                    elif call == "read":
                        handle.read(out=out)
                    else:
                        handle.read_publication(out=out)
                    started.set()
            except RuntimeError:
                pass

        thread = threading.Thread(target=run)
        thread.start()
        started.wait()
        time.sleep(attempt * 2e-5)
        handle.close()
        thread.join()
finally:
    owner.unlink()
"""


@pytest.mark.parametrize("call", ["write", "read", "read_publication"])
def test_close_during_a_copy_does_not_crash(shm_name, call):
    # NumPy releases the GIL while it copies, so an unguarded close() unmaps
    # the segment under the copy. In a subprocess: the failure is a SIGSEGV.
    result = subprocess.run(
        [sys.executable, "-c", _CLOSE_RACE, shm_name, call],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("notify", [False, True])
@pytest.mark.parametrize(
    "call",
    [
        lambda h: h.read_new(timeout=10.0),
        lambda h: h.read_new_publication(timeout=10.0),
        lambda h: h.read_after(h.count, timeout=10.0),
        lambda h: h.read_after_publication(h.count, timeout=10.0),
        lambda h: h.wait_for_count(after=h.count, timeout=10.0),
    ],
    ids=[
        "read_new",
        "read_new_publication",
        "read_after",
        "read_after_publication",
        "wait_for_count",
    ],
)
def test_close_wakes_a_reader_blocked_on_the_handle(shm_name, notify, call):
    # Closing used to unmap the segments under a reader parked in a blocking
    # read on the same handle, which crashed the process.
    writer = pyshmem.create(
        shm_name, shape=(2,), dtype=np.float32, notify=notify
    )
    reader = pyshmem.open(shm_name)
    outcome = {}

    def _block():
        try:
            call(reader)
            outcome["returned"] = True
        except RuntimeError as exc:
            outcome["error"] = str(exc)

    worker = threading.Thread(target=_block, daemon=True)
    worker.start()
    time.sleep(0.2)
    try:
        started = time.monotonic()
        reader.close()
        worker.join(5.0)
        assert not worker.is_alive()
        assert time.monotonic() - started < 2.0
        assert "closed while a read was waiting" in outcome.get("error", "")
        with pytest.raises(RuntimeError, match="closed shared memory"):
            reader.read()
    finally:
        writer.unlink()


def test_close_wakes_an_async_reader(shm_name):
    writer = pyshmem.create(shm_name, shape=(2,), dtype=np.float32)
    reader = pyshmem.open(shm_name)

    async def _scenario():
        task = asyncio.ensure_future(reader.read_new_async(timeout=10.0))
        await asyncio.sleep(0.2)
        await asyncio.to_thread(reader.close)
        with pytest.raises(
            RuntimeError, match="closed while a read was waiting"
        ):
            await task

    try:
        asyncio.run(_scenario())
    finally:
        writer.unlink()


def test_importing_pyshmem_and_cpu_streams_do_not_import_torch(tmp_path):
    """torch takes most of a second to import; CPU-only use must not pay it."""
    import subprocess
    import sys
    import uuid

    name = f"lazy_torch_{uuid.uuid4().hex[:8]}"
    code = (
        "import sys, numpy as np, pyshmem;"
        f"s = pyshmem.create({name!r}, shape=(4,), dtype=np.float32);"
        "s.write(np.ones(4, np.float32)); s.read(); s.close(); pyshmem.unlink("
        f"{name!r});"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
