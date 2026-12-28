# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ForwardCache, device_binding, and cubin materialization hot paths."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import pickle
from types import SimpleNamespace
import zlib

from ignition.preparation import aot, device_binding, inductor_tuning
from ignition.runtime_patches import static_triton


def test_triton_call_args_caches_signature_and_tracks_callable_identity(monkeypatch):
    from torch._inductor.async_compile import AsyncCompile

    device_binding._callable_signature.cache_clear()
    sig_calls = []
    real_signature = inspect.signature

    def spy_signature(fn):
        sig_calls.append(fn)
        return real_signature(fn)

    monkeypatch.setattr(device_binding.inspect, "signature", spy_signature)
    call = ast.parse("async_compile.triton('triton_k', 'code_body', 'cuda')").body[0].value
    assert device_binding._triton_call_args(call)[0] == "triton_k"
    assert device_binding._triton_call_args(call)[0] == "triton_k"
    assert len(sig_calls) == 1

    # Replacing AsyncCompile.triton with a different callable misses the cache cleanly.
    def custom_triton(self, kernel_name, source_code, device_str="cuda"):
        pass

    monkeypatch.setattr(AsyncCompile, "triton", custom_triton)
    assert device_binding._triton_call_args(call)[0] == "triton_k"
    assert len(sig_calls) == 2


def test_write_cubin_atomic_memoizes_verified_files_and_invalidates_on_change(tmp_path, monkeypatch):
    with static_triton._VERIFIED_CUBIN_LOCK:
        static_triton._VERIFIED_CUBINS.clear()

    target = tmp_path / "kernel.cubin"
    payload_a = b"\x7fELF" + b"A" * 1024
    payload_b = b"\x7fELF" + b"B" * 1024

    reads = []
    real_read_bytes = Path.read_bytes

    def spy_read_bytes(self):
        reads.append(self)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)

    # First write creates target and records its stat + digest.
    static_triton.write_cubin_atomic(target, payload_a)
    assert real_read_bytes(target) == payload_a
    reads.clear()

    # Repeated identical write hits stat-verified memo without calling read_bytes().
    static_triton.write_cubin_atomic(target, payload_a)
    assert reads == []

    # Writing different bytes misses digest check and replaces atomically.
    static_triton.write_cubin_atomic(target, payload_b)
    assert real_read_bytes(target) == payload_b
    reads.clear()

    # Deleting target misses stat() and re-creates it cleanly.
    target.unlink()
    static_triton.write_cubin_atomic(target, payload_b)
    assert real_read_bytes(target) == payload_b
    reads.clear()

    # Replacing target via another writer (new inode) misses stat key and repairs it.
    other = tmp_path / "other.tmp"
    other.write_bytes(payload_a)
    other.replace(target)
    static_triton.write_cubin_atomic(target, payload_b)
    assert real_read_bytes(target) == payload_b


def test_uncompressed_freeze_skips_zlib_roundtrip_and_clears_on_prepare_capture(monkeypatch):
    entry = SimpleNamespace(compiled_fw=SimpleNamespace(result=SimpleNamespace(_triton_bundle=None)))
    initial_payload = zlib.compress(pickle.dumps((entry, {}, {})), level=1)

    backend = aot.StorageBackend.__new__(aot.StorageBackend)
    backend.artifact = None
    backend._serialized_artifact = initial_payload
    backend._serialized_artifact_raw = None
    backend._cuda_allocation_sizes = (1024,)
    backend._tuning_frozen = False
    backend.inputs = ()
    backend.invocations = ()
    backend.signature = ()

    graph = SimpleNamespace(_triton_bundle=None, device_idxs={0}, source_code="")
    bound = SimpleNamespace(backend=backend, execution_identity=None)

    selections = inductor_tuning.InductorSelections("cuda:0", source_identity=None)
    selections.forwards[id(bound)] = (backend, graph, {})

    compress_calls = []
    decompress_calls = []
    real_compress = zlib.compress
    real_decompress = zlib.decompress

    def spy_compress(*args, **kwargs):
        compress_calls.append(True)
        return real_compress(*args, **kwargs)

    def spy_decompress(*args, **kwargs):
        decompress_calls.append(True)
        return real_decompress(*args, **kwargs)

    monkeypatch.setattr(zlib, "compress", spy_compress)
    monkeypatch.setattr(zlib, "decompress", spy_decompress)

    with inductor_tuning._uncompressed_freeze():
        selections.freeze(bound)
    assert compress_calls == []
    assert len(decompress_calls) == 1  # Decompressed initial input once.
    assert backend._serialized_artifact is None
    assert isinstance(backend._serialized_artifact_raw, bytes)

    # serialize_compile_artifacts reads _serialized_artifact_raw directly with zero zlib.decompress.
    decompress_calls.clear()
    serialized = aot.StorageBackend.serialize_compile_artifacts(backend)
    assert decompress_calls == []
    artifact_bytes, _, _, _, frozen_flag, sizes = pickle.loads(serialized)
    assert artifact_bytes == backend._serialized_artifact_raw
    assert frozen_flag is True
    assert sizes == (1024,)

    # prepare_capture accounts for and clears _serialized_artifact_raw.
    raw_len = len(backend._serialized_artifact_raw)
    backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=SimpleNamespace()))
    fake_guards = SimpleNamespace(
        cache_entry=None,
        extra_state=None,
        diff_guard_root=None,
        diff_guard_sources=set(),
        code_parts=[],
        verbose_code_parts=None,
    )
    fake_state = SimpleNamespace(
        signature=inspect.signature(lambda forward: None),
        runtime_env=SimpleNamespace(closure=()),
        guards_state=b"gs",
        guard_manager=fake_guards,
        compiled_fn=backend,
    )
    real_bound = aot.BoundForward(
        artifact=SimpleNamespace(_artifacts=fake_state, fn=lambda forward: None),
        owner=object(),
        cache_hit=True,
    )
    released = real_bound.prepare_capture()
    assert released == len(b"gs") + raw_len
    assert backend._serialized_artifact_raw is None
    assert backend._serialized_artifact is None

    # Default freeze() outside _uncompressed_freeze still writes compressed _serialized_artifact.
    backend._serialized_artifact = initial_payload
    backend._serialized_artifact_raw = None
    selections.forwards[id(bound)] = (backend, graph, {})
    selections.freeze(bound)
    assert len(compress_calls) == 1
    assert backend._serialized_artifact_raw is None
    assert pickle.loads(real_decompress(backend._serialized_artifact))[1:] == ({}, {})
