# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

from functools import lru_cache
from types import SimpleNamespace

import pytest
import torch

from kernel import d8_linear


@pytest.fixture
def builds(monkeypatch):
    # Keep mock loads separate from any real extension already used by CUDA tests.
    installed = lru_cache(maxsize=1)(d8_linear._load_installed.__wrapped__)
    monkeypatch.setattr(d8_linear, "_load_installed", installed)
    calls = []
    monkeypatch.setattr(d8_linear, "_load_jit", lambda: calls.append("jit"))
    return calls


def test_prebuilt_shared_by_both_paths(monkeypatch, builds):
    monkeypatch.setattr(d8_linear, "find_spec", lambda name: SimpleNamespace(origin=name + ".so"))
    monkeypatch.setattr(torch.ops, "load_library", builds.append)
    d8_linear.load_extension()
    d8_linear.load_extension(allow_jit=False)
    assert builds == ["_glvq_d8_cuda.so"]


def test_missing_extension_only_builds_on_request(monkeypatch, builds):
    monkeypatch.setattr(d8_linear, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="pip install"):
        d8_linear.load_extension(allow_jit=False)
    assert builds == []
    d8_linear.load_extension()
    assert builds == ["jit"]


def test_incompatible_binary_does_not_trigger_build(monkeypatch, builds):
    def fail(path):
        raise OSError("incompatible library")

    monkeypatch.setattr(d8_linear, "find_spec", lambda name: SimpleNamespace(origin=name + ".so"))
    monkeypatch.setattr(torch.ops, "load_library", fail)
    with pytest.raises(OSError, match="incompatible library"):
        d8_linear.load_extension()
    assert builds == []
