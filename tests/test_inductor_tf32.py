from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import sympy
import torch
from torch._inductor.heuristics.template.triton import MMTemplateConfigMixin
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V

from instantmimic.utils.network_precision import (
    configure_inductor_tf32,
    network_matmul_precision,
)


@pytest.mark.parametrize(
    ("device", "capability", "version"),
    [
        ("cpu", (12, 0), "2.15.0"),
        ("cuda:0", (8, 9), "2.15.0"),
        ("cuda:0", (12, 0), "2.16.0"),
    ],
)
def test_unsupported_runtime_keeps_upstream_heuristic(
    monkeypatch, caplog, device, capability, version
):
    from torch.compiler import config

    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    original = MMTemplateConfigMixin.get_extra_kwargs
    monkeypatch.setattr(MMTemplateConfigMixin, "get_extra_kwargs", original)
    monkeypatch.setattr(config, "cache_key_tag", "existing")

    with caplog.at_level("WARNING", logger="instantmimic.utils.network_precision"):
        configure_inductor_tf32(torch.device(device))
    assert MMTemplateConfigMixin.get_extra_kwargs is original
    assert config.cache_key_tag == "existing"
    # Only an unpinned PyTorch on CUDA is unexpected; the other cases are
    # outside the heuristic's scope by design.
    warned = [record.getMessage() for record in caplog.records]
    if device.startswith("cuda") and version != "2.15.0":
        assert len(warned) == 1 and f"found {version}" in warned[0]
    else:
        assert not warned


def test_runtime_enables_sm120_tf32_templates_and_changes_compiler_cache_key(
    monkeypatch,
):
    from torch.compiler import config

    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    original = MMTemplateConfigMixin.get_extra_kwargs
    monkeypatch.setattr(MMTemplateConfigMixin, "get_extra_kwargs", original)
    monkeypatch.setattr(config, "cache_key_tag", "existing")

    configure_inductor_tf32(device)
    patched = MMTemplateConfigMixin.get_extra_kwargs
    tag = config.cache_key_tag
    assert patched is not original
    assert tag.startswith("existing:") and tag != "existing:"
    configure_inductor_tf32(device)
    assert MMTemplateConfigMixin.get_extra_kwargs is patched
    assert config.cache_key_tag == tag

    inputs = Mock(spec=MMKernelInputs)
    inputs.device_type = "cuda"
    inputs.device.return_value = device
    inputs.dtype.return_value = torch.float32
    heuristic = object.__new__(MMTemplateConfigMixin)
    graph = SimpleNamespace(sizevars=SizeVarAllocator())
    with V.set_graph_handler(graph), network_matmul_precision():
        inputs.mnk_symbolic.return_value = (16, 16, 16)
        assert heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]
        assert heuristic.get_extra_kwargs(inputs, "addmm")["ALLOW_TF32"]
        assert not heuristic.get_extra_kwargs(inputs, "bmm")["ALLOW_TF32"]
        for shape in [
            (15, 16, 16),
            (16, 15, 16),
            (16, 16, 15),
            (16, sympy.Symbol("n", positive=True), 16),
        ]:
            inputs.mnk_symbolic.return_value = shape
            assert not heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]
        inputs.mnk_symbolic.return_value = (16, 16, 16)
        inputs.dtype.return_value = torch.bfloat16
        assert not heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]
        inputs.dtype.return_value = torch.float32
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
        assert not heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]
        inputs.mnk_symbolic.return_value = (16, 512, 512)
        assert heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
        inputs.mnk_symbolic.return_value = (16, 16, 16)
        torch.set_float32_matmul_precision("highest")
        assert not heuristic.get_extra_kwargs(inputs, "mm")["ALLOW_TF32"]
