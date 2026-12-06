"""Regression tests for the quantized linear input-dimension reconstruction
used by LoRA / LoKr adapters.

The previous formula ``input_dims *= 32 // bits`` truncated for bit widths
that do not evenly divide 32 (3, 5, 6). The correct order is multiplication
before division.
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

# Stub mlx so the layer modules can be imported without the native extension.
mlx = ModuleType("mlx")
mlx.core = ModuleType("mlx.core")
mlx.nn = ModuleType("mlx.nn")
mlx.nn.Module = object
mlx.nn.Linear = type("Linear", (), {})
mlx.nn.QuantizedLinear = type("QuantizedLinear", (), {})
sys.modules["mlx"] = mlx
sys.modules["mlx.core"] = mlx.core
sys.modules["mlx.nn"] = mlx.nn

from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear


class FakeQuantizedLinear:
    def __init__(self, output_dims: int, packed_input_dims: int, bits: int):
        self.weight = SimpleNamespace(shape=(output_dims, packed_input_dims))
        self.bits = bits


mlx.nn.QuantizedLinear = FakeQuantizedLinear


@pytest.mark.parametrize(
    "original,bits",
    [
        (3072, 3),
        (3072, 4),
        (3072, 5),
        (3072, 6),
        (3072, 8),
        (4096, 6),
    ],
)
def test_lora_from_linear_reconstructs_original_input_dims(original: int, bits: int):
    # Packed size that a real quantizer would store (assuming exact multiple).
    packed = (original * bits) // 32
    linear = FakeQuantizedLinear(output_dims=4096, packed_input_dims=packed, bits=bits)

    captured = {}

    def spy_init(self, input_dims, output_dims, r=16, scale=1.0, bias=False):
        captured["input_dims"] = input_dims
        captured["output_dims"] = output_dims
        self.linear = linear

    with patch.object(LoRALinear, "__init__", spy_init):
        result = LoRALinear.from_linear(linear)
        assert result.linear is linear

    assert captured["input_dims"] == original, (
        f"bits={bits} packed={packed}: got {captured['input_dims']} expected {original}"
    )
    assert captured["output_dims"] == 4096
