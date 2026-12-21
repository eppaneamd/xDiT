"""Which kernel the FLUX.3 LayerNorm-modulate-FP8 calls launch: the 3,072-wide one only at that width and in the
layout of its bitwise tests (16-byte aligned pointers, row strides a multiple of 16), else the general one."""

import pytest
import torch

from xfuser.model_executor.layers import fp8_per_token_ln_modulate as ln_modulate


class _Kernel:
    """A kernel that records its launches, by name."""

    def __init__(self, name, launched):
        self.name, self.launched = name, launched

    def __getitem__(self, grid):
        return lambda *args, **meta: self.launched.append(self.name)


@pytest.fixture
def launched(monkeypatch):
    launched = []
    for name in ("_ln_modulate_fp8_kernel", "_ln_modulate_fp8_kernel_3072"):
        monkeypatch.setattr(ln_modulate, name, _Kernel(name, launched), raising=False)
    return launched


def _rows(n, k, offset=0, stride=None):
    """[1, n, k] bf16 rows whose first element is ``offset`` elements into their storage, ``stride`` apart."""
    stride = stride or k
    return torch.zeros(n * stride + offset, dtype=torch.bfloat16)[offset:].as_strided(
        (1, n, k), (n * stride, stride, 1)
    )


def _row(k, offset=0):
    return torch.zeros(k + offset, dtype=torch.bfloat16)[offset:]


SPECIALIZED, GENERAL = "_ln_modulate_fp8_kernel_3072", "_ln_modulate_fp8_kernel"


@pytest.mark.parametrize(
    ("k", "x_offset", "x_stride", "shift_offset", "kernel"),
    [
        (3072, 0, None, 0, SPECIALIZED),
        (4096, 0, None, 0, GENERAL),
        (2048, 0, None, 0, GENERAL),
        (3072, 1, None, 0, GENERAL),  # rows 2 bytes off 16-byte alignment
        (3072, 0, 3080, 0, GENERAL),  # rows 3,080 elements apart, a multiple of 8 but not of 16
        (3072, 0, None, 4, GENERAL),  # the shift row 8 bytes off
    ],
)
def test_a_call_takes_the_3072_wide_kernel_only_at_its_width_and_layout(
    launched, k, x_offset, x_stride, shift_offset, kernel
):
    x, shift, scale = _rows(5, k, x_offset, x_stride), _row(k, shift_offset), _row(k)
    text = (_rows(2, k), _row(k), _row(k))

    codes, scales = ln_modulate.ln_modulate_fp8(x, shift, scale, text, eps=1e-6)

    assert launched == [kernel]
    assert codes.shape == (7, k) and scales.shape == (7, 1)


@pytest.mark.parametrize(("attn_offset", "kernel"), [(0, SPECIALIZED), (8, SPECIALIZED), (3, GENERAL)])
def test_a_residual_call_takes_the_3072_wide_kernel_only_in_its_layout(launched, attn_offset, kernel):
    k = 3072
    h, h_text, ff = _rows(5, k), _rows(2, k), _rows(7, k)
    attn = _rows(7, k, attn_offset)
    text = (h_text, _row(k), _row(k), _row(k))

    ln_modulate.residual_ln_modulate_fp8(h, attn, ff, _row(k), _row(k), _row(k), text, eps=1e-6)

    assert launched == [kernel]
