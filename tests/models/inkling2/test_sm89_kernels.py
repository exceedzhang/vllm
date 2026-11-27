# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portability checks for the Inkling2 kernels that run below Hopper.

Ada has the same ~99 KiB per-block shared memory limit as SM12x, so the
router GEMM must pick a tiling that fits it. These tests run on any CUDA
device, so the tiling stays covered by CI on Hopper as well.
"""

import pytest
import torch

from vllm.models.inkling2.nvidia.ops import use_sm100_kernels, use_small_smem
from vllm.models.inkling2.nvidia.ops.linear import k_group_partials

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# 1100 rows is the batch size that used to exceed Ada's shared memory limit,
# and it takes the non-TMA path (TMA_MIN_TOKENS is higher).
TOKENS = (5, 1100, 2048)


@pytest.mark.parametrize("tokens", TOKENS)
def test_router_gemm_fits_the_device(tokens: int) -> None:
    """The gate GEMM reduces over hidden in groups and sums them in order."""
    torch.manual_seed(0)
    hidden, experts = 2304, 128
    x = torch.randn(tokens, hidden, device="cuda").bfloat16()
    weight = torch.randn(experts, hidden, device="cuda").bfloat16()

    partials = k_group_partials(x, weight)
    out = partials.sum(0) if partials.shape[0] > 1 else partials[0]

    reference = x.float() @ weight.float().T
    scale = reference.abs().max().item()
    torch.testing.assert_close(out.float(), reference, atol=1e-2 * scale, rtol=1e-2)


def test_small_smem_matches_the_device() -> None:
    """Ada and SM12x share the 99 KiB limit; Hopper and SM100 do not."""
    major = torch.cuda.get_device_capability()[0]
    assert use_small_smem() == (major < 9 or major == 12)
    assert not (use_small_smem() and use_sm100_kernels())