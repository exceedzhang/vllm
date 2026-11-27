# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

from vllm.triton_utils import tl, triton


@functools.cache
def _capability() -> tuple[int, int] | None:
    """The compute capability of device 0, or None without a GPU."""
    from vllm.platforms import current_platform

    capability = current_platform.get_device_capability()
    return None if capability is None else (capability.major, capability.minor)


@functools.cache
def use_sm100_kernels() -> bool:
    """Whether to run the Blackwell kernels (tml_fa4, tcgen05 attention,
    TRT-LLM-gen expert GEMMs, e2m1 conversions). Hopper uses Humming experts;
    SM12x uses Triton experts and does not support tcgen05."""
    from vllm.platforms import current_platform

    return current_platform.is_device_capability_family(100)


@functools.cache
def use_small_smem() -> bool:
    """Whether the device has the ~99 KiB per-block shared memory limit of Ada
    and SM12x rather than the 227 KiB of Hopper and SM100."""
    capability = _capability()
    return capability is not None and (capability[0] < 9 or capability[0] == 12)


@functools.cache
def use_pdl() -> bool:
    """Whether programmatic dependent launch (grid dependency control) runs.
    The PTX it emits is Hopper and newer."""
    capability = _capability()
    return capability is not None and capability[0] >= 9


@functools.cache
def use_native_conv() -> bool:
    """Whether the fused conv/mix kernels run. They share the Hopper threshold
    with PDL, because `ptxas` rejects both kinds of PTX below `sm_90`."""
    return use_pdl()


@functools.cache
def use_fa3() -> bool:
    """Whether the FlashAttention 3 kernels run. They are Hopper only."""
    return _capability() == (9, 0)


@functools.cache
def use_fp8_kv() -> bool:
    """Whether the low-precision KV cache paths are enabled. They are
    validated on Ada and SM12x."""
    capability = _capability()
    return capability is not None and (
        capability[0] == 12 or (capability[0] == 8 and capability[1] >= 9)
    )


# A kernel can only read a global that is a constexpr, so the flag is frozen at
# import. Kernels reach it through the helpers below rather than directly.
HAS_PDL = tl.constexpr(use_pdl())


@triton.jit
def gdc_wait():
    """Wait for the producer kernel's tail; a no-op without PDL."""
    if HAS_PDL:
        tl.extra.cuda.gdc_wait()


@triton.jit
def gdc_launch_dependents():
    """Allow the next kernel to launch early; a no-op without PDL."""
    if HAS_PDL:
        tl.extra.cuda.gdc_launch_dependents()