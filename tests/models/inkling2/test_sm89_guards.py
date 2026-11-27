# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guards that keep Inkling2 importable and launchable below Hopper.

The model's kernels are written for Hopper and newer. Three constructs are
capability- or build-specific rather than portable, and all used to be emitted
unconditionally: resolving the Blackwell gluon dialect (which needs Triton 3.9),
programmatic dependent launch (grid dependency control, whose PTX `ptxas`
rejects below `sm_90`), and the fused conv/mix kernels. These tests pin the
guards so the package imports on Ada while the SM90+ paths stay identical.
"""

import re
from pathlib import Path

import torch

import vllm.models.inkling2
from vllm.models.inkling2.quant_config import Inkling2QuantConfig

OPS_DIR = Path(vllm.models.inkling2.__file__).parent / "nvidia" / "ops"


def _ops_sources() -> dict[str, str]:
    return {path.name: path.read_text() for path in OPS_DIR.glob("*.py")}


def test_min_capability_allows_ada() -> None:
    """Ada (SM89) runs the Triton Humming experts, so the gate must be Ada."""
    assert Inkling2QuantConfig.get_min_capability() == 89


def test_gluon_dialect_is_resolved_conditionally() -> None:
    source = (OPS_DIR / "attention.py").read_text()
    assert not re.search(r"^_bw = gl\.nvidia\.blackwell$", source, re.MULTILINE)
    assert "_bw = gl.nvidia.blackwell if _HAS_GLUON else None" in source
    assert "_gluon_jit = gluon.jit if _HAS_GLUON else (lambda fn: fn)" in source
    # Triton 3.8 exposes a `gluon.jit` that raises when it is applied, so every
    # use must go through the guarded alias.
    assert "@gluon.jit" not in source


def test_pdl_helpers_are_defined() -> None:
    """The ops package owns the only gated PDL primitives."""
    from vllm.models.inkling2.nvidia.ops import gdc_launch_dependents, gdc_wait

    assert callable(gdc_wait) and callable(gdc_launch_dependents)
    source = (OPS_DIR / "__init__.py").read_text()
    assert "HAS_PDL = tl.constexpr(use_pdl())" in source
    assert source.count("if HAS_PDL:") == 2


FORBIDDEN_PDL_TOKENS = (
    "tl.extra.cuda.gdc_wait(",
    "tl.extra.cuda.gdc_launch_dependents(",
    "launch_pdl=True",
    "launch_with_pdl=True",
)


def test_pdl_is_not_reached_directly_by_kernels() -> None:
    """Kernels must call the helpers so a sub-Hopper build emits no PDL PTX."""
    sources = {
        name: src for name, src in _ops_sources().items() if name != "__init__.py"
    }
    assert len(sources) > 5
    offenders = [
        f"{name}: {token}"
        for name, source in sources.items()
        for token in FORBIDDEN_PDL_TOKENS
        if token in source
    ]
    assert not offenders, offenders


def test_capability_helpers_agree_with_the_device() -> None:
    """One helper per hardware feature, all derived from the same capability."""
    from vllm.models.inkling2.nvidia.ops import (
        HAS_PDL,
        use_fa3,
        use_fp8_kv,
        use_native_conv,
        use_pdl,
    )

    sources = (OPS_DIR / "__init__.py").read_text()
    reads = re.findall(r"current_platform\.get_device_capability\(\)", sources)
    assert len(reads) == 1, "capability must be read in `_capability` only"

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        assert use_pdl() == (major >= 9)
        assert use_native_conv() == (major >= 9)
        assert use_fa3() == ((major, minor) == (9, 0))
        assert use_fp8_kv() == (major == 12 or (major == 8 and minor >= 9))
    else:
        assert not (use_pdl() or use_fa3() or use_fp8_kv() or use_native_conv())
    assert bool(HAS_PDL.value) == use_pdl()