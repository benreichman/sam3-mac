"""The actual monkey-patches. Public API lives in `sam3_mac/__init__.py`.

Each patch is in its own function with a docstring explaining the upstream
problem it works around. All patches are idempotent — repeated calls to
``install()`` are a no-op after the first.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Optional

log = logging.getLogger(__name__)

VALID_DEVICES = ("cuda", "mps", "cpu")

_STATE = {
    "installed": False,
    "target_device": None,
}


def install(device: Optional[str] = None, verbose: bool = False) -> str:
    """Patch SAM 3 to run on macOS (or CPU). Call before ``import sam3``.

    Args:
        device: ``"mps"``, ``"cpu"``, or ``"cuda"``. If ``None``, picks the best
            available: cuda > mps > cpu. On a CUDA host this is a no-op.
        verbose: log each patch as it's applied.

    Returns:
        The device that was set up.
    """
    import torch

    if _STATE["installed"]:
        return _STATE["target_device"]  # type: ignore[return-value]

    if device is None:
        device = _auto_device(torch)
    device = device.lower()
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")
    device = _resolve_or_fallback(device, torch)

    _STATE["target_device"] = device
    _STATE["installed"] = True

    if device == "cuda":
        if verbose:
            log.info("sam3_mac: cuda host, no patches needed")
        return device

    if verbose:
        log.info("sam3_mac: patching SAM 3 for device=%s", device)

    # Order matters: triton stub must be in sys.modules BEFORE sam3 is imported,
    # because importing sam3 triggers the transitive `import triton` we're
    # trying to avoid.
    _stub_sam3_edt(verbose)
    _remap_cuda_calls_to(device, torch, verbose)
    # The next three import sam3 internals, so triton must already be stubbed.
    _patch_addmm_act_unfused(verbose)
    _patch_set_image_numpy_bug(verbose)
    _patch_set_text_prompt_squeeze_masks(verbose)
    _ensure_mps_op_fallback(verbose)

    return device


def get_device() -> Optional[str]:
    """The device that ``install()`` set up, or None if not installed yet."""
    return _STATE["target_device"]  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# device resolution
# --------------------------------------------------------------------------- #

def _auto_device(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_or_fallback(device: str, torch) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("cuda requested but unavailable; falling back to cpu")
        return "cpu"
    if device == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        log.warning("mps requested but unavailable; falling back to cpu")
        return "cpu"
    return device


# --------------------------------------------------------------------------- #
# Patch 1: triton stub
# --------------------------------------------------------------------------- #

def _stub_sam3_edt(verbose: bool) -> None:
    """Stub ``sam3.model.edt`` so ``import sam3`` doesn't pull in triton.

    SAM 3's model_builder transitively imports tracker code via
    ``sam3.model.edt`` → ``import triton``. Triton has no Mac wheels, but the
    image-only inference path never touches the tracker. We register a fake
    ``sam3.model.edt`` in ``sys.modules`` so Python's import system treats it
    as already-loaded and skips the real file.
    """
    if "sam3.model.edt" in sys.modules:
        return

    def _unreachable(*_a, **_kw):
        raise RuntimeError(
            "sam3.model.edt.edt_triton was called, but it's stubbed by sam3-mac. "
            "This means a video / tracker code path was triggered — those aren't "
            "supported on non-CUDA hosts. Use the image predictor only."
        )

    edt = types.ModuleType("sam3.model.edt")
    edt.edt_triton = _unreachable
    sys.modules["sam3.model.edt"] = edt
    if verbose:
        log.info("patched: stubbed sam3.model.edt to avoid `import triton`")


# --------------------------------------------------------------------------- #
# Patch 2: redirect hardcoded "cuda" device usage
# --------------------------------------------------------------------------- #

def _remap_cuda_calls_to(target: str, torch, verbose: bool) -> None:
    """Redirect SAM 3's hardcoded ``cuda`` device usage to ``target``.

    SAM 3 calls ``.cuda()`` and ``torch.zeros(..., device="cuda")`` in roughly
    20 places (``position_encoding``, ``vl_combiner``, ``io_utils``, etc.)
    instead of threading the model device through. On non-CUDA hosts these
    raise ``AssertionError: Torch not compiled with CUDA enabled``. This patch
    is process-global; sam3-mac is meant for processes that run SAM 3
    exclusively.
    """

    def _remap(device):
        if device is None:
            return device
        s = str(device)
        if s == "cuda" or s.startswith("cuda:"):
            return target
        return device

    # Tensor.cuda() → Tensor.to(target)
    def _tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        return self.to(target, non_blocking=non_blocking, memory_format=memory_format)
    torch.Tensor.cuda = _tensor_cuda  # type: ignore[assignment]

    # nn.Module.cuda() → nn.Module.to(target)
    def _module_cuda(self, device=None):
        return self.to(target)
    torch.nn.Module.cuda = _module_cuda  # type: ignore[assignment]

    # Tensor.pin_memory() is a CUDA-only host-pinning hint. On Apple Silicon
    # it sometimes routes through MPS, colliding with a subsequent .to("cpu").
    def _pin_noop(self, *args, **kwargs):
        return self
    torch.Tensor.pin_memory = _pin_noop  # type: ignore[assignment]

    # Tensor-creation functions that accept a device= kwarg.
    creation_fns = (
        "zeros", "ones", "empty", "full",
        "zeros_like", "ones_like", "empty_like", "full_like",
        "tensor", "as_tensor",
        "randn", "rand", "randint",
        "arange", "linspace",
        "eye",
    )
    for fn_name in creation_fns:
        fn = getattr(torch, fn_name, None)
        if fn is None:
            continue

        def _make_wrapper(orig, name):
            def _wrapped(*args, **kwargs):
                if "device" in kwargs:
                    kwargs["device"] = _remap(kwargs["device"])
                return orig(*args, **kwargs)
            _wrapped.__name__ = name
            return _wrapped

        setattr(torch, fn_name, _make_wrapper(fn, fn_name))

    if verbose:
        log.info("patched: torch.*.cuda / device='cuda' → %s", target)


# --------------------------------------------------------------------------- #
# Patch 3: replace fused matmul+GELU (which hardcodes bf16) with an unfused op
# --------------------------------------------------------------------------- #

def _patch_addmm_act_unfused(verbose: bool) -> None:
    """Replace ``sam3.perflib.fused.addmm_act`` with an unfused implementation.

    The original unconditionally casts inputs to bf16 for a fused CUDA op
    (``torch.ops.aten._addmm_activation``). On MPS this op isn't implemented;
    on CPU the bf16 inputs clash with float32 weights downstream
    (``mat1 and mat2 must have the same dtype``). We swap in a plain
    ``linear() + activation()`` that preserves the caller's dtype.

    We patch both the source module AND every module that already did
    ``from sam3.perflib.fused import addmm_act`` — that ``from ... import``
    pattern copies a reference at import time, so updating the source alone
    leaves consumers calling the original.
    """
    import torch
    from sam3.perflib import fused

    def _unfused(activation, linear, mat1):
        y = linear(mat1)
        if activation in (torch.nn.functional.gelu, torch.nn.GELU):
            return torch.nn.functional.gelu(y)
        if activation in (torch.nn.functional.relu, torch.nn.ReLU):
            return torch.nn.functional.relu(y)
        raise ValueError(f"Unexpected activation {activation!r}")

    fused.addmm_act = _unfused
    for mod in list(sys.modules.values()):
        if mod is None or mod is fused:
            continue
        if getattr(mod, "addmm_act", None) is not None:
            mod.addmm_act = _unfused

    if verbose:
        log.info("patched: sam3.perflib.fused.addmm_act → unfused dtype-preserving")


# --------------------------------------------------------------------------- #
# Patch 4: numpy shape bug in Sam3Processor.set_image
# --------------------------------------------------------------------------- #

def _patch_set_image_numpy_bug(verbose: bool) -> None:
    """Fix ``Sam3Processor.set_image`` for numpy inputs (upstream bug).

    Upstream reads ``height, width = image.shape[-2:]`` for ``ndarray``, which
    assumes channels-first ``(C, H, W)``. But ``np.array(pil_image)`` produces
    channels-last ``(H, W, C)``, so ``width`` ends up as 3 and every predicted
    x-coordinate comes back scaled by 3. We coerce ndarray → PIL before the
    original runs, since the PIL branch uses ``image.size`` and is correct.

    Filed upstream — fix is one line in ``sam3_image_processor.py``.
    """
    import numpy as np
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor

    if getattr(Sam3Processor.set_image, "_sam3_mac_patched", False):
        return

    _orig = Sam3Processor.set_image

    def _patched(self, image, state=None):
        if (
            isinstance(image, np.ndarray)
            and image.ndim == 3
            and image.shape[-1] in (3, 4)
        ):
            image = Image.fromarray(image[..., :3])
        return _orig(self, image, state)

    _patched._sam3_mac_patched = True  # type: ignore[attr-defined]
    Sam3Processor.set_image = _patched  # type: ignore[assignment]

    if verbose:
        log.info("patched: Sam3Processor.set_image numpy shape bug")


# --------------------------------------------------------------------------- #
# Patch 5: squeeze the redundant channel dim out of returned masks
# --------------------------------------------------------------------------- #

def _patch_set_text_prompt_squeeze_masks(verbose: bool) -> None:
    """Squeeze the extra channel dim out of returned masks.

    SAM 3's ``_forward_grounding`` does
    ``out_masks = interpolate(out_masks.unsqueeze(1), ...).sigmoid()`` which
    leaves ``state["masks"]`` and ``state["masks_logits"]`` shaped
    ``(N, 1, H, W)``. Consumers iterating ``masks[i]`` get ``(1, H, W)``,
    which fails most shape checks downstream. We collapse the singleton dim.
    """
    from sam3.model.sam3_image_processor import Sam3Processor

    if getattr(Sam3Processor.set_text_prompt, "_sam3_mac_patched", False):
        return

    _orig = Sam3Processor.set_text_prompt

    def _patched(self, prompt, state):
        result = _orig(self, prompt, state)
        for key in ("masks", "masks_logits"):
            t = result.get(key) if isinstance(result, dict) else None
            if t is not None and t.ndim == 4 and t.shape[1] == 1:
                result[key] = t.squeeze(1)
        return result

    _patched._sam3_mac_patched = True  # type: ignore[attr-defined]
    Sam3Processor.set_text_prompt = _patched  # type: ignore[assignment]

    if verbose:
        log.info("patched: Sam3Processor.set_text_prompt mask shape (N,1,H,W) → (N,H,W)")


# --------------------------------------------------------------------------- #
# Patch 6: enable MPS → CPU fallback for ops not yet implemented on MPS
# --------------------------------------------------------------------------- #

def _ensure_mps_op_fallback(verbose: bool) -> None:
    """Enable ``PYTORCH_ENABLE_MPS_FALLBACK=1`` if not already set.

    A handful of ops SAM 3 uses (``aten::_assert_async``, etc.) aren't
    implemented on MPS yet. Letting torch fall back to CPU for those specific
    ops keeps the rest of the model on the GPU. Has no effect on CPU-only runs.
    """
    import os
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if verbose:
        log.info("patched: PYTORCH_ENABLE_MPS_FALLBACK=1 (if unset)")


# --------------------------------------------------------------------------- #
# Convenience: build & prep a SAM 3 model end-to-end
# --------------------------------------------------------------------------- #

def build_image_model(confidence_threshold: float = 0.5):
    """Convenience wrapper: build SAM 3 image model + processor on the device
    set up by ``install()``. Returns ``(model, processor)``.

    Equivalent to:

        model = sam3.build_sam3_image_model(device=builder_device)
        model = model.float().to(device)
        processor = Sam3Processor(model, device=device, confidence_threshold=...)

    The float32 cast is required: SAM 3's checkpoint mixes bf16 / float32
    parameters which only CUDA autocast hides — off-CUDA you must unify.
    """
    if not _STATE["installed"]:
        raise RuntimeError("Call sam3_mac.install() before build_image_model().")

    device = _STATE["target_device"]
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    # Pass device="cuda" so model_builder's internal `model.cuda()` runs; our
    # remap then routes it to the real target device. Passing "mps" / "cpu"
    # directly is a no-op in _setup_device_and_mode.
    builder_device = "cuda" if device != "cpu" else "cpu"
    model = build_sam3_image_model(device=builder_device)
    model = model.float().to(device)
    processor = Sam3Processor(
        model, device=device, confidence_threshold=confidence_threshold
    )
    return model, processor
