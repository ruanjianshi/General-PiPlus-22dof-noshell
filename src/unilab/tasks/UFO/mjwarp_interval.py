"""Drain a pending mjwarp tensor step before UFO's device interval pushes.

UFO writes its ``push_robots`` term as **two** bare device-tensor ops (root
linear and angular velocity deltas). ``MjwarpBackend.apply_interval_randomization``
treats bare device tensors as a live-input hazard and refuses while
``_host_cache_stale`` is set — and ``_after_tensor_step_host`` sets that flag
after *every* tensor step, because the mjwarp step is asynchronous. Nothing
between the step and the interval plan awaits the receipt, so the second push of
any run (``interval_range_s=[1.0, 3.0]``) always fails::

    RuntimeError: mjwarp device interval randomization requires the previous
    tensor step receipt to be awaited

The backend already owns the correct drain: ``_sync_host_cache()`` publishes the
pending tensor step, which is precisely what awaiting the receipt means here.
This module narrows the guard to "drain first, then write" for the bare
device-tensor path only; the wrapped-payload and host paths keep stock behaviour.

Scope note: this lives in the UFO task because the UFO interval plan is what
trips the guard. Remove it once ``unisim.backend.mjwarp`` awaits the receipt in
that branch itself.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_PATCH_ATTR = "__unilab_interval_await__"
_applied = False


def install_mjwarp_interval_drain() -> bool:
    """Make the mjwarp backend drain a pending step instead of rejecting the plan.

    Idempotent. Returns ``True`` when the shim is active, ``False`` when the
    backend is absent or its shape no longer matches — the caller then keeps the
    stock fail-closed behaviour rather than guessing.
    """
    global _applied
    if _applied:
        return True

    try:
        from unisim.backend.mjwarp.backend import MjwarpBackend
        from unisim.dr.interval import TensorIntervalPayload
    except Exception:  # optional backend / different unisim build
        return False

    original = MjwarpBackend.apply_interval_randomization
    if getattr(original, _PATCH_ATTR, False):
        _applied = True
        return True
    # Fail closed if the hook we depend on disappeared upstream.
    if not hasattr(MjwarpBackend, "_sync_host_cache"):
        return False

    def apply_interval_randomization(self, plan):  # type: ignore[no-untyped-def]
        if not plan.is_empty():
            ops = list(plan.iter_ops())
            wrapped = any(isinstance(op.payload, TensorIntervalPayload) for op in ops)
            device_payload = any(
                self._interval_value_is_device(op.payload)
                or self._interval_value_is_device(op.body_ids)
                for op in ops
            )
            if not wrapped and device_payload and getattr(self, "_host_cache_stale", False):
                # Publish the completed step first so the velocity write lands on
                # settled qvel rows instead of racing the in-flight step.
                self._sync_host_cache()
        return original(self, plan)

    setattr(apply_interval_randomization, _PATCH_ATTR, True)
    MjwarpBackend.apply_interval_randomization = apply_interval_randomization
    _applied = True
    logger.debug("installed mjwarp interval drain shim")
    return True


__all__ = ["install_mjwarp_interval_drain"]
