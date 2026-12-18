"""Read-only gradient-window instrumentation for the joint detector's tests."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch


def accumulation(batch_index: int, schedule: str) -> int:
    """Continuous linear warmup with saturation, or an independent post-warmup window."""
    if batch_index < 0 or schedule not in ("warmup", "steady"):
        raise ValueError("Unknown accumulation schedule or negative index")
    if schedule == "steady":
        return 16
    return int(np.interp(batch_index, [0, 1545], [1, 16]).round())


def alignment(road: torch.Tensor, added: torch.Tensor) -> dict:
    """Compare sums of source gradients, never the average of microbatch cosines."""
    if road.shape != added.shape:
        raise ValueError("Unaligned probe coordinates")
    a, b = road.flatten().double(), added.flatten().double()
    na, nb = float(a.norm()), float(b.norm())
    if not (math.isfinite(na) and math.isfinite(nb)):
        return dict(status="nonfinite")
    if min(na, nb) == 0:
        return dict(status="zero", road=na, added=nb)
    dot = float(a.dot(b))
    return dict(status="ok", road=na, added=nb, cosine=dot / (na * nb), projection=dot / (na * na))


def retained(mixed: float, reference: float) -> float | None:
    """A vanished numerator is a loss of signal. A missing denominator is not a gain."""
    if not all(math.isfinite(x) and x >= 0 for x in (mixed, reference)):
        raise ValueError("Expected finite norms")
    return mixed / reference if reference else None


class GradientWindow:
    """Use the installed scaler and global clip on separate buffers. No optimizer or step."""

    def __init__(self, parameters, *, amp: bool, schedule: str, init_scale: float = 65536.0,
                 capture_unscaled: bool = False):
        accumulation(0, schedule)
        self.schedule = schedule
        self.amp = amp
        if not math.isfinite(init_scale) or init_scale < 1 or math.frexp(init_scale)[0] != 0.5 or init_scale > 65536:
            raise ValueError("Expected a power of two between 1 and 65536")
        self.scaler = torch.amp.GradScaler("cuda", init_scale=float(init_scale), enabled=amp)
        self.capture_unscaled = capture_unscaled
        self.unscaled = None
        if amp and not self.scaler.is_enabled():
            raise RuntimeError("CUDA gradient scaling unavailable")
        self.buffers = [torch.empty_like(p, requires_grad=False) for p in parameters]
        if not self.buffers or any(p.dtype != torch.float32 for p in self.buffers):
            raise ValueError("Expected FP32 parameter storage")
        # unscale_ only needs param_groups. Nothing in this holder can update the model.
        self.holder = SimpleNamespace(param_groups=[dict(params=self.buffers)])
        self.start = self.next_index = 0
        self.first_bad = None
        self.scale = self.scaler.get_scale()

    def add(self, index: int, gradients, finite: bool):
        if index != self.next_index:
            raise ValueError("Missing, repeated or out-of-order microbatch")
        self.unscaled = None
        with torch.no_grad():
            for p, g in zip(self.buffers, gradients, strict=True):
                if p.shape != g.shape or g.dtype != p.dtype or g.device != p.device:
                    raise ValueError("Gradient layout mismatch")
                if p.grad is None:
                    p.grad = g.detach().clone()
                else:
                    p.grad.add_(g)
        if not finite and self.first_bad is None:
            self.first_bad = index
        self.next_index += 1
        if self.next_index - self.start < accumulation(index, self.schedule):
            return None
        return self._finish()

    def _flat(self):
        return torch.cat([p.grad.reshape(-1) for p in self.buffers])

    def tail(self):
        pending = self.next_index - self.start
        return dict(start=self.start, pending=pending, scale=self.scale, first_bad=self.first_bad,
                    finite=bool(torch.isfinite(self._flat()).all()) if pending else None)

    def _finish(self):
        row = dict(start=self.start, end=self.next_index - 1, scale=self.scale, first_bad=self.first_bad)
        before = self._flat()
        self.scaler.unscale_(self.holder)
        unscaled = self._flat()
        finite = bool(torch.isfinite(unscaled).all())
        if finite:
            assert self.first_bad is None
            # Frozen scale is a power of two. Independently check unscale on the entire vector.
            assert torch.equal(unscaled, before / self.scale)
            if self.capture_unscaled:
                # _flat concatenates into fresh storage before the in-place clip.
                self.unscaled = unscaled
            norm = float(unscaled.double().norm())
            expected = min(1.0, 10.0 / (norm + 1e-6))
            actual = torch.nn.utils.clip_grad_norm_(self.buffers, 10.0, error_if_nonfinite=True)
            after = self._flat()
            post = float(after.double().norm())
            assert math.isclose(float(actual), norm, rel_tol=2e-5, abs_tol=1e-10)
            assert math.isclose(post, norm * expected, rel_tol=2e-5, abs_tol=1e-10)
            assert post <= 10.0002
            factor = float(torch.clamp(10.0 / (actual + 1e-6), max=1.0))
            assert torch.allclose(after, unscaled * factor, rtol=1e-6, atol=1e-37)
            row.update(status="ok", norm=norm, post_norm=post, factor=factor)
        else:
            assert self.amp, "Nonfinite FP32 gradients"
            row.update(status="overflow", stage="backward" if self.first_bad is not None else "accumulation")
        # update consumes the nonfinite flags populated by unscale_. No optimizer.step().
        self.scaler.update()
        new = self.scaler.get_scale()
        # Both schedules have fewer than 2000 complete windows per independent stream.
        assert new == (self.scale if finite else self.scale / 2) and new > 0
        row["next_scale"] = self.scale = new
        self.start = self.next_index
        self.first_bad = None
        for p in self.buffers:
            p.grad = None
        return row
