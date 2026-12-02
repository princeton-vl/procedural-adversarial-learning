"""Sequential Hilbert-ordered floor placement of the eight typed slots.

* the floor is an ``n x n`` grid, ``n = 2**order``, traversed in Hilbert order;
* for slot ``k`` we build the full set ``V_k`` of *valid* cells (containment,
  footprint separation, and the tau occlusion ledger against slots ``0..k-1``);
* the slot's own parameter ``t`` picks a cell of that set by the slot's ``rule``:

  - ``"rank"``: ``valid[min(int(t * |V_k|), |V_k| - 1)]`` -- a rank, not a coordinate;
  - ``"snap"``: ``d0 = min(int(t * C), C - 1)`` over all ``C`` cells in Hilbert order,
    then the valid cell nearest ``cells[d0]`` in squared floor-grid distance, ties to
    the smaller ``|d - d0|``, then to the smaller ``d``.  ``t`` is then a floor
    coordinate: a change in ``V_k`` moves the object only if it removes the cell the
    object stood on;

Placement is a strict prefix: each slot is attempted once, in order, and the first slot
with no valid cell stops placement.  ``status`` is ``"ok"`` if all slots placed, else
``"partial"`` (including an empty prefix, which renders the room shell alone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .camera import Camera
from .hilbert import grid_size, hilbert_order_cells
from .occlusion import MIN_RECT_AREA_PX2

__all__ = [
    "LayoutConfig",
    "PlacementResult",
    "SlotPlacement",
    "place_sequential",
    "rotated_footprint",
]

REJECT_REASONS = (
    "containment",
    "footprint_overlap",
    "unprojectable",
    "out_of_frame",
    "in_frame_fraction",
    "occlusion_tau",
)


@dataclass(frozen=True)
class LayoutConfig:
    #: Hilbert order; the floor grid is ``2**order`` x ``2**order`` cells.
    order: int = 4
    #: keep-out band along the walls, metres
    wall_margin: float = 0.15
    #: footprints are inflated by this much (metres, per side) before the overlap test
    footprint_clearance: float = 0.06


@dataclass
class SlotPlacement:
    slot: int
    class_name: str
    branch_key: str
    placed: bool
    yaw: float = 0.0
    cell: tuple[int, int] | None = None
    hilbert_d: int | None = None
    position: np.ndarray | None = None
    footprint: np.ndarray | None = None  # (4,) world x_min, y_min, x_max, y_max
    screen_rect: np.ndarray | None = None  # (4,) u_min, v_min, u_max, v_max
    valid_count: int = 0
    chosen_rank: int | None = None
    occlusion_burden: float = 0.0
    rejects: dict = field(default_factory=lambda: dict.fromkeys(REJECT_REASONS, 0))


@dataclass
class PlacementResult:
    status: str  # "ok" | "partial" (an empty prefix is "partial")
    slots: list[SlotPlacement]
    failed_slot: int | None = None
    diagnostics: dict = field(default_factory=dict)

def rotated_footprint(local_wd, yaw: float) -> np.ndarray:
    """Conservative axis-aligned footprint ``(w, d)`` of a yaw-rotated local box."""
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    lw, ld = float(local_wd[0]), float(local_wd[1])
    return np.array([c * lw + s * ld, s * lw + c * ld])


@dataclass
class _Ledger:
    """Placed-prefix arrays in ``PlacementResult.slots`` order; grown only by :meth:`commit`."""

    rects: np.ndarray  # (k, 4) screen AABB of each placed slot
    own: np.ndarray  # (k,)   its own screen-rect area, px^2
    foot: np.ndarray  # (k, 4) its world footprint
    burden: np.ndarray  # (k,)   its accumulated occlusion burden

    @classmethod
    def empty(cls) -> "_Ledger":
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros((0, 4)), np.zeros(0))

    def __len__(self) -> int:
        return len(self.rects)

    def commit(self, rect, own, foot, own_total, charge_other) -> None:
        """Add one placed slot; ``charge_other`` is added to the earlier slots' burdens
        (no depth ordering, so both objects of a pair are charged)."""
        if len(self):
            self.burden = self.burden + charge_other
        self.burden = np.append(self.burden, own_total)
        self.rects = np.vstack([self.rects, rect])
        self.own = np.append(self.own, own)
        self.foot = np.vstack([self.foot, foot])


# --- the six placement predicates -------------------------------------------------
# Each returns a boolean mask over all cells: True = the cell is still allowed.


def _contained(foot: np.ndarray, room_width: float, room_depth: float,
               margin: float) -> np.ndarray:
    """The footprint lies wholly inside the room, less the wall keep-out band."""
    return (
        (foot[:, 0] >= margin)
        & (foot[:, 1] >= margin)
        & (foot[:, 2] <= room_width - margin)
        & (foot[:, 3] <= room_depth - margin)
    )


def _free_of_placed(foot: np.ndarray, placed_foot: np.ndarray,
                    clearance: float) -> np.ndarray:
    """No overlap with an already-placed footprint, inflated by ``clearance`` per side."""
    if not len(placed_foot):
        return np.ones(len(foot), dtype=bool)
    infl = foot + np.array([-1.0, -1.0, 1.0, 1.0]) * clearance
    hit = (
        (infl[:, None, 0] < placed_foot[None, :, 2])
        & (placed_foot[None, :, 0] < infl[:, None, 2])
        & (infl[:, None, 1] < placed_foot[None, :, 3])
        & (placed_foot[None, :, 1] < infl[:, None, 3])
    ).any(axis=1)
    return ~hit


def _projectable(projok: np.ndarray, own: np.ndarray) -> np.ndarray:
    """The envelope projects in front of the camera as a non-degenerate rectangle."""
    return projok & (own >= MIN_RECT_AREA_PX2)


def _in_frame(camera: Camera, rects: np.ndarray) -> np.ndarray:
    """The whole conservative envelope rectangle is inside the image."""
    return camera.contains_rect(rects)


def _enough_in_frame(camera: Camera, rects: np.ndarray, min_frac: float) -> np.ndarray:
    """Test whether at least ``min_frac`` of each projected AABB lies inside the image."""
    hw, hh = 0.5 * camera.width, 0.5 * camera.height
    w = np.minimum(rects[:, 2], hw) - np.maximum(rects[:, 0], -hw)
    h = np.minimum(rects[:, 3], hh) - np.maximum(rects[:, 1], -hh)
    inter = np.where((w <= 0.0) | (h <= 0.0), 0.0, w * h)
    area = np.maximum(rects[:, 2] - rects[:, 0], 0.0) * np.maximum(
        rects[:, 3] - rects[:, 1], 0.0
    )
    return inter >= min_frac * area


class _Occlusion(NamedTuple):
    ok: np.ndarray  # (C,) cells whose ledger stays strictly below tau
    own_total: np.ndarray  # (C,) charge against the candidate itself
    charge_other: np.ndarray  # (C, k) charge against each already-placed slot


def _within_tau(rects: np.ndarray, own: np.ndarray, ledger: _Ledger, tau: float,
                ncell: int) -> _Occlusion:
    """The occlusion ledger: every affected burden stays strictly below ``tau``.

    Returns the charges as well as the mask, for :meth:`_Ledger.commit`.
    """
    own_total = np.zeros(ncell)
    ok = np.ones(ncell, dtype=bool)
    charge_other = np.zeros((ncell, len(ledger)))
    if len(ledger):
        w = np.minimum(rects[:, None, 2], ledger.rects[None, :, 2]) - np.maximum(
            rects[:, None, 0], ledger.rects[None, :, 0]
        )
        h = np.minimum(rects[:, None, 3], ledger.rects[None, :, 3]) - np.maximum(
            rects[:, None, 1], ledger.rects[None, :, 1]
        )
        inter = np.clip(w, 0.0, None) * np.clip(h, 0.0, None)
        own_total = (inter / np.clip(own, MIN_RECT_AREA_PX2, None)[:, None]).sum(axis=1)
        charge_other = inter / np.clip(ledger.own, MIN_RECT_AREA_PX2, None)[None, :]
        # A zero charge never trips the ledger, so `tau = 0` means "no overlap at all".
        ok = (
            (charge_other <= 0.0) | ((ledger.burden[None, :] + charge_other) < tau)
        ).all(axis=1)
    ok = ok & ((own_total <= 0.0) | (own_total < tau))
    return _Occlusion(ok, own_total, charge_other)


def _reject(sp: SlotPlacement, reason: str, alive: np.ndarray,
            keep: np.ndarray) -> np.ndarray:
    """Apply one predicate, charging cells it newly rejects to ``reason``."""
    sp.rejects[reason] = int((alive & ~keep).sum())
    return alive & keep


def place_sequential(
    room_width: float,
    room_depth: float,
    camera: Camera,
    slots: list[dict],
    *,
    tau: float,
    config: LayoutConfig | None = None,
) -> PlacementResult:
    """Place the given slots in order.

    Each entry of ``slots`` has keys ``slot``, ``class_name``, ``branch_key``,
    ``local_dims`` (local ``(w, d, h)`` envelope standing on ``z = 0``), ``yaw``, ``t`` in
    ``[0, 1]``, and optional ``rule`` (``"rank"`` default, or ``"snap"``), ``in_frame``
    (whole envelope inside the image) and ``min_in_frame`` (minimum in-image fraction).
    """
    if tau < 0.0:
        raise ValueError(f"tau must be >= 0, got {tau}")
    cfg = config or LayoutConfig()
    n = grid_size(cfg.order)
    cells = hilbert_order_cells(cfg.order)
    ncell = n * n
    cw, cd = room_width / n, room_depth / n
    centers = np.stack([(cells[:, 0] + 0.5) * cw, (cells[:, 1] + 0.5) * cd], axis=1)

    ledger = _Ledger.empty()
    out: list[SlotPlacement] = []

    for spec in slots:
        dims = np.asarray(spec["local_dims"], dtype=np.float64)
        yaw = float(spec["yaw"])
        half = rotated_footprint(dims, yaw) * 0.5
        sp = SlotPlacement(
            slot=int(spec["slot"]),
            class_name=str(spec["class_name"]),
            branch_key=str(spec["branch_key"]),
            placed=False,
            yaw=yaw,
        )

        # the valid-cell set, narrowed one predicate at a time ------------------
        alive = np.ones(ncell, dtype=bool)
        foot = np.concatenate([centers - half, centers + half], axis=1)  # (C, 4)
        alive = _reject(sp, "containment", alive,
                        _contained(foot, room_width, room_depth, cfg.wall_margin))
        alive = _reject(sp, "footprint_overlap", alive,
                        _free_of_placed(foot, ledger.foot, cfg.footprint_clearance))

        rects, projok = _screen_rects(foot, float(dims[2]), camera)
        own = np.clip((rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1]), 0.0, None)
        alive = _reject(sp, "unprojectable", alive, _projectable(projok, own))
        if bool(spec.get("in_frame", False)):
            alive = _reject(sp, "out_of_frame", alive, _in_frame(camera, rects))
        min_frac = float(spec.get("min_in_frame", 0.0))
        if min_frac > 0.0:
            alive = _reject(sp, "in_frame_fraction", alive,
                            _enough_in_frame(camera, rects, min_frac))
        occ = _within_tau(rects, own, ledger, tau, ncell)
        alive = _reject(sp, "occlusion_tau", alive, occ.ok)

        valid = np.flatnonzero(alive)  # already in Hilbert order
        sp.valid_count = int(len(valid))
        if sp.valid_count == 0:
            out.append(sp)
            return PlacementResult(
                status="partial",
                slots=out,
                failed_slot=sp.slot,
                diagnostics={
                    "reason": "slot has an empty valid-cell set",
                    "failed_class": sp.class_name,
                    "failed_branch": sp.branch_key,
                    "failed_local_dims": dims.tolist(),
                    "rejects": dict(sp.rejects),
                    "cells_total": ncell,
                    "tau": tau,
                    "n_placed_before_failure": len(ledger),
                    "n_not_attempted": len(slots) - len(out),
                },
            )

        d = _pick(valid, float(spec["t"]), str(spec.get("rule", "rank")), cells)
        rank = int(np.searchsorted(valid, d))

        # commit -------------------------------------------------------------
        ledger.commit(rects[d], own[d], foot[d], occ.own_total[d], occ.charge_other[d])
        for j, s_prev in enumerate(out):
            s_prev.occlusion_burden = float(ledger.burden[j])

        sp.placed = True
        sp.cell = (int(cells[d, 0]), int(cells[d, 1]))
        sp.hilbert_d = d
        sp.position = np.array([centers[d, 0], centers[d, 1], 0.0])
        sp.footprint = foot[d].copy()
        sp.screen_rect = rects[d].copy()
        sp.chosen_rank = rank
        sp.occlusion_burden = float(occ.own_total[d])
        out.append(sp)

    return PlacementResult(
        status="ok",
        slots=out,
        diagnostics={
            "tau": tau,
            "max_burden": float(ledger.burden.max()) if len(ledger) else 0.0,
            "cells_total": ncell,
        },
    )


def _pick(valid: np.ndarray, t: float, rule: str, cells: np.ndarray) -> int:
    """The cell index ``rule`` picks from the non-empty, Hilbert-ordered ``valid``."""
    if rule == "rank":
        return int(valid[min(int(t * len(valid)), len(valid) - 1)])
    if rule == "snap":
        ncell = len(cells)
        d0 = min(int(t * ncell), ncell - 1)
        g = cells[valid].astype(np.int64) - cells[d0]
        # lexicographic (squared distance, |d - d0|); argmin then takes the smaller d
        key = (g * g).sum(axis=1) * (ncell + 1) + np.abs(valid - d0)
        return int(valid[np.argmin(key)])
    raise ValueError(f"unknown placement rule {rule!r}")


def _screen_rects(foot: np.ndarray, height: float, camera: Camera):
    """Screen AABBs for ``(C, 4)`` world footprints extruded to ``height``.

    Returns ``(rects (C, 4), ok (C,))``; ``ok`` is False when any of the eight
    envelope corners is at or behind the camera plane.
    """
    c = len(foot)
    xs = foot[:, [0, 2]]
    ys = foot[:, [1, 3]]
    zs = np.array([0.0, height])
    corners = np.empty((c, 8, 3))
    k = 0
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                corners[:, k, 0] = xs[:, ix]
                corners[:, k, 1] = ys[:, iy]
                corners[:, k, 2] = zs[iz]
                k += 1
    uv, z = camera.project(corners.reshape(-1, 3))
    uv = uv.reshape(c, 8, 2)
    z = z.reshape(c, 8)
    ok = (z > 1e-6).all(axis=1)
    rects = np.concatenate([uv.min(axis=1), uv.max(axis=1)], axis=1)
    return rects, ok
