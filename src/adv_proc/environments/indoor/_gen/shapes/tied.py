"""The tied map: ``(style, shape 1, shape 2) -> one chair, table or desk``.

``style`` picks the discrete form: consecutive intervals of ``[0, 1]`` with Infinigen's
probabilities; otherwise it only selects the square base's leg-diameter range.

``(u1, u2)`` set every measurement.  Measurement ``k`` of the class's tied order (``D``
measurements) takes the angle ``theta_k = pi k / D`` and::

    s_k = cos(theta_k) (u1 - 1/2) + sin(theta_k) (u2 - 1/2)
    p_k = G_k(s_k)            G_k the exact CDF of s_k under uniform u (a trapezoid)
    x_k = F_k^-1(p_k)         F_k Infinigen's own law for the measurement

``p_k`` is uniform, so every ``x_k`` has Infinigen's marginal; neighbours in the order
are correlated, ``corr(s_j, s_k) = cos(theta_j - theta_k)``.  Laws: ``"u"`` uniform,
``"sq"`` uniform squared, ``"dip"`` zero half the time else uniform on ``[0, hi]``, and
``(mu, sd)`` a ``clip_gaussian``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .bands import clip_gaussian_quantile, regions, unit

__all__ = [
    "TiedModel",
    "trap_cdf",
    "quantile_law",
    "CHAIR",
    "TABLE",
    "DESK",
    "CHAIR_FORMS",
    "TABLE_FORMS",
]

def trap_cdf(s: float, a: float, b: float) -> float:
    """CDF of ``a U1 + b U2`` at ``s``, ``U1, U2 ~ Uniform[-1/2, 1/2]`` independent."""
    a = abs(a)
    b = abs(b)
    if b > a:
        a, b = b, a
    t = s + 0.5 * (a + b)
    if t <= 0:
        return 0.0
    if t >= a + b:
        return 1.0
    if b < 1e-12 * a:
        return t / a
    if t <= b:
        return t * t / (2 * a * b)
    if t <= a:
        return (2 * t - b) / (2 * a)
    r = a + b - t
    return 1 - r * r / (2 * a * b)


def quantile_law(law, p: float, lo: float, hi: float) -> float:
    """Infinigen's quantile of ``law`` on ``[lo, hi]``: the smallest ``x`` with ``F(x) >= p``."""
    if law == "u":
        return lo + p * (hi - lo)
    if law == "sq":
        return lo + (hi - lo) * p * p
    if law == "dip":
        return 0.0 if p <= 0.5 else hi * (2 * p - 1)
    return clip_gaussian_quantile(p, law[0], law[1], lo, hi, 0.0)


@dataclass(frozen=True)
class TiedModel:
    """One class's measurements, tied order and styles.

    ``spec`` rows are ``(name, lo, hi, law)`` in Infinigen's draw order; ``order`` is the
    tied order (a permutation of the names); ``style_weights`` are in the style order;
    ``square_styles`` lists the styles whose ``leg_diameter_m`` reads ``square_leg``.
    """

    spec: tuple
    order: tuple
    style_weights: tuple
    square_styles: frozenset = frozenset()
    square_leg: tuple | None = None

    def __post_init__(self):
        names = [r[0] for r in self.spec]
        if sorted(names) != sorted(self.order) or len(set(names)) != len(names):
            raise ValueError("the tied order is not a permutation of the measurements")

    @property
    def bands(self) -> tuple[tuple[float, float], ...]:
        return regions(self.style_weights)

    def style_of(self, s: float) -> int:
        """The style interval ``s`` falls in; ``s == 1`` is the last."""
        s = unit("style", s)
        bands = self.bands
        for i, (_lo, hi) in enumerate(bands):
            if s < hi or i == len(bands) - 1:
                return i
        raise AssertionError("unreachable: bands tile [0, 1]")  # pragma: no cover

    def range(self, name: str, lo: float, hi: float, style: int) -> tuple[float, float]:
        if name == "leg_diameter_m" and style in self.square_styles:
            return self.square_leg
        return lo, hi

    def values(self, s: float, u1: float, u2: float) -> tuple[int, dict]:
        """``(style, shape 1, shape 2) -> (style index, {measurement: value})``."""
        st = self.style_of(s)
        u1 = unit("shape1", u1)
        u2 = unit("shape2", u2)
        d = len(self.order)
        theta = {n: math.pi * i / d for i, n in enumerate(self.order)}
        x = {}
        for name, lo, hi, law in self.spec:
            c = math.cos(theta[name])
            sn = math.sin(theta[name])
            p = trap_cdf(c * (u1 - 0.5) + sn * (u2 - 0.5), c, sn)
            x[name] = quantile_law(law, p, *self.range(name, lo, hi, st))
        return st, x


# ------------------------------------------------------------------------- chair
#: ``(back, base, bottom connector)`` in the style order.  Weights are
#: ``dining_chair_rand``'s back ``0.6 / 0.4`` times its base ``3 / 1`` (wheeled base
#: dropped, rest renormalised) times the connector's ``2/3 / 1/3``.
CHAIR_FORMS = (
    ("slat", "straight", None),
    ("slat", "square", True),
    ("slat", "square", False),
    ("solid", "square", False),
    ("solid", "square", True),
    ("solid", "straight", None),
)


def _chair_weight(back: str, base: str, connector) -> float:
    w_c = 1 if connector is None else (2 / 3 if connector else 1 / 3)
    return {"slat": 0.6, "solid": 0.4}[back] * {"straight": 3, "square": 1}[base] / 4 * w_c


CHAIR = TiedModel(
    spec=(
        ("seat_depth_m", 0.41, 0.46, "u"),
        ("seat_width_m", 0.40, 0.50, "u"),
        ("seat_height_m", 0.45, 0.50, "u"),
        ("thickness_m", 0.02, 0.20, (0.06, 0.04)),
        ("front_bow_frac", 0.0, 0.30, (0.08, 0.1)),
        ("back_bow_frac", 0.0, 0.25, "u"),
        ("front_dip_frac", 0.0, 0.15, "dip"),
        ("seat_round_frac", 0.05, 0.49, "u"),
        ("back_height_m", 0.35, 0.55, "u"),
        ("slant", 0.0, 0.40, (0.23, 0.067)),
        ("back_bend_frac", -0.40, 1.20, (0.15, 0.35)),
        ("slat_width_m", 0.0225, 0.061875, "u"),
        ("slat_aspect", 0.40, 1.00, (0.8, 0.15)),
        ("slat_gap", 1.40, 2.40, "u"),
        ("crest_height_m", 0.0375, 0.15, (0.0675, 0.035)),
        ("crest_offset_x_frac", 0.20, 0.49, "u"),
        ("corner_r_frac", 0.0, 0.49, "u"),
        ("leg_spread", 0.80, 0.95, "u"),
        ("leg_diameter_m", 0.02, 0.10, "u"),
        ("leg_bottom_scale", 0.95, 1.25, "u"),
        ("stretcher_pos", 0.20, 0.60, "u"),
    ),
    order=(
        # overall size
        "seat_width_m", "seat_depth_m", "back_height_m", "seat_height_m",
        # legs
        "stretcher_pos", "leg_spread", "leg_bottom_scale",
        # sturdiness
        "leg_diameter_m", "thickness_m",
        # back slats (slatted backs only)
        "crest_height_m", "corner_r_frac", "slat_width_m", "slat_aspect", "slat_gap",
        "crest_offset_x_frac",
        # back curve
        "back_bend_frac", "slant",
        # seat shape
        "back_bow_frac", "front_bow_frac", "front_dip_frac", "seat_round_frac",
    ),
    style_weights=tuple(_chair_weight(*f) for f in CHAIR_FORMS),
    square_styles=frozenset(i for i, f in enumerate(CHAIR_FORMS) if f[1] == "square"),
    # base_square_rand's own leg_diameter = uniform(0.03, 0.14)
    square_leg=(0.03, 0.14),
)

#: ``slat_span`` is exactly 1 in the ``n_wide`` slat branch, the only one built here.
CHAIR_PINNED = {"slat_span": 1.0}


# ------------------------------------------------------------------------- table
#: ``(family, bottom connector)`` in the style order.  ``dining_table_rand``'s base
#: weights are straight 2.0, square 0.6 (the pedestal dropped), times the connector's
#: ``2/3 / 1/3``; the stretcher increment is fixed at 1.
TABLE_FORMS = (
    ("dining_straight", None),
    ("dining_square", True),
    ("dining_square", False),
)

TABLE = TiedModel(
    spec=(
        ("aspect", 0.40, 1.00, (0.6, 0.2)),
        ("width_m", 0.675, 1.50, (0.975, 0.3)),
        ("height_m", 0.65, 0.85, "u"),
        ("top_thickness_m", 0.03, 0.08, "u"),
        ("corner_x_frac", 0.10, 0.50, "u"),
        ("corner_y_frac", 0.10, 0.50, "u"),
        ("edge_frac", 0.10, 0.50, "u"),
        ("corner_shrink", 0.0, 1.0, "sq"),
        ("leg_diameter_m", 0.02, 0.10, "u"),
        ("leg_bottom_scale", 0.95, 1.25, "u"),
        ("stretcher_pos", 0.20, 0.60, "u"),
    ),
    order=(
        # overall size
        "width_m", "height_m",
        # sturdiness
        "top_thickness_m", "leg_diameter_m",
        # legs (straight legs only)
        "leg_bottom_scale", "stretcher_pos",
        # plan shape: far from width in the order, so depth = width / aspect stays close
        # to upstream's independent law
        "aspect",
        # top edges
        "corner_x_frac", "corner_y_frac", "corner_shrink", "edge_frac",
    ),
    style_weights=(2 / 2.6, 0.6 / 2.6 * 2 / 3, 0.6 / 2.6 * 1 / 3),
    square_styles=frozenset({1, 2}),
    square_leg=(0.03, 0.14),
)


# -------------------------------------------------------------------------- desk
#: One style (four round legs), so the desk's style number does nothing.
DESK = TiedModel(
    spec=(
        ("depth_m", 0.45, 0.70, "u"),
        ("width_m", 0.70, 1.30, "u"),
        ("height_m", 0.60, 0.83, "u"),
        ("top_thickness_m", 0.01, 0.03, "u"),
        ("leg_radius_m", 0.010, 0.025, "u"),
        ("leg_inset_m", 0.035, 0.07, "u"),
    ),
    order=(
        # size
        "width_m", "depth_m", "height_m",
        # sturdiness
        "leg_radius_m", "top_thickness_m",
        # leg position
        "leg_inset_m",
    ),
    style_weights=(1.0,),
)
