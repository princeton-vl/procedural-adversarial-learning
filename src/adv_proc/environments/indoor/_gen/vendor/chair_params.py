# ---------------------------------------------------------------------------
# VENDORED, unmodified except for this header.
#
# Source: Infinigen-2 (github.com/princeton-vl/infinigen, src/infinigen2 @ 3f58bb8),
# objects/chair.py:1763-1857.
# ---------------------------------------------------------------------------
"""Named parameters for the Infinigen-2 dining chair (slat back, straight 4-leg base).

Each parameter re-expresses a local random draw in upstream `dining_chair_rand` with
the same name, units and range; the upstream draw is the fourth element of PARAM_SPEC.
"""

from dataclasses import asdict, dataclass

#: (name, lo, hi, upstream provenance). Ranges are the upstream draw's support:
#: `uniform(a, b)` -> (a, b); `clip_gaussian(mu, sd, lo, hi)` -> (lo, hi).
PARAM_SPEC = (
    # dimensions -> dining_chair_dimensions_rand
    ("seat_depth_m", 0.41, 0.46, "uniform(0.41, 0.46)"),
    ("seat_width_m", 0.40, 0.50, "uniform(0.40, 0.50)"),
    ("seat_height_m", 0.45, 0.50, "uniform(0.45, 0.50)"),
    # seat pan -> dining_chair_rand body
    ("thickness_m", 0.02, 0.20, "clip_gaussian(0.06, 0.04, 0.02, 0.2)"),
    ("front_bow_frac", 0.0, 0.30, "clip_gaussian(0.08,0.1,0,0.3) * seat_depth"),
    ("back_bow_frac", 0.0, 0.25, "uniform(0, 0.25) * seat_depth"),
    ("front_dip_frac", 0.0, 0.15, "dip_active * uniform(0,0.15) * seat_depth"),
    ("seat_round_frac", 0.05, 0.49, "uniform(0.05,0.49) * thickness (bevel width)"),
    # back placement -> dining_chair_rand body
    ("back_height_m", 0.35, 0.55, "uniform(0.35, 0.55)"),
    ("slant", 0.0, 0.40, "clip_gaussian(0.23, 0.067, 0, 0.4)"),
    ("back_bend_frac", -0.40, 1.20, "clip_gaussian(0.15,0.35,-0.4,1.2)"),
    # slat back -> _dining_slat_back
    ("slat_width_m", 0.0225, 0.061875, "uniform(0.0225, 0.061875)"),
    ("slat_aspect", 0.40, 1.00, "clip_gaussian(0.8, 0.15, 0.4, 1.0)"),
    ("slat_gap", 1.40, 2.40, "uniform(1.4, 2.4) -> sets n_slats"),
    ("slat_span", 0.40, 1.00, "1.0, or clip_gaussian(0.85,0.2,0.4,1.0) for 2 slats"),
    ("crest_height_m", 0.0375, 0.15, "clip_gaussian(0.0675,0.035,0.0375,0.15)"),
    ("crest_offset_x_frac", 0.20, 0.49, "uniform(0.2, 0.49) * slat_depth"),
    ("corner_r_frac", 0.0, 0.49, "uniform(0, 0.49) * crest_height"),
    # straight base -> base_straight_rand
    ("leg_spread", 0.80, 0.95, "uniform(0.8, 0.95)"),
    ("leg_diameter_m", 0.02, 0.10, "uniform(0.02, 0.10)"),
    ("leg_bottom_scale", 0.95, 1.25, "uniform(0.95, 1.25)"),
    ("stretcher_pos", 0.20, 0.60, "uniform(0.2, 0.6)"),
    # pose + camera (not upstream)
    ("yaw_turns", 0.0, 1.0, "ours"),
    ("cam_azimuth_turns", 0.0, 1.0, "ours"),
    ("cam_elevation_deg", 5.0, 35.0, "ours"),
    ("cam_radius_scale", 2.2, 4.0, "ours"),
)


@dataclass(frozen=True)
class ChairParams:
    seat_depth_m: float
    seat_width_m: float
    seat_height_m: float
    thickness_m: float
    front_bow_frac: float
    back_bow_frac: float
    front_dip_frac: float
    seat_round_frac: float
    back_height_m: float
    slant: float
    back_bend_frac: float
    slat_width_m: float
    slat_aspect: float
    slat_gap: float
    slat_span: float
    crest_height_m: float
    crest_offset_x_frac: float
    corner_r_frac: float
    leg_spread: float
    leg_diameter_m: float
    leg_bottom_scale: float
    stretcher_pos: float
    yaw_turns: float
    cam_azimuth_turns: float
    cam_elevation_deg: float
    cam_radius_scale: float

    # --- derived quantities ---

    @property
    def front_bow_m(self) -> float:
        return self.front_bow_frac * self.seat_depth_m

    @property
    def back_bow_m(self) -> float:
        return self.back_bow_frac * self.seat_depth_m

    @property
    def front_dip_m(self) -> float:
        return self.front_dip_frac * self.seat_depth_m

    @property
    def slat_depth_m(self) -> float:
        return self.slat_width_m * self.slat_aspect

    @property
    def n_slats(self) -> int:
        """`clamp(round(width / (slat_width * gap)), 4, 9)` -- _dining_slat_back."""
        raw = round(self.seat_width_m / (self.slat_width_m * self.slat_gap))
        return int(min(max(raw, 4), 9))

    @property
    def crest_offset(self):
        r = self.corner_r_frac * self.crest_height_m
        return (self.crest_offset_x_frac * self.slat_depth_m, r, r)

    @property
    def seat_round_m(self) -> float:
        return self.seat_round_frac * self.thickness_m

    @property
    def back_bend_m(self) -> float:
        """`bend_frac * 0.15 * back_height * -1`."""
        return self.back_bend_frac * 0.15 * self.back_height_m * -1.0

    @property
    def seat_bottom_m(self) -> float:
        return self.seat_height_m - self.thickness_m * 0.5

    @property
    def base_dimensions(self):
        return (
            self.seat_depth_m * self.leg_spread,
            self.seat_width_m * self.leg_spread,
            self.seat_bottom_m,
        )

    def as_dict(self) -> dict:
        return asdict(self)
