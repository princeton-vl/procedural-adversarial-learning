"""Deterministic per-object appearance: an ordered palette colour plus object-space noise.

Each part's base colour is read off its luminance-ordered palette (light to dark) at the
slot's ``appearance`` coordinate ``a``; the floor and walls read their palettes at the
scene's ``room_appearance``. A low-frequency object-space noise field modulates the colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..human.taxonomy import GARMENT_OPTIONAL as _GARMENT_OPTIONAL
from ..human.taxonomy import GARMENT_REGION as _GARMENT_REGION
from ..human.taxonomy import HUMAN_MATERIALS as _HUMAN_MATERIALS
from ..human.taxonomy import HUMAN_PARTS as _HUMAN_PARTS
from .ids import GROUND_ID, WALL_PART_ID, global_part_id

__all__ = [
    "PALETTES",
    "REGION_PALETTE_PART",
    "HUMAN_GREY",
    "HUMAN_TOP",
    "HUMAN_BOTTOM",
    "HUMAN_VARIANT",
    "HUMAN_FIXED_REGION_COLOR",
    "TOP_PALETTE",
    "BOTTOM_PALETTE",
    "GARMENT_VARIANTS",
    "REGION_COLOR_CLASSES",
    "LUMINANCE",
    "COLOR_MIN",
    "COLOR_MAX",
    "NOISE_DIRS",
    "NOISE_FREQS",
    "NOISE_AMPLITUDE_RANGE",
    "NOISE_AMPLITUDE",
    "N_NOISE_TERMS",
    "Appearance",
    "appearance",
    "ordered_palette",
    "object_appearance",
    "floor_appearance",
    "wall_appearance",
    "wall_coordinate",
    "WALL_PASSES",
    "vertex_noise",
    "vertex_noise_group",
    "splitmix64",
]

# --------------------------------------------------------------------------- bounds
#: Rec. 709 luminance weights on linear RGB; :func:`ordered_palette` sorts by these
LUMINANCE = (0.2126, 0.7152, 0.0722)
#: every derived channel is clamped to this range
COLOR_MIN = 0.02
COLOR_MAX = 0.98

# ---------------------------------------------------------------------------- noise
#: number of sinusoidal terms in the object-space field
N_NOISE_TERMS = 3
#: fixed unit directions of the three terms; non-axis-aligned so the field does not band
#: along box faces
NOISE_DIRS = np.array(
    [
        [0.5773502691896258, 0.5773502691896258, 0.5773502691896258],
        [-0.7071067811865476, 0.4082482904638631, 0.5773502691896258],
        [0.3015113445777636, -0.9045340337332909, 0.3015113445777636],
    ],
    dtype=np.float32,
)
#: spatial frequencies, rad/m (wavelengths ~3.3 m / 1.9 m / 1.1 m)
NOISE_FREQS = np.array([1.9, 3.3, 5.7], dtype=np.float32)
#: amplitude range; the modulation is ``base * (1 + amp * n)``
NOISE_AMPLITUDE_RANGE = (0.06, 0.14)
#: the amplitude used everywhere: the midpoint of that range
NOISE_AMPLITUDE = 0.5 * (NOISE_AMPLITUDE_RANGE[0] + NOISE_AMPLITUDE_RANGE[1])


# -------------------------------------------------------------------------- palettes
#: Upper-garment palette, linear 0-1 RGB.
TOP_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.66, 0.68, 0.72), (0.42, 0.48, 0.58), (0.28, 0.38, 0.44),
    (0.36, 0.44, 0.38), (0.50, 0.36, 0.38), (0.58, 0.58, 0.62),
    (0.34, 0.34, 0.40), (0.46, 0.52, 0.50),
)
#: Lower-garment palette, darker than the top on average.
BOTTOM_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.30, 0.32, 0.38), (0.24, 0.26, 0.30), (0.38, 0.34, 0.29),
    (0.28, 0.31, 0.27), (0.20, 0.22, 0.26), (0.44, 0.41, 0.37),
)

#: Neutral grey colour of the ``skin`` region.
HUMAN_GREY: tuple[float, float, float] = (0.55, 0.55, 0.57)
HUMAN_GREY_PALETTE: tuple[tuple[float, float, float], ...] = (HUMAN_GREY,)

#: The human's appearance is constant and does not read ``u``. The garment colours are
#: the palette pair maximising the smallest pairwise distance to each other and to grey.
HUMAN_TOP: tuple[float, float, float] = TOP_PALETTE[3]
HUMAN_BOTTOM: tuple[float, float, float] = BOTTOM_PALETTE[4]
#: Long sleeve, full-length trousers; matches the worn garment geometry.
HUMAN_VARIANT: tuple[bool, bool] = (True, True)
#: skin, top, bottom -- in :data:`_gen.human.taxonomy.HUMAN_MATERIALS` order
HUMAN_FIXED_REGION_COLOR: dict[str, tuple[float, float, float]] = {
    "skin": HUMAN_GREY, "top": HUMAN_TOP, "bottom": HUMAN_BOTTOM,
}

#: region name -> palette
_REGION_PALETTE: dict[str, tuple[tuple[float, float, float], ...]] = {
    "skin": HUMAN_GREY_PALETTE,
    "top": TOP_PALETTE,
    "bottom": BOTTOM_PALETTE,
}

#: Fixed palette per global part id, linear 0-1 RGB. Listing order is irrelevant:
#: :func:`ordered_palette` sorts each by luminance.
PALETTES: dict[int, tuple[tuple[float, float, float], ...]] = {
    # Floor: at least CIEDE2000 10.4 from every chair- and table-part palette curve.
    GROUND_ID: (
        (0.95, 0.92, 0.85),  # cream tile
        (0.90, 0.90, 0.88),  # white marble
        (0.74, 0.77, 0.80),  # pale cool-grey stone
        (0.60, 0.62, 0.62),  # concrete
        (0.52, 0.53, 0.54),  # grey vinyl
        (0.43, 0.47, 0.48),  # slate
    ),
    # A part whose covering varies by garment variant carries the union of both palettes.
    **{
        global_part_id("human", _p): (
            _REGION_PALETTE[_GARMENT_REGION[_p]]
            + (_REGION_PALETTE[_GARMENT_OPTIONAL[_p]] if _p in _GARMENT_OPTIONAL else ())
        )
        for _p in _HUMAN_PARTS
    },
    global_part_id("chair", "seat"): (  # upholstery
        (0.72, 0.28, 0.26),
        (0.28, 0.34, 0.52),
        (0.36, 0.44, 0.34),
        (0.62, 0.56, 0.42),
        (0.30, 0.30, 0.32),
        (0.70, 0.52, 0.28),
    ),
    global_part_id("chair", "back"): (
        (0.62, 0.24, 0.22),
        (0.24, 0.30, 0.46),
        (0.32, 0.40, 0.30),
        (0.55, 0.49, 0.37),
        (0.26, 0.26, 0.28),
        (0.63, 0.46, 0.24),
    ),
    global_part_id("chair", "base"): (  # legs: wood / dark metal
        (0.45, 0.32, 0.20),
        (0.30, 0.22, 0.15),
        (0.22, 0.22, 0.24),
        (0.55, 0.42, 0.28),
    ),
    global_part_id("table", "top"): (  # tabletop timbers + a painted option
        (0.60, 0.42, 0.25),
        (0.72, 0.56, 0.36),
        (0.42, 0.28, 0.18),
        (0.78, 0.74, 0.68),
        (0.34, 0.36, 0.40),
    ),
    global_part_id("table", "base"): (
        (0.44, 0.31, 0.19),
        (0.28, 0.20, 0.14),
        (0.24, 0.25, 0.27),
        (0.58, 0.45, 0.30),
    ),
    global_part_id("desk", "top"): (
        (0.64, 0.50, 0.33),
        (0.76, 0.72, 0.66),
        (0.38, 0.26, 0.17),
        (0.30, 0.32, 0.35),
        (0.70, 0.62, 0.48),
    ),
    global_part_id("desk", "legs"): (
        (0.26, 0.27, 0.29),
        (0.42, 0.30, 0.19),
        (0.55, 0.55, 0.57),
        (0.20, 0.20, 0.21),
    ),
    global_part_id("cube", "body"): (  # boxes / crates / storage
        (0.72, 0.58, 0.36),
        (0.55, 0.58, 0.62),
        (0.36, 0.44, 0.52),
        (0.62, 0.40, 0.34),
        (0.44, 0.50, 0.40),
        (0.78, 0.74, 0.66),
    ),
    # Wall paint: at least CIEDE2000 11.4 from every chair- and table-part palette curve.
    WALL_PART_ID: (
        (0.92, 0.93, 0.94),  # cool white
        (0.78, 0.80, 0.82),  # pale cool grey
        (0.68, 0.78, 0.86),  # powder blue
        (0.56, 0.64, 0.54),  # sage green
        (0.60, 0.60, 0.60),  # mid grey
        (0.78, 0.48, 0.38),  # terracotta
        (0.42, 0.50, 0.60),  # slate blue
    ),
}


# ----------------------------------------------------------------------- integer mix
_M64 = (1 << 64) - 1
_GOLDEN64 = 0x9E3779B97F4A7C15
_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
_STREAM_SALT = 0xD1342543DE82EF95


def splitmix64(z: int) -> int:
    """The splitmix64 mixing function, on plain Python ints with an explicit mask."""
    z = (z + _GOLDEN64) & _M64
    z = ((z ^ (z >> 30)) * _MIX_A) & _M64
    z = ((z ^ (z >> 27)) * _MIX_B) & _M64
    return z ^ (z >> 31)


def _key(salt: int) -> int:
    """The 64-bit key of an integer salt."""
    return splitmix64(_GOLDEN64 ^ (int(salt) & _M64))


def _stream(key: int, n: int) -> list[float]:
    """``n`` values in ``[0, 1)``; the i-th is a pure function of ``(key, i)``."""
    scale = float(1 << 53)  # 53-bit mantissa, so the division is exact
    return [
        (splitmix64(key ^ ((i + 1) * _STREAM_SALT & _M64)) >> 11) / scale
        for i in range(n)
    ]


def _lerp(t: float, lo: float, hi: float) -> float:
    return lo + (hi - lo) * t


def ordered_palette(part_id: int) -> tuple[tuple[float, float, float], ...]:
    """``PALETTES[part_id]`` sorted by :data:`LUMINANCE`, lightest first (stable on ties)."""
    pal = _ORDERED.get(int(part_id))
    if pal is None:
        raise KeyError(
            f"no palette for global part id {part_id}; add one to materials.PALETTES "
            "(this module never falls back to an invented colour)"
        )
    return pal


_ORDERED: dict[int, tuple[tuple[float, float, float], ...]] = {
    pid: tuple(sorted(pal, key=lambda c: -sum(w * x for w, x in zip(LUMINANCE, c))))
    for pid, pal in PALETTES.items()
}


def _palette_color(pal, a: float) -> list[float]:
    """Piecewise-linear interpolation along an ordered palette; ``a`` is clamped to [0, 1]."""
    x = float(a)
    if not np.isfinite(x):
        raise ValueError(f"appearance must be finite, got {a!r}")
    x = min(1.0, max(0.0, x))
    n = len(pal)
    if n == 1:
        return list(pal[0])
    t = x * (n - 1)
    i = min(int(t), n - 2)
    f = t - i
    return [_lerp(f, pal[i][c], pal[i + 1][c]) for c in range(3)]


def _salt_noise(salt: int) -> np.ndarray:
    """``[phase0, phase1, phase2, amplitude]`` for a salt."""
    s = _stream(_key(salt), N_NOISE_TERMS)
    return np.array(
        [v * (2.0 * np.pi) for v in s] + [NOISE_AMPLITUDE], dtype=np.float32
    )


# ------------------------------------------------------------------------ appearance
@dataclass(frozen=True)
class Appearance:
    """One object's appearance: a colour per part and one noise field."""

    #: ``(P, 3)`` float32 linear RGB, aligned with the ``part_ids`` asked for
    colors: np.ndarray
    #: ``(4,)`` float32 ``[phase0, phase1, phase2, amplitude]``, shared by every part
    noise: np.ndarray


def appearance(part_ids: Sequence[int], a: float, salt: int) -> Appearance:
    """Appearance for one object.

    ``part_ids`` are global part ids, each read off its own ordered palette at ``a`` in
    ``[0, 1]``; ``salt`` (the slot index) sets only the noise phases.
    """
    colors = np.empty((len(part_ids), 3), dtype=np.float32)
    for i, pid in enumerate(part_ids):
        base = _palette_color(ordered_palette(pid), a)
        colors[i] = [min(COLOR_MAX, max(COLOR_MIN, base[c])) for c in range(3)]
    return Appearance(colors=colors, noise=_salt_noise(salt))


#: noise salts for the room shell, above any slot index
FLOOR_SALT = 1024
WALL_SALT = 2048

#: passes the walls make through their palette per pass of the floor
WALL_PASSES = 3


#: (long_sleeve, trousers) variants; :data:`HUMAN_VARIANT` is the one used.
GARMENT_VARIANTS: tuple[tuple[bool, bool], ...] = (
    (False, False),  # short sleeve, shorts
    (False, True),   # short sleeve, trousers
    (True, False),   # long sleeve, shorts
    (True, True),    # long sleeve, trousers
)
#: Reserved salt for a garment-variant draw (unused).
_GARMENT_SALT = 4096


#: The part whose palette each garment region uses. A dressed human's colours align
#: with ``human.HUMAN_MATERIALS``, not with its parts.
REGION_PALETTE_PART: tuple[tuple[str, str], ...] = (
    ("skin", "head"), ("top", "torso"), ("bottom", "thigh.L"),
)


def _human_colors(part_names, a: float, salt: int) -> tuple[np.ndarray, dict]:
    """Fixed region colours for one body: ``(P, 3)`` aligned with ``part_names``."""
    long_sleeve, trousers = HUMAN_VARIANT
    region_color = {
        r: np.asarray(HUMAN_FIXED_REGION_COLOR[r], dtype=np.float32)
        for r, _ in REGION_PALETTE_PART
    }
    # Dressed meshes use the three material-region colours directly.
    if tuple(part_names) == _HUMAN_MATERIALS:
        return (
            np.stack([region_color[r] for r in _HUMAN_MATERIALS]).astype(np.float32),
            {"long_sleeve": long_sleeve, "trousers": trousers, "covered": None,
             "dressed": True, "fixed": True},
        )

    out = np.empty((len(part_names), 3), dtype=np.float32)
    covered = {}
    for i, name in enumerate(part_names):
        region = _GARMENT_REGION[name]
        if name in _GARMENT_OPTIONAL:
            keep = long_sleeve if name.startswith("forearm") else trousers
            region = region if keep else _GARMENT_OPTIONAL[name]
        out[i] = region_color[region]
        covered[name] = region
    return out, {
        "long_sleeve": bool(long_sleeve),
        "trousers": bool(trousers),
        "regions": covered,
        "fixed": True,
    }


#: Classes coloured by garment region rather than by one draw per part.
REGION_COLOR_CLASSES: frozenset[str] = frozenset({"human"})


def object_appearance(record) -> Appearance:
    """Appearance of a placed :class:`~_gen.shapes.mesh.ObjectRecord`.

    Colour depends only on the slot's ``appearance`` coordinate; noise phases only on
    the slot index.
    """
    sp = record.source_params
    a = float(sp["appearance"])
    part_ids = [global_part_id(record.class_name, p) for p in record.mesh.part_names]
    if record.class_name in REGION_COLOR_CLASSES:
        colors, _variant = _human_colors(record.mesh.color_table, a, record.slot)
        # Fixed human colours use a zero-amplitude noise field.
        return Appearance(colors=colors, noise=np.zeros(N_NOISE_TERMS + 1, dtype=np.float32))
    return appearance(part_ids, a, salt=record.slot)


def floor_appearance(params) -> Appearance:
    """Appearance of the floor: the floor palette at the scene's ``room_appearance``."""
    return appearance([GROUND_ID], params.room_appearance, salt=FLOOR_SALT)


def wall_coordinate(r: float) -> float:
    """Wall palette coordinate ``w = tri(WALL_PASSES * r)``, a continuous triangle wave.

    ``tri(x) = |((x + 1) mod 2) - 1|``; ``r`` is clamped to ``[0, 1]`` first.
    """
    x = WALL_PASSES * min(1.0, max(0.0, float(r)))
    return abs(((x + 1.0) % 2.0) - 1.0)


def wall_appearance(params, wall_index: int) -> Appearance:
    """Appearance of wall ``wall_index`` (0..3): shared base colour, per-wall noise salt."""
    w = wall_coordinate(params.room_appearance)
    return appearance([WALL_PART_ID], w, salt=WALL_SALT + int(wall_index))


# ----------------------------------------------------------------------------- field
def vertex_noise(local_verts: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Evaluate the object-space field at ``(V, 3)`` local vertices -> ``(V,)`` float32.

    ``n(p) = mean_k sin(freq_k * (dir_k . p) + phase_k) * amplitude``.
    """
    return _noise(np.asarray(local_verts, dtype=np.float32), np.asarray(noise, np.float32))


def vertex_noise_group(local_verts: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """``(N, V, 3)`` local vertices and ``(N, 4)`` noise params -> ``(N, V)`` float32."""
    p = np.asarray(local_verts, dtype=np.float32)
    ph = np.asarray(noise, dtype=np.float32)
    if p.ndim != 3 or ph.ndim != 2 or len(p) != len(ph):
        raise ValueError(f"expected (N,V,3) and (N,4), got {p.shape} and {ph.shape}")
    return _noise(p, ph[:, None, :])


#: direction times frequency, pre-multiplied once in float32
_SCALED_DIRS = (NOISE_DIRS * NOISE_FREQS[:, None]).astype(np.float32)
_INV_TERMS = np.float32(1.0 / N_NOISE_TERMS)


def _noise(p: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """Shared kernel. ``p`` is ``(..., V, 3)``; ``ph[..., k]`` must broadcast to ``p[..., 0]``.

    The dot product is explicit multiply-adds, not a matmul, so results do not depend on
    batch shape.
    """
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    acc = None
    for k in range(N_NOISE_TERMS):
        d0, d1, d2 = (np.float32(v) for v in _SCALED_DIRS[k])
        t = x * d0
        t += y * d1
        t += z * d2
        t += ph[..., k]
        term = np.sin(t, out=t)
        acc = term if acc is None else acc + term
    return (acc * (ph[..., N_NOISE_TERMS] * _INV_TERMS)).astype(np.float32)
