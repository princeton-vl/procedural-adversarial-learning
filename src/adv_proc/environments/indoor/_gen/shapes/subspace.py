"""The public semantic shape subspace: ``(style, shape 1, shape 2)`` per furniture slot.

::

    u  --params.decode-->  SlotParams(style, alpha = shape 1, beta = shape 2, ...)
       --subspace.slot_spec-->  ShapeSpec  (explicit geometry decisions)
       --fastgen builders-->  ObjectMesh

===========  ====================  ==============================================
class        ``style``             ``(shape 1, shape 2)``
===========  ====================  ==============================================
``chair``    six styles            every one of the 21 measurements, tied map
``table``    three styles          every one of the 11 measurements, tied map
``desk``     one style (inert)     every one of the 6 measurements, tied map
``cube``     inert                 side scale; form slab -> cube -> pillar
===========  ====================  ==============================================

Chair, table and desk read :mod:`.tied`: ``style`` picks the discrete form with
Infinigen's probabilities, and each measurement is read through Infinigen's own quantile,
so uniform ``u`` reproduces every upstream marginal.  All maps are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import cube as _cube
from . import desk as _desk
from . import tied as _tied
from ..human import spec as _human
from ..human import taxonomy as _human_taxonomy
from ..human.spec import HumanSpec as _HumanSpec
from ..vendor import chair_params as cp
from .bands import MAP_VERSION, lerp, region_of, regions, unit

__all__ = [
    "ShapeSpec",
    "slot_spec",
    "human_spec",
    "chair_spec",
    "table_spec",
    "desk_spec",
    "cube_spec",
    "chair_shape_params",
    "cube_form",
    "CHAIR_FAMILY_ORDER",
    "CHAIR_LABEL_ORDER",
    "TABLE_LABEL_ORDER",
    "CUBE_FORM_ORDER",
    "CUBE_FORM_BANDS",
    "MAP_VERSION",
]


# ------------------------------------------------------------------------ the spec
@dataclass(frozen=True)
class ShapeSpec:
    """Every geometry decision for one object slot; backends consult nothing else."""

    class_name: str
    #: topology-qualified key -- identical to the first value the backend returns
    branch_key: str
    #: the un-qualified branch family (what the backend's branch table calls it)
    family: str
    chair_params: cp.ChairParams | None = None
    dims: tuple[float, float, float] | None = None
    #: table or desk measurements by name (:mod:`.tied`); a chair's are in ``chair_params``
    params: dict | None = None
    has_connector: bool | None = None
    material: str | None = None
    #: the decoded body, for ``class_name == "human"`` only; its mesh comes from one
    #: batched anny call made before placement
    human: "_HumanSpec | None" = None
    #: how this spec was produced -- the coordinates and the map that made it
    source: dict = field(default_factory=dict)

    @property
    def group_key(self) -> tuple[str, str]:
        """Two specs may share a batched geometry group iff this matches."""
        return (self.class_name, self.branch_key)


# ------------------------------------------------------------------------- chair
#: The six chair styles as ``(family, bottom connector)``, in :data:`.tied.CHAIR_FORMS`
#: order.
CHAIR_LABEL_ORDER = tuple(
    (f"dining_{back}_{base}", conn) for back, base, conn in _tied.CHAIR_FORMS
)
CHAIR_FAMILY_ORDER = tuple(dict.fromkeys(f for f, _c in CHAIR_LABEL_ORDER))


def chair_shape_params(style: float, shape1: float, shape2: float) -> tuple[int, cp.ChairParams]:
    """``(style, shape 1, shape 2) -> (style index, ChairParams)``.

    Fields no builder reads sit at their range midpoints.
    """
    index, x = _tied.CHAIR.values(style, shape1, shape2)
    vals = {}
    for name, lo, hi, _ in cp.PARAM_SPEC:
        if name in x:
            vals[name] = x[name]
        elif name in _tied.CHAIR_PINNED:
            vals[name] = _tied.CHAIR_PINNED[name]
        else:
            vals[name] = lerp(0.5, lo, hi)
    return index, cp.ChairParams(**vals)


def chair_spec(style: float, shape1: float, shape2: float) -> ShapeSpec:
    index, p = chair_shape_params(style, shape1, shape2)
    family, connector = CHAIR_LABEL_ORDER[index]
    back_kind, base_kind = family.split("_")[1], family.split("_")[2]
    key = family
    if back_kind == "slat":
        key += f"|slats={int(p.n_slats)}"
    if base_kind == "square":
        key += f"|connector={int(connector)}"
    return ShapeSpec(
        class_name="chair",
        branch_key=key,
        family=family,
        chair_params=p,
        has_connector=connector,
        source={
            "map": MAP_VERSION,
            "style": float(style),
            "alpha": float(shape1),
            "beta": float(shape2),
            "style_index": index,
            "n_slats": int(p.n_slats) if back_kind == "slat" else 0,
        },
    )


# ------------------------------------------------------------------------- table
#: The three table styles as ``(family, bottom connector)``; no pedestal, and the
#: straight base's stretcher increment is fixed at 1.
TABLE_LABEL_ORDER = _tied.TABLE_FORMS


def table_spec(style: float, shape1: float, shape2: float) -> ShapeSpec:
    index, x = _tied.TABLE.values(style, shape1, shape2)
    family, connector = TABLE_LABEL_ORDER[index]
    key = family if connector is None else f"{family}|connector={int(connector)}"
    return ShapeSpec(
        class_name="table",
        branch_key=key,
        family=family,
        dims=(x["width_m"], x["width_m"] / x["aspect"], x["height_m"]),
        params=x,
        has_connector=connector,
        source={
            "map": MAP_VERSION,
            "style": float(style),
            "alpha": float(shape1),
            "beta": float(shape2),
            "style_index": index,
        },
    )


# -------------------------------------------------------------------------- desk
def desk_spec(style: float, shape1: float, shape2: float) -> ShapeSpec:
    """The desk has one style (``DESK_BRANCHES`` has one entry), so ``style`` is inert."""
    _index, x = _tied.DESK.values(style, shape1, shape2)
    family = _desk.DESK_BRANCHES[0]
    return ShapeSpec(
        class_name="desk",
        branch_key=family,
        family=family,
        dims=(x["depth_m"], x["width_m"], x["height_m"]),
        params=x,
        source={
            "map": MAP_VERSION,
            "style": float(style),
            "alpha": float(shape1),
            "beta": float(shape2),
            "discrete_branches": len(_desk.DESK_BRANCHES),
        },
    )


# -------------------------------------------------------------------------- cube
# Shape 1 (`alpha`) is side scale; shape 2 (`beta`) is one monotone squat -> cubic -> tall
# axis cut into three equal named bands.  Dims are continuous across the band edges.
CUBE_FORM_ORDER = ("cube_slab", "cube_uniform", "cube_pillar")
CUBE_FORM_BANDS = regions((1.0, 1.0, 1.0))


def cube_form(beta: float) -> tuple[str, float]:
    """``beta -> (form key, band-local coordinate in [0, 1])``."""
    i, local = region_of(beta, CUBE_FORM_BANDS)
    return CUBE_FORM_ORDER[i], local


def cube_spec(alpha: float, beta: float) -> ShapeSpec:
    key, local = cube_form(beta)
    s = lerp(unit("alpha", alpha), *_cube._SIDE_RANGE)
    if key == "cube_slab":
        side = s * (1.8 - 0.8 * local)
        dims = (side, side, s * (0.45 + 0.55 * local))
    elif key == "cube_uniform":
        dims = (s, s, s)
    else:  # cube_pillar
        side = s * (1.0 - 0.4 * local)
        dims = (side, side, s * (1.0 + 1.5 * local))
    material = _cube.MATERIAL_NAMES[
        min(len(_cube.MATERIAL_NAMES) - 1, int(unit("beta", beta) * len(_cube.MATERIAL_NAMES)))
    ]
    return ShapeSpec(
        class_name="cube",
        branch_key=key,
        family=key,
        dims=dims,
        material=material,
        source={"map": MAP_VERSION, "alpha": float(alpha), "beta": float(beta),
                "band_local": float(local)},
    )


# ---------------------------------------------------------------------- dispatch
def human_spec(alpha: float, block) -> ShapeSpec:
    """``alpha`` = stature, ``block`` = the body's own coordinates (``HUMAN_BLOCK_DIM``)."""
    if block is None:
        raise ValueError(
            "a human slot needs its coordinate block; params.decode attaches one to "
            "every human SlotParams, so a None here means the slot was mis-typed"
        )
    spec = _human.decode_human(alpha, block)
    return ShapeSpec(
        class_name="human",
        branch_key=_human_taxonomy.branch_key(),
        family=spec.stance,
        human=spec,
        source={"alpha": float(alpha), "map": "human/linear-box"},
    )


_SPEC_BUILDERS = {
    "chair": chair_spec,
    "table": table_spec,
    "desk": desk_spec,
}


def slot_spec(
    class_name: str, alpha: float, beta: float, human_block=None, style: float = 0.0
) -> ShapeSpec:
    """``(class, shape 1, shape 2[, human block][, style]) -> ShapeSpec``."""
    if class_name == "human":
        return human_spec(alpha, human_block)
    if class_name == "cube":
        return cube_spec(alpha, beta)
    try:
        fn = _SPEC_BUILDERS[class_name]
    except KeyError:
        raise KeyError(
            f"unknown class {class_name!r}; known: {sorted(_SPEC_BUILDERS) + ['cube', 'human']}"
        ) from None
    return fn(style, alpha, beta)
