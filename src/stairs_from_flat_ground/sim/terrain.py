"""Stair terrains and the terrain-level curriculum.

Terrain: a grid of mjlab sub-terrains (num_levels rows of increasing step height x one column per terrain type), built
from MuJoCo box geoms. Types: ``flat``, ``stairs_up`` (mjlab's inverted pyramid: the robot starts in the pit and climbs
out) and ``stairs_down`` (mjlab's pyramid: the robot starts on the top platform and walks down), then the
optional ``obstacles`` (``ObstacleTerrainCfg``). A flat border
surrounds the grid. Its height map (``core.height_map``) is made once from the compiled model (``terrain_height_map``).
Stair styles (``StairsTerrainCfg.stair_styles``, variants of the stair types): ``closed`` (mjlab's solid steps),
``open`` (open risers: each tread a thin slab with nothing under it, a toe pushed under the next tread goes into the
hole), ``narrow`` (only four arms of ``narrow_width`` along the axes, a pit of ``pit_depth`` on their sides),
``narrow_open`` (both).

Curriculum: at reset a world moves one level up if it crossed the staircase during the episode (its base got farther
than ``stairs_half_extent`` from the sub-terrain center, max-norm: the stairs are square rings), one level down if it
fell without crossing, or if it refused the stairs (``demote_refusals``: its episode timed out with the base never past
the first tread, ``first_step_extent``, while its commands, integrated by an ideal walker from the same start, would
have crossed the staircase); past the last level it goes to a random level. (mjlab's rule, "walked less than half of
what its commands asked for", demoted almost every world here: the commands are random and turn, so the displacement is
far shorter than the commanded path, and the levels stayed near 1 on every terrain, flat included.)
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.primitive_terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.core.rotations import heading_angle, matmul3, matvec3
from stairs_from_flat_ground.core.state import State
from stairs_from_flat_ground.motion.library import CONTROL_DT
from stairs_from_flat_ground.tasks.height_scan import HeightScanCfg, ScanNoiseCfg

TERRAIN_TYPES = ("flat", "stairs_up", "stairs_down")
"""Terrain types, in the column order of the grid (the obstacles of ``StairsTerrainCfg.obstacles`` come after)."""

OBSTACLES = ("crate", "blocks", "bar", "gap", "slope_up", "slope_down", "bridge")
"""Obstacle kinds (``ObstacleTerrainCfg``)."""

ARM_OBSTACLES = ("slope_down", "bridge")
"""Obstacles crossed along one of four arms, as the narrow staircases: the worlds start facing an arm and their commands
hold that heading."""

BRIDGE_SPAWN_SIDE = 0.1
"""Worlds in front of a bridge start at most this far from its center line [m]: their commands go straight ahead."""

STAIR_STYLES = ("closed", "open", "narrow", "narrow_open")
"""Stair styles (``StairsTerrainCfg.stair_styles``)."""


def thicken_boxes(output: TerrainOutput, min_thickness: float) -> TerrainOutput:
    """Extend the box geoms of a sub-terrain down to ``min_thickness`` [m], keeping their top surface."""
    for geometry in output.geometries:
        geom = geometry.geom
        if geom is None or geom.type != mujoco.mjtGeom.mjGEOM_BOX or 2 * geom.size[2] >= min_thickness:
            continue
        top = geom.pos[2] + geom.size[2]
        geom.size = [geom.size[0], geom.size[1], min_thickness / 2]
        geom.pos = [geom.pos[0], geom.pos[1], top - min_thickness / 2]
    return output


def random_treads(num_steps: int, step_width: float, jitter: float, rng: np.random.Generator) -> np.ndarray:
    """(num_steps,) tread depths [m], outermost first: step_width x U[1 - jitter, 1 + jitter], rescaled so they sum to
    num_steps x step_width (the staircase keeps its extent, its platform and its crossing line)."""
    treads = step_width * rng.uniform(1 - jitter, 1 + jitter, num_steps)
    return treads * (num_steps * step_width / treads.sum())


def jitter_treads(output: TerrainOutput, cfg: BoxPyramidStairsTerrainCfg, treads: np.ndarray) -> TerrainOutput:
    """Move the step boxes of a mjlab (inverted) pyramid staircase built with the constant ``cfg.step_width`` to the
    tread depths ``treads`` (num_steps,), outermost first; heights, border and central platform unchanged.

    mjlab's geometry order: the border boxes, then 4 boxes per step from the outermost (top / bottom along y, then
    right / left along x: square rings), then the central platform box."""
    num_steps = len(treads)
    geometries = output.geometries
    first = len(geometries) - 4 * num_steps - 1
    assert first >= 0, "unexpected mjlab stairs geometry"
    center_x, center_y = 0.5 * cfg.size[0], 0.5 * cfg.size[1]
    inner_x, inner_y = cfg.size[0] - 2 * cfg.border_width, cfg.size[1] - 2 * cfg.border_width
    offsets = np.concatenate([[0.0], np.cumsum(treads)[:-1]])  # distance of each step's outer edge from the rim
    for k, (offset, tread) in enumerate(zip(offsets, treads, strict=True)):
        top, bottom, right, left = (geometries[first + 4 * k + i].geom for i in range(4))
        ring_x, ring_y = inner_x - 2 * offset, inner_y - 2 * offset  # outer side of the ring
        middle = offset + tread / 2  # distance of the tread's middle from the rim
        for geom, sign in ((top, 1.0), (bottom, -1.0)):
            geom.size = [ring_x / 2, tread / 2, geom.size[2]]
            geom.pos = [center_x, center_y + sign * (inner_y / 2 - middle), geom.pos[2]]
        for geom, sign in ((right, 1.0), (left, -1.0)):
            geom.size = [tread / 2, ring_y / 2 - tread, geom.size[2]]
            geom.pos = [center_x + sign * (inner_x / 2 - middle), center_y, geom.pos[2]]
    return output


def random_risers(num_steps: int, step_height: float, jitter: float, rng: np.random.Generator) -> np.ndarray:
    """(num_steps + 1,) riser heights [m], outermost first (the last one leads to the central platform): step_height x
    U[1 - jitter, 1 + jitter], rescaled so they sum to (num_steps + 1) x step_height (the platform keeps its height)."""
    risers = step_height * rng.uniform(1 - jitter, 1 + jitter, num_steps + 1)
    return risers * ((num_steps + 1) * step_height / risers.sum())


def jitter_risers(output: TerrainOutput, num_steps: int, risers: np.ndarray, inverted: bool) -> TerrainOutput:
    """Move the tread tops of a mjlab (inverted) pyramid staircase to the cumulated riser heights ``risers``
    (num_steps + 1,), outermost first: the top of step k (0 = outermost) is at +- (risers[0] + ... + risers[k]) (+ for
    the pyramid, walking down from its platform; - for the inverted pyramid, climbing out of its pit); box bottoms,
    treads, border and central platform unchanged (the platform is at +- the sum of all the risers, as before)."""
    geometries = output.geometries
    first = len(geometries) - 4 * num_steps - 1
    assert first >= 0, "unexpected mjlab stairs geometry"
    tops = np.cumsum(risers)[:num_steps] * (-1.0 if inverted else 1.0)
    for k, top in enumerate(tops):
        for i in range(4):
            geom = geometries[first + 4 * k + i].geom
            bottom = geom.pos[2] - geom.size[2]
            assert top > bottom, "riser jitter: a tread top below its box bottom"
            geom.size = [geom.size[0], geom.size[1], (top - bottom) / 2]
            geom.pos = [geom.pos[0], geom.pos[1], (top + bottom) / 2]
    return output


def open_and_narrow_steps(output: TerrainOutput, cfg: BoxPyramidStairsTerrainCfg, spec: mujoco.MjSpec,
                          num_steps: int, step_height: float, open_risers: bool, narrow_width: float,
                          tread_thickness: float, pit_depth: float) -> TerrainOutput:  # fmt: skip
    """Restyle the step boxes of a mjlab (inverted) pyramid staircase (geometry order: see ``jitter_treads``).
    ``open_risers``: each step box becomes a slab ``tread_thickness`` thick under its top (open risers).
    ``narrow_width`` > 0: each step box is cut to the arm of that width along its axis through the center (four
    arms, nothing between them). Then a floor box under the whole staircase (inside the flat frame): ``pit_depth``
    below the lowest step or platform top when narrow, else one step below it (the bottom of the holes under open
    treads)."""
    geometries = output.geometries
    first = len(geometries) - 4 * num_steps - 1
    steps = [geometry.geom for geometry in geometries[first : first + 4 * num_steps]]
    center = geometries[-1].geom
    lowest_top = min(geom.pos[2] + geom.size[2] for geom in [*steps, center])
    middle = (cfg.size[0] / 2, cfg.size[1] / 2)
    for geom in steps:
        size, pos = list(geom.size), list(geom.pos)
        if open_risers and 2 * size[2] > tread_thickness:
            top = pos[2] + size[2]
            size[2], pos[2] = tread_thickness / 2, top - tread_thickness / 2
        if narrow_width > 0:
            along = 0 if size[0] >= size[1] else 1  # the box's long axis: cut it to the arm crossing it
            size[along], pos[along] = min(size[along], narrow_width / 2), middle[along]
        geom.size, geom.pos = size, pos
    depth = pit_depth if narrow_width > 0 else step_height
    if open_risers or narrow_width > 0:
        inner = (cfg.size[0] - 2 * cfg.border_width, cfg.size[1] - 2 * cfg.border_width)
        floor_top, thickness = lowest_top - depth, 0.2
        floor = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(inner[0] / 2, inner[1] / 2, thickness / 2),
            pos=(middle[0], middle[1], floor_top - thickness / 2),
        )
        geometries.append(TerrainGeometry(geom=floor, color=(0.3, 0.3, 0.3, 1.0)))
    return output


def level_step_height(cfg: BoxPyramidStairsTerrainCfg, difficulty: float) -> float:
    """mjlab's step height of a staircase at ``difficulty``."""
    low, high = cfg.step_height_range
    return low + difficulty * (high - low)


def num_stairs_steps(cfg: BoxPyramidStairsTerrainCfg) -> int:
    """mjlab's step count of a (inverted) pyramid staircase."""
    span = min(cfg.size[0], cfg.size[1]) - 2 * cfg.border_width - cfg.platform_width
    return max(0, int(span / (2 * cfg.step_width)))


@dataclass(kw_only=True)
class _SolidStairs:
    """Mixin over mjlab's pyramid stairs: boxes at least ``min_thickness`` thick and, with ``tread_jitter``, random
    tread depths (``random_treads``), with ``riser_jitter``, random riser heights (``random_risers``); open risers and
    narrow arms: ``open_and_narrow_steps``."""

    min_thickness: float = 0.0
    tread_jitter: float = 0.0
    riser_jitter: float = 0.0
    open_risers: bool = False
    narrow_width: float = 0.0
    tread_thickness: float = 0.05
    pit_depth: float = 1.0

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        output = super().function(difficulty, spec, rng)
        num_steps, step_height = num_stairs_steps(self), level_step_height(self, difficulty)
        if self.tread_jitter > 0:
            output = jitter_treads(output, self, random_treads(num_steps, self.step_width, self.tread_jitter, rng))
        if self.riser_jitter > 0:
            risers = random_risers(num_steps, step_height, self.riser_jitter, rng)
            inverted = isinstance(self, BoxInvertedPyramidStairsTerrainCfg)
            output = jitter_risers(output, num_steps, risers, inverted)
        output = thicken_boxes(output, self.min_thickness)
        if self.open_risers or self.narrow_width > 0:
            output = open_and_narrow_steps(
                output, self, spec, num_steps, step_height, self.open_risers, self.narrow_width, self.tread_thickness,
                self.pit_depth,
            )  # fmt: skip
        return output


@dataclass(kw_only=True)
class SolidPyramidStairsTerrainCfg(_SolidStairs, BoxPyramidStairsTerrainCfg):
    """mjlab's pyramid stairs (walking down) with the options of ``_SolidStairs``."""


@dataclass(kw_only=True)
class SolidInvertedPyramidStairsTerrainCfg(_SolidStairs, BoxInvertedPyramidStairsTerrainCfg):
    """mjlab's inverted pyramid stairs (walking up out of a pit) with the options of ``_SolidStairs``."""


@dataclass(kw_only=True)
class ObstacleTerrainCfg(SubTerrainCfg):
    """An obstacle around the spawn platform, as closed square rings (leaving the platform means crossing it), between
    the platform edge and the crossing line of the staircases; the ground is at z = 0 everywhere else. Its size grows
    with the level (``size_range``):
    ``crate``: a plateau of that height, 0.5 to 1.2 m deep (drawn per level): climb on it, cross it, step down;
    ``blocks``: 0.5 m blocks of random heights in [0, size];
    ``bar``: a bar of that height, 10 cm deep, to step over;
    ``gap``: a trench of that width, 50 cm deep;
    ``slope_up``: the platform is the bottom of a pit, its four sides rise at that angle [degrees] up to the ground;
    ``slope_down``: the platform is raised, four arms of its width go down at that angle [degrees] to the ground (with
    boxes, the corners of a full pyramid cannot be made);
    ``bridge``: four straight bridges of that width, 2 m long, over a void ``void_depth`` deep (the platform is only
    2 m wide here)."""

    kind: str
    size_range: tuple[float, float]
    """Size at the easiest and the hardest level [m], or angle [degrees] for the slopes; linear in between."""
    platform_width: float = 3.0
    border_width: float = 1.0
    void_depth: float = 2.0
    """Deep enough that a robot falling off a bridge cannot land on its feet and go on (its episode must end)."""

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        low, high = self.size_range
        size = low + difficulty * (high - low)
        center_x, center_y = self.size[0] / 2, self.size[1] / 2
        platform, frame, edge = self.platform_width / 2, center_x - self.border_width, center_x
        body, geometries = spec.body("terrain"), []
        orange, gray, dark = (0.85, 0.5, 0.2, 1.0), (0.5, 0.5, 0.55, 1.0), (0.2, 0.2, 0.22, 1.0)

        def box(x: tuple[float, float], y: tuple[float, float], top: float, obstacle: bool, bottom: float = -0.8):
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=((x[1] - x[0]) / 2, (y[1] - y[0]) / 2, (top - bottom) / 2),
                pos=(center_x + (x[0] + x[1]) / 2, center_y + (y[0] + y[1]) / 2, (top + bottom) / 2),
            )
            geometries.append(TerrainGeometry(geom=geom, color=orange if obstacle else gray))

        def ring(inner: float, outer: float, top: float, obstacle: bool, bottom: float = -0.8):
            for sign in (-1.0, 1.0):
                side = tuple(sorted((sign * inner, sign * outer)))
                box((-outer, outer), side, top, obstacle, bottom)
                box(side, (-inner, inner), top, obstacle, bottom)

        def slopes(platform_top: float, angle: float, half_width: float):
            """Four tilted slabs whose top surfaces go from the platform's edge (at ``platform_top``) to the ground
            (z = 0) at the crossing line; ``angle`` > 0: rising away from the platform [rad]."""
            run, half_thickness = frame - platform, 0.15
            for quarter in range(4):
                yaw = quarter * np.pi / 2
                # Box x axis: along the slope, away from the platform; z: its normal. Turn of yaw after -angle about y
                cos_yaw, sin_yaw = np.cos(yaw / 2), np.sin(yaw / 2)
                cos_tilt, sin_tilt = np.cos(-angle / 2), np.sin(-angle / 2)
                # Center of the top surface, moved half the thickness back along the normal
                outward = (platform + frame) / 2 + half_thickness * np.sin(angle)
                height = platform_top / 2 - half_thickness * np.cos(angle)
                geom = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(run / np.cos(angle) / 2, half_width, half_thickness),
                    pos=(center_x + outward * np.cos(yaw), center_y + outward * np.sin(yaw), height),
                    quat=(cos_yaw * cos_tilt, -sin_yaw * sin_tilt, cos_yaw * sin_tilt, sin_yaw * cos_tilt),
                )
                geometries.append(TerrainGeometry(geom=geom, color=orange))

        origin_height = 0.0
        if self.kind in ("slope_up", "slope_down"):
            assert 0 < size < 45, "slopes: angles in degrees"
            angle = np.radians(size)
            rise = (frame - platform) * np.tan(angle)
            if self.kind == "slope_up":
                origin_height = -rise
                slopes(-rise, angle, frame)  # the slabs overlap in the corners: the highest one is the pit's side
                ring(frame, edge, 0.0, False)
            else:
                origin_height = rise
                slopes(rise, -angle, platform)
                box((-edge, edge), (-edge, edge), 0.0, False)
            box((-platform, platform), (-platform, platform), origin_height, False, min(-0.8, origin_height - 0.3))
        elif self.kind == "bridge":
            platform = 1.0
            assert 0 < size <= 2 * platform, "bridge: wider than its platform"
            floor = -self.void_depth
            box((-platform, platform), (-platform, platform), 0.0, False, floor)
            for sign in (-1.0, 1.0):
                side = tuple(sorted((sign * platform, sign * frame)))
                box(side, (-size / 2, size / 2), 0.0, True, -0.2)
                box((-size / 2, size / 2), side, 0.0, True, -0.2)
            ring(frame, edge, 0.0, False, floor)
            box((-edge, edge), (-edge, edge), floor, False, floor - 0.3)
            geometries[-1].color = dark
        elif self.kind == "gap":
            assert platform + size <= frame, "gap: wider than the obstacle's ring"
            box((-platform, platform), (-platform, platform), 0.0, False)
            ring(platform, platform + size, -0.5, True)
            ring(platform + size, edge, 0.0, False)
        else:
            box((-edge, edge), (-edge, edge), 0.0, False)
        if self.kind == "crate":
            ring(platform, platform + rng.uniform(0.5, 1.2), size, True)
        elif self.kind == "bar":
            ring(platform, platform + 0.1, size, True)
        elif self.kind == "blocks":
            block = 0.5
            cells = np.arange(-round(frame / block), round(frame / block))
            for i in cells:
                for j in cells:
                    if max(abs(i + 0.5), abs(j + 0.5)) * block > platform:
                        # At least 1 mm above the ground box: no two coplanar tops
                        top = max(float(rng.uniform(0.0, size)), 1e-3)
                        box((i * block, (i + 1) * block), (j * block, (j + 1) * block), top, True)
        else:
            assert self.kind in OBSTACLES, f"obstacles: one of {OBSTACLES}"
        return TerrainOutput(origin=np.array([center_x, center_y, origin_height]), geometries=geometries)


@dataclass(frozen=True)
class StairsTerrainCfg:
    """Stair terrains and their curriculum."""

    step_height_range: tuple[float, float] = (0.02, 0.16)
    """Step height of the easiest and hardest level [m] (linear in between)."""
    step_width: float = 0.30
    """Tread depth [m] (mean depth with ``tread_jitter``; it sets the step count, int(3 m / step_width))."""
    tread_jitter: float = 0.0
    """Relative half-range of each step's tread depth, drawn once per staircase step (seeded): step_width x U[1 - j,
    1 + j], rescaled so the staircase keeps its extent (same platform, first riser and crossing line). 0: constant."""
    tread_depth_variants: tuple[float, ...] = ()
    """Mean tread depths of the staircase variants [m]. Each level then has one staircase per variant and stair type
    (grid columns: flat, the stairs-up variants, the stairs-down variants); a world on a staircase draws its variant
    at each reset. Each depth is rounded so that a whole number of treads spans the stairs (5 x step_width = 1.5 m:
    7 / 6 / 5 / 4 treads = 21.4 / 25 / 30 / 37.5 cm), which keeps the platform, the first riser and the crossing line;
    ``tread_jitter`` applies around it. (): one staircase of ``step_width`` per type (the stairs columns are named
    ``stairs_up`` / ``stairs_down``, as before)."""
    riser_jitter: float = 0.0
    """Relative half-range of each riser's height, drawn once per staircase step (seeded): the level's step height x
    U[1 - j, 1 + j], rescaled so the staircase keeps its total height (same platform). 0: constant."""
    stair_styles: tuple[str, ...] = ()
    """Styles of the staircases (STAIR_STYLES): each tread depth variant comes in each style (grid columns: flat, then
    per stair type the tread depth variants x the styles); a world on a staircase draws its variant at each reset, so
    the styles share its worlds equally. (): ``closed`` only, with the old column names."""
    tread_thickness: float = 0.05
    """Thickness of the treads of the open-riser styles [m] (an opening of step height - this under each nosing)."""
    narrow_width: float = 2.0
    """Width of the arms of the narrow styles [m]."""
    pit_depth: float = 1.0
    """Depth of the pit on the sides of the narrow arms, below the lowest tread or platform [m]."""
    narrow_heading_gain: float = 1.0
    """Velocity worlds on a narrow staircase start facing one of its arms and their yaw-rate command holds that heading:
    wz = gain x heading error [1/s], within the stair worlds' wz range; their vy command is 0."""
    platform_width: float = 3.0
    """Side of the square platform at the center of a stair sub-terrain (spawn point) [m]."""
    sub_terrain_size: tuple[float, float] = (8.0, 8.0)
    sub_terrain_border: float = 1.0
    """Flat frame around each staircase, at the ground level [m]."""
    num_levels: int = 10
    type_shares: tuple[float, float, float] = (0.2, 0.4, 0.4)
    """Share of the worlds on each terrain type (TERRAIN_TYPES order)."""
    obstacles: tuple[str, ...] = ()
    """Obstacles besides the staircases (OBSTACLES): one terrain type and one grid column each, after the staircases."""
    obstacle_size_ranges: tuple[tuple[float, float], ...] = ()
    """Size of each obstacle of ``obstacles`` at the easiest and hardest level (``ObstacleTerrainCfg``): [m], degrees
    for the slopes. A bridge gets narrower: e.g. (1.2, 0.5)."""
    obstacle_share: float = 0.0
    """Share of the worlds on the obstacles, split equally between them; ``type_shares`` splits the others."""
    outer_border: float = 20.0
    """Flat border around the whole grid [m]: worlds walking off the grid stay on the ground."""
    initial_max_level: int = 1
    """Worlds start on a random level in [0, initial_max_level]."""
    height_resolution: float = 0.02
    """Cell size of the height map [m]."""
    seed: int = 0
    """Seed of the terrain generator (the stair terrains are deterministic)."""
    min_box_thickness: float = 0.3
    """Boxes of the staircases are extended down to at least this thickness [m], top unchanged (0: mjlab's boxes).
    mjlab's stairs-up boxes are one step thick (2 cm at level 0): the feet went past their middle and the contacts
    pushed them down."""
    demote_refusals: bool = True
    """Also move a world one level down when it refused the stairs (see the module docstring). Without it, a policy
    that stops in front of high steps keeps its level and is neither punished nor promoted."""

    @property
    def styles(self) -> tuple[str, ...]:
        """The stair styles (``closed`` without ``stair_styles``)."""
        assert all(style in STAIR_STYLES for style in self.stair_styles), f"stair styles: one of {STAIR_STYLES}"
        return self.stair_styles or ("closed",)

    @property
    def num_variants(self) -> int:
        """Staircases per level and stair type: tread depth variants x styles (variant = depth index x number of
        styles + style index)."""
        return max(1, len(self.tread_depth_variants)) * len(self.styles)

    def narrow_variants(self) -> list[bool]:
        """Whether each variant is a narrow style."""
        return [self.styles[variant % len(self.styles)].startswith("narrow") for variant in range(self.num_variants)]

    @property
    def num_columns(self) -> int:
        """Columns of the grid: flat, the stairs-up variants, the stairs-down variants, then the obstacles."""
        return 1 + 2 * self.num_variants + len(self.obstacles)

    @property
    def type_names(self) -> tuple[str, ...]:
        """Names of the terrain types: TERRAIN_TYPES, then the obstacles."""
        return TERRAIN_TYPES + self.obstacles

    def arm_types(self) -> list[bool]:
        """Whether each type of ``type_names`` is an obstacle of ``ARM_OBSTACLES``."""
        return [name in ARM_OBSTACLES for name in self.type_names]

    def all_type_shares(self) -> tuple[float, ...]:
        """Share of the worlds on each type of ``type_names``."""
        if not self.obstacles:
            return self.type_shares
        stairs_share = (1 - self.obstacle_share) / sum(self.type_shares)
        each = self.obstacle_share / len(self.obstacles)
        return (*(stairs_share * share for share in self.type_shares), *(each for _ in self.obstacles))

    def variant_step_widths(self) -> list[float]:
        """Tread depth of each variant [m] (``tread_depth_variants`` rounded to a whole number of treads), or
        [step_width] without variants."""
        if not self.tread_depth_variants:
            return [self.step_width]
        span = int(self.stairs_span / (2 * self.step_width)) * self.step_width  # treads of step_width: 1.5 m
        # mjlab's tread count is int(stairs_span / (2 x width)): a width a hair below span / n gives exactly n
        return [span / max(1, round(span / depth)) * (1 - 1e-9) for depth in self.tread_depth_variants]

    @property
    def stairs_span(self) -> float:
        """Side of a staircase without its flat frame minus the platform [m] (both sides): 2 x the treads' extent."""
        return self.sub_terrain_size[0] - 2 * self.sub_terrain_border - self.platform_width

    def column(self, terrain_type: torch.Tensor, variant: torch.Tensor) -> torch.Tensor:
        """Grid column (...) of terrain types (``type_names`` index) and variants (...) (staircases only)."""
        stairs_up = TERRAIN_TYPES.index("stairs_up")
        column = torch.where(terrain_type == 0, 0, 1 + (terrain_type - stairs_up) * self.num_variants + variant)
        if not self.obstacles:
            return column
        first = len(TERRAIN_TYPES)
        return torch.where(terrain_type >= first, 1 + 2 * self.num_variants + terrain_type - first, column)

    def entity_cfg(self, flat: bool = False) -> TerrainEntityCfg:
        """mjlab's terrain. ``flat``: the same grid with flat ground in every cell, for a simulation where no world
        walks on it (its collision tests every robot geom against every terrain box, however far)."""
        stairs = {
            "size": self.sub_terrain_size,
            "step_height_range": self.step_height_range,
            "platform_width": self.platform_width,
            "border_width": self.sub_terrain_border,
            "min_thickness": self.min_box_thickness,
            "tread_jitter": self.tread_jitter,
            "riser_jitter": self.riser_jitter,
        }
        flat_share, up_share, down_share = self.type_shares
        widths = self.variant_step_widths()
        styles = self.styles
        assert styles == ("closed",) or self.riser_jitter == 0, "stair styles: no riser jitter"
        # Dict order = column order (``column``): flat, stairs-up variants, stairs-down variants
        sub_terrains = {"flat": BoxFlatTerrainCfg(proportion=flat_share, size=self.sub_terrain_size)}
        for name, kind, share in (
            ("stairs_up", SolidInvertedPyramidStairsTerrainCfg, up_share),
            ("stairs_down", SolidPyramidStairsTerrainCfg, down_share),
        ):
            for index, width in enumerate(widths):
                for style in styles:
                    key = name if not self.tread_depth_variants else f"{name}_{index}"
                    key = key if not self.stair_styles else f"{key}_{style}"
                    sub_terrains[key] = kind(
                        proportion=share / (len(widths) * len(styles)), step_width=width,
                        open_risers=style.endswith("open"),
                        narrow_width=self.narrow_width if style.startswith("narrow") else 0.0,
                        tread_thickness=self.tread_thickness, pit_depth=self.pit_depth, **stairs,
                    )  # fmt: skip
        assert len(self.obstacle_size_ranges) == len(self.obstacles), "obstacles: one size range each"
        for kind, size_range in zip(self.obstacles, self.obstacle_size_ranges, strict=True):
            sub_terrains[kind] = ObstacleTerrainCfg(
                proportion=self.obstacle_share / len(self.obstacles), size=self.sub_terrain_size, kind=kind,
                size_range=size_range, platform_width=self.platform_width, border_width=self.sub_terrain_border,
            )  # fmt: skip
        assert len(sub_terrains) == self.num_columns
        if flat:
            flat_cell = sub_terrains["flat"]
            sub_terrains = {name: dataclasses.replace(flat_cell) for name in sub_terrains}
        generator = TerrainGeneratorCfg(
            seed=self.seed,
            curriculum=True,
            size=self.sub_terrain_size,
            border_width=self.outer_border,
            border_height=1.0,
            num_rows=self.num_levels,
            sub_terrains=sub_terrains,
        )
        return TerrainEntityCfg(
            terrain_type="generator", terrain_generator=generator, max_init_terrain_level=self.initial_max_level
        )

    @property
    def stairs_half_extent(self) -> float:
        """Max-norm distance from the sub-terrain center where the staircase ends (the flat frame starts) [m]."""
        return self.sub_terrain_size[0] / 2 - self.sub_terrain_border

    @property
    def first_step_extent(self) -> float:
        """Max-norm distance from the sub-terrain center of the middle of the first tread [m]."""
        return self.platform_width / 2 + self.step_width / 2

    def step_height(self, level: int) -> float:
        low, high = self.step_height_range
        return low + (high - low) * level / max(self.num_levels - 1, 1)


def center_on_arm(spawn_xy: torch.Tensor, axis: torch.Tensor, spawn_radius: float) -> torch.Tensor:
    """(num_envs, 2) spawn spots in front of a bridge: ``spawn_xy``, drawn within +- ``spawn_radius``, with their offset
    across the arm of heading ``axis`` (num_envs,) [rad] shrunk to +- ``BRIDGE_SPAWN_SIDE``."""
    cos, sin = torch.cos(axis), torch.sin(axis)
    along = cos * spawn_xy[:, 0] + sin * spawn_xy[:, 1]
    across = -sin * spawn_xy[:, 0] + cos * spawn_xy[:, 1]
    across = across * min(1.0, BRIDGE_SPAWN_SIDE / max(spawn_radius, 1e-6))
    return torch.stack((cos * along - sin * across, sin * along + cos * across), -1)


def spawn_on_platform(
    state: State, radius: float, on_arm: torch.Tensor | None = None, on_bridge: torch.Tensor | None = None
) -> tuple[State, torch.Tensor | None]:
    """``state`` (num_envs,) (reference states) moved onto the spawn platform of each world: a random spot within +-
    ``radius``, turned about z to a random heading, at the reference height (the spawn point is on the platform).
    ``on_arm`` (num_envs,): these worlds face one of the four arms (+- 0.15 rad); ``on_bridge`` (num_envs,): and start
    near its center line. Also returns the heading of the arm drawn for each world (num_envs,) [rad] (None without
    ``on_arm``)."""
    num_envs, device = state.base_pos.shape[0], state.base_pos.device
    yaw = torch.empty(num_envs, device=device).uniform_(-math.pi, math.pi)
    axis = None
    if on_arm is not None:
        axis = torch.randint(0, 4, (num_envs,), device=device).float() * (math.pi / 2)
        facing = axis + torch.empty(num_envs, device=device).uniform_(-0.15, 0.15)
        yaw = torch.where(on_arm, facing - heading_angle(state.base_rot), yaw)  # on top of the reference's heading
    cos, sin, zero, one = torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)
    turn = torch.stack((cos, -sin, zero, sin, cos, zero, zero, zero, one), -1).view(num_envs, 3, 3)
    spawn_xy = torch.empty(num_envs, 2, device=device).uniform_(-radius, radius)
    if on_bridge is not None:
        spawn_xy = torch.where(on_bridge.unsqueeze(-1), center_on_arm(spawn_xy, axis, radius), spawn_xy)
    spawned = State(
        base_pos=torch.cat((spawn_xy, state.base_pos[:, 2:3]), -1),
        base_rot=matmul3(turn, state.base_rot),
        base_lin_vel=matvec3(turn, state.base_lin_vel),
        base_ang_vel=matvec3(turn, state.base_ang_vel),
        joint_pos=state.joint_pos,
        joint_vel=state.joint_vel,
    )
    return spawned, axis


class CrossingProgress:
    """How far each world went from its spawn point during its episode, and how far its commands asked it to go: what
    the level curriculum needs (static tensors, updated in place)."""

    def __init__(self, num_envs: int, device: str):
        self.max_extent = torch.zeros(num_envs, device=device)
        """Largest max-norm distance of the base from the spawn point [m] (crossed the stairs)."""
        self.ideal_xy = torch.zeros(num_envs, 2, device=device)
        self.ideal_yaw = torch.zeros(num_envs, device=device)
        self.ideal_max_extent = torch.zeros(num_envs, device=device)
        """An ideal walker following the commands exactly from the episode start (refusals): its position relative to
        the spawn point [m], heading [rad] and largest max-norm distance [m]."""

    def reset(self, mask: torch.Tensor, state: State):
        """New episodes of the worlds where ``mask`` (num_envs,), from ``state``."""
        self.max_extent.masked_fill_(mask, 0.0)
        self.ideal_xy.copy_(torch.where(mask.unsqueeze(-1), state.base_pos[:, :2], self.ideal_xy))
        self.ideal_yaw.copy_(torch.where(mask, heading_angle(state.base_rot), self.ideal_yaw))
        self.ideal_max_extent.masked_fill_(mask, 0.0)

    def advance(self, next_state: State, command: torch.Tensor):
        """One control step to ``next_state`` under ``command`` (num_envs, 3)."""
        torch.maximum(self.max_extent, next_state.base_pos[:, :2].abs().amax(-1), out=self.max_extent)
        self.advance_ideal_walker(command)

    def advance_ideal_walker(self, command: torch.Tensor):
        """One control step of the ideal walker: (vx, vy) in its heading frame, then the yaw rate."""
        cos, sin = torch.cos(self.ideal_yaw), torch.sin(self.ideal_yaw)
        vx, vy, wz = command.unbind(-1)
        self.ideal_xy += CONTROL_DT * torch.stack((cos * vx - sin * vy, sin * vx + cos * vy), -1)
        self.ideal_yaw += CONTROL_DT * wz
        torch.maximum(self.ideal_max_extent, self.ideal_xy.abs().amax(-1), out=self.ideal_max_extent)

    def crossed(self, cfg: StairsTerrainCfg) -> torch.Tensor:
        """(num_envs,) the base went past the end of the staircase."""
        return self.max_extent > cfg.stairs_half_extent

    def refused(self, cfg: StairsTerrainCfg, timed_out: torch.Tensor) -> torch.Tensor:
        """(num_envs,) episodes that timed out with the base never past the first tread although the ideal walker
        crossed the staircase."""
        asked_to_cross = self.ideal_max_extent > cfg.stairs_half_extent
        return timed_out & asked_to_cross & (self.max_extent < cfg.first_step_extent)


def terrain_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Geoms of the body named ``terrain`` (mjlab's terrain entity)."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    assert body >= 0, "no terrain body"
    return np.nonzero(model.geom_bodyid == body)[0]


def terrain_height_map(model: mujoco.MjModel, resolution: float) -> HeightMap:
    return HeightMap.from_model(model, terrain_geoms(model), resolution)


class TerrainCurriculum:
    """Terrain level and type of each world, and its spawn point (= its environment origin).

    ``env_origins`` is the simulator's tensor (mjlab's scene): it is updated in place, so the simulator's state reads
    and resets follow the moved worlds.
    """

    def __init__(self, cfg: StairsTerrainCfg, terrain_origins: torch.Tensor, level: torch.Tensor,
                 terrain_type: torch.Tensor, env_origins: torch.Tensor, managed: torch.Tensor | None = None,
                 unmanaged_origin: torch.Tensor | None = None):  # fmt: skip
        """``terrain_origins`` (num_levels, num_columns, 3) spawn points (``StairsTerrainCfg.column``); ``level``,
        ``terrain_type`` (num_envs,) the initial assignment (types by share, levels random up to
        ``initial_max_level``); each world on a staircase draws its variant (``tread_depth_variants``) now and at each
        move. ``managed`` (num_envs,): the worlds on the stair grid (None: all); the others stay at
        ``unmanaged_origin`` (3,)."""
        self.cfg = cfg
        self.terrain_origins = terrain_origins
        assert terrain_origins.shape[1] == cfg.num_columns, "terrain origins: not this grid's columns"
        self.num_levels = terrain_origins.shape[0]
        self.level = level.clone()
        self.terrain_type = terrain_type.clone()
        # Without variants: no draw, the random stream stays as before
        self.variant = torch.randint_like(level, cfg.num_variants) if cfg.num_variants > 1 else torch.zeros_like(level)
        """(num_envs,) staircase variant of each world (0 without variants; ignored on flat)."""
        self.env_origins = env_origins
        self.managed = managed
        if managed is None:
            self.env_origins.copy_(self.origin(self.level))
        else:
            self.env_origins.copy_(torch.where(managed.unsqueeze(-1), self.origin(self.level), unmanaged_origin))
        self.step_heights = torch.tensor(
            [cfg.step_height(level) for level in range(self.num_levels)], device=level.device
        )
        """(num_levels,) step height of each level [m]."""

    def update(self, mask: torch.Tensor, move_up: torch.Tensor, move_down: torch.Tensor,
               easier: torch.Tensor | None = None):  # fmt: skip
        """Move the worlds where ``mask`` (num_envs,): one level up where ``move_up``, else down where ``move_down``
        (floored at 0); past the last level: a random level. ``easier`` (num_envs,): these worlds spawn on a random
        level up to their own, which they keep. Fixed-size masked update (no host sync)."""
        if self.managed is not None:
            mask = mask & self.managed
        level = self.level + (mask & move_up).long() - (mask & move_down & ~move_up).long()
        random_level = torch.randint_like(level, self.num_levels)
        level = torch.where(level >= self.num_levels, random_level, level.clamp(min=0))
        self.level.copy_(level)
        if self.cfg.num_variants > 1:  # a new staircase variant at each reset
            self.variant.copy_(torch.where(mask, torch.randint_like(level, self.cfg.num_variants), self.variant))
        if easier is not None:
            random_easier = (torch.rand(level.shape, device=level.device) * (level + 1)).long().clamp(max=level)
            level = torch.where(easier, random_easier, level)
        self.env_origins.copy_(torch.where(mask.unsqueeze(-1), self.origin(level), self.env_origins))

    def origin(self, level: torch.Tensor) -> torch.Tensor:
        """(num_envs, 3) spawn point of each world's sub-terrain at ``level`` (its type and variant)."""
        return self.terrain_origins[level, self.cfg.column(self.terrain_type, self.variant)]

    def mean_level(self, terrain_type: str) -> torch.Tensor:
        """Mean level of the worlds on ``terrain_type`` (one of ``StairsTerrainCfg.type_names``; device scalar)."""
        on_type = self.terrain_type == self.cfg.type_names.index(terrain_type)
        if self.managed is not None:
            on_type = on_type & self.managed
        on_type = on_type.float()
        return (self.level.float() * on_type).sum() / on_type.sum().clamp(min=1)


# ---------------------------------------------------------------------------------------------- world-model training
@dataclass(frozen=True)
class TerrainCfg:
    """Stair terrains of the world-model training (``--use-terrain``): the velocity worlds walk on the stair grid (with
    its level curriculum), the tracking worlds on the flat border beside it. The world model and the velocity critic
    see the exact height scan, the velocity encoder the noisy one."""

    stairs: StairsTerrainCfg = StairsTerrainCfg(outer_border=24.0)
    """Stair grid and its curriculum (``type_shares``: shares of the velocity worlds on flat / up / down). The outer
    border holds the scenes of the clips on terrain (``clip_spacing``)."""
    height_scan: HeightScanCfg = HeightScanCfg()
    """Scan of the world model, the velocity critic and the velocity encoder."""
    scan_noise: ScanNoiseCfg = ScanNoiseCfg(max_delay_steps=0)
    """Errors of the velocity encoder's scan (deployment: motion-capture pose); no delay (not implemented)."""
    spawn_radius: float = 0.5
    """Velocity episodes start in a square of this half-side around the spawn point of their sub-terrain [m]."""
    stairs_command_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    """Ranges of the random commands of the velocity worlds on a staircase: vx, vy [m/s] (heading frame), wz [rad/s]
    (e.g. 0.2 0.6 -0.1 0.1 -0.3 0.3). None: the velocity task's range. The
    flat worlds and the encoder's command normalization keep the task's range."""
    free_command_share: float = 0.0
    """Share of the episodes on a staircase or an obstacle with free commands (``free_command_range``): they go in every
    direction and stop, on the obstacle too. Half of them first walk with a command of ``stairs_command_range`` for 2
    to 5 s, to get on the obstacle. They do not move the world's level and spawn on a random level up to it (crossing
    tells nothing about such commands). 0: none."""
    free_command_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.4, 0.6), (-0.3, 0.3), (-0.8, 0.8),
    )  # fmt: skip
    """Ranges of the free commands: vx, vy [m/s], wz [rad/s]."""
    free_command_steps: int = 100
    """Control steps between two free commands."""
    free_stand_probability: float = 0.2
    """Share of the free commands that are zero: stop, on a staircase too."""
    scene_share: float = 0.0
    """Share of the velocity worlds that play the clips on terrain on their scenes instead of
    walking on the stair grid: each episode starts at an upright frame of such a clip, at its scene's origin, follows
    the clip's reference command (latent alignment to the tracking latent, on terrain) and ends with the clip. These
    worlds are out of the level curriculum and of ``type_shares`` (which split the other velocity worlds). 0: none."""
    clip_spacing: float = 4.0
    """Distance between the scenes of two clips on terrain [m]: they stand in a grid on the flat border opposite the
    tracking point; a tracking world playing such a clip stands at its scene's origin."""

    def tracking_origin(self) -> tuple[float, float, float]:
        """Point of the flat outer border (top at z = 0) where every tracking world stands: halfway across the border,
        beside the middle of the grid (mjlab centers the grid on the world origin, levels along x, types along y)."""
        stairs = self.stairs
        grid_half_width = stairs.num_columns * stairs.sub_terrain_size[1] / 2
        return (0.0, -(grid_half_width + stairs.outer_border / 2), 0.0)

    def clip_scene_origins(self, num_scenes: int) -> np.ndarray:
        """(num_scenes, 3) origins of the clip scenes: a grid of ``clip_spacing`` on the flat outer border on the +y
        side of the stair grid (the tracking point is on the -y side), 2 m from its edges."""
        stairs = self.stairs
        half_x = stairs.num_levels * stairs.sub_terrain_size[0] / 2 + stairs.outer_border - 2.0  # levels along x
        y_low = stairs.num_columns * stairs.sub_terrain_size[1] / 2 + 2.0  # grid columns along y
        y_high = y_low + stairs.outer_border - 4.0
        x = np.arange(-half_x, half_x + 1e-6, self.clip_spacing)
        y = np.arange(y_low, y_high + 1e-6, self.clip_spacing)
        assert num_scenes <= len(x) * len(y), (
            f"{num_scenes} clip scenes, room for {len(x) * len(y)}: lower clip_spacing or raise outer_border"
        )
        row, column = np.divmod(np.arange(num_scenes), len(x))
        return np.stack((x[column], y[row], np.zeros(num_scenes)), -1)


def types_by_share(num: int, shares: tuple[float, ...], device: str) -> torch.Tensor:
    """(num,) terrain types in blocks of the given shares (rounded, the last block takes the rest)."""
    counts = [round(num * share / sum(shares)) for share in shares[:-1]]
    counts.append(num - sum(counts))
    return torch.repeat_interleave(torch.arange(len(shares), device=device), torch.tensor(counts, device=device))
