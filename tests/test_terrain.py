"""Stair terrains: height map against MuJoCo ray casts, lookups and files, spawn points, curriculum."""

import mujoco
import numpy as np
import pytest
import torch
from conftest import DEVICE
from mjlab.scene import Scene, SceneCfg

from stairs_from_flat_ground.core.height_map import HeightMap
from stairs_from_flat_ground.sim.terrain import TERRAIN_TYPES, StairsTerrainCfg, TerrainCurriculum, terrain_height_map

CFG = StairsTerrainCfg(num_levels=4, outer_border=2.0)


@pytest.fixture(scope="module")
def scene():
    return Scene(SceneCfg(num_envs=8, env_spacing=0.0, terrain=CFG.entity_cfg()), device="cpu")


@pytest.fixture(scope="module")
def model(scene) -> mujoco.MjModel:
    return scene.compile()


@pytest.fixture(scope="module")
def height_map(model) -> HeightMap:
    return terrain_height_map(model, CFG.height_resolution)


def test_height_map_matches_ray_casts(model, height_map):
    """At cell centers, the map holds the height a vertical ray cast from above hits (void where it hits nothing)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rng = np.random.default_rng(0)
    heights = height_map.heights.numpy()
    geom = np.zeros(1, np.int32)
    mismatches = 0
    num = 5000
    for i, j in zip(rng.integers(0, height_map.num_x, num), rng.integers(0, height_map.num_y, num), strict=True):
        x = height_map.origin[0] + (i + 0.5) * height_map.resolution
        y = height_map.origin[1] + (j + 0.5) * height_map.resolution
        distance = mujoco.mj_ray(model, data, np.array([x, y, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geom)
        expected = 5.0 - distance if distance >= 0 else height_map.void_height
        mismatches += abs(expected - heights[i, j]) > 1e-5
    assert mismatches <= num * 1e-3  # a cell center exactly on a box edge


def test_height_map_lookup_and_file(height_map, tmp_path):
    """A point gets the height of the cell holding it; outside the grid: the void height; the file round-trips."""
    on_device = height_map.to(DEVICE)
    resolution = height_map.resolution
    i, j = 123, 456
    corner = torch.tensor(height_map.origin) + torch.tensor([i, j]) * resolution
    points = torch.stack((corner + 0.001, corner + resolution - 0.001, torch.tensor([-1e4, 0.0]))).to(DEVICE)
    expected = height_map.heights[i, j].item()
    assert on_device.height(points).tolist() == pytest.approx([expected, expected, height_map.void_height])
    height_map.save(str(tmp_path / "map.npz"))
    loaded = HeightMap.load(str(tmp_path / "map.npz"), DEVICE)
    assert torch.equal(loaded.heights, on_device.heights)
    assert (loaded.origin, loaded.resolution, loaded.void_height) == (
        height_map.origin,
        height_map.resolution,
        height_map.void_height,
    )


def test_spawn_points(scene, height_map):
    """Spawn points lie on the terrain: flat at 0, the stairs' pit (up) / top platform (down) one step below / above
    the last step: (num_steps + 1) x the level's step height."""
    origins = scene.terrain.terrain_origins.cpu()
    assert origins.shape == (CFG.num_levels, len(TERRAIN_TYPES), 3)
    num_steps = int((CFG.sub_terrain_size[0] - 2 * CFG.sub_terrain_border - CFG.platform_width) / (2 * CFG.step_width))
    for level in range(CFG.num_levels):
        rise = (num_steps + 1) * CFG.step_height(level)
        expected = [0.0, -rise, rise]
        assert origins[level, :, 2].tolist() == pytest.approx(expected, abs=1e-6)
        assert height_map.height(origins[level, :, :2]).tolist() == pytest.approx(expected, abs=1e-6)


def test_curriculum():
    """Masked moves: up, down (floored at 0), random level past the last; the origins follow, other worlds unchanged."""
    num_levels, num_types = 4, len(TERRAIN_TYPES)
    origins = torch.arange(num_levels * num_types * 3, dtype=torch.float, device=DEVICE).view(num_levels, num_types, 3)
    level = torch.tensor([0, 1, 2, 3, 0, 1], device=DEVICE)
    terrain_type = torch.tensor([0, 1, 2, 1, 2, 0], device=DEVICE)
    env_origins = torch.zeros(6, 3, device=DEVICE)
    curriculum = TerrainCurriculum(CFG, origins, level, terrain_type, env_origins)
    assert torch.equal(env_origins, origins[level, terrain_type])
    mask = torch.tensor([True, True, True, True, True, False], device=DEVICE)
    move_up = torch.tensor([True, False, False, True, False, True], device=DEVICE)
    move_down = torch.tensor([False, True, False, False, True, True], device=DEVICE)
    curriculum.update(mask, move_up, move_down)
    new_level = curriculum.level.tolist()
    assert new_level[:3] == [1, 0, 2] and new_level[4:] == [0, 1]
    assert 0 <= new_level[3] < num_levels  # past the last level: random
    assert torch.equal(env_origins, origins[curriculum.level, terrain_type])
    assert curriculum.step_heights.tolist() == pytest.approx([CFG.step_height(level) for level in range(num_levels)])


def test_stairs_half_extent(height_map, scene):
    """The staircase ends at stairs_half_extent from the spawn point (curriculum's crossing line): the ground level
    just beyond it, one step height away just inside it."""
    origins = scene.terrain.terrain_origins.cpu()
    extent = CFG.stairs_half_extent
    for level in (3, CFG.num_levels - 1):
        for t in (1, 2):  # stairs_up, stairs_down
            for direction in ((1.0, 0.0), (0.0, -1.0), (0.7071, 0.7071)):
                d = torch.tensor(direction)
                d = d / d.abs().max()  # max-norm 1
                outside = height_map.height((origins[level, t, :2] + (extent + 0.1) * d).unsqueeze(0))
                inside = height_map.height((origins[level, t, :2] + (extent - 0.1) * d).unsqueeze(0))
                assert outside.item() == pytest.approx(0.0, abs=1e-6)
                assert abs(inside.item() - outside.item()) == pytest.approx(CFG.step_height(level), abs=1e-6)


def test_stair_boxes_are_thick(model):
    """Every stair box is at least ``min_box_thickness`` thick; the top surfaces are mjlab's (thin boxes let the feet
    pass their middle, and the contact then pushed them down)."""
    terrain = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    boxes = (model.geom_bodyid == terrain) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
    assert (2 * model.geom_size[boxes, 2] >= CFG.min_box_thickness - 1e-6).all()
    thin_cfg = StairsTerrainCfg(num_levels=4, outer_border=2.0, min_box_thickness=0.0)
    thin = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=thin_cfg.entity_cfg()), device="cpu").compile()
    assert (2 * thin.geom_size[boxes, 2] < 0.03).any()  # mjlab's level-0 boxes: 2 cm

    def tops(m):
        return np.sort(m.geom_pos[boxes, 2] + m.geom_size[boxes, 2])

    np.testing.assert_allclose(tops(model), tops(thin), atol=1e-6)


def test_tread_jitter():
    """With ``tread_jitter`` every staircase has random tread depths, the same along x and y (square rings), within
    the jitter range up to the rescaling, and the same extent: first riser at the platform edge, last at the crossing
    line."""
    jitter = 0.25
    cfg = StairsTerrainCfg(num_levels=4, outer_border=2.0, tread_jitter=jitter)
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    origins = scene.terrain.terrain_origins.cpu().numpy()
    geom = np.zeros(1, np.int32)
    distances = np.arange(0.0, 3.3, 0.002)

    def risers(origin: np.ndarray, direction: np.ndarray, step_height: float) -> np.ndarray:
        """Distances from the origin where the terrain height jumps by about one step height."""
        heights = np.array([
            5.0 - mujoco.mj_ray(model, data, np.array([*(origin[:2] + d * direction), 5.0]),
                                np.array([0.0, 0.0, -1.0]), None, 1, -1, geom)
            for d in distances
        ])  # fmt: skip
        jumps = np.nonzero(np.abs(np.diff(heights)) > step_height / 2)[0]
        return distances[jumps] + 0.001

    num_steps = int(1.5 / cfg.step_width)
    all_treads = []
    for level in (1, 3):
        for terrain_type in (1, 2):  # stairs_up, stairs_down
            per_direction = [
                risers(origins[level, terrain_type], np.array(direction), cfg.step_height(level))
                for direction in ((1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))
            ]
            for edges in per_direction:
                assert len(edges) == num_steps + 1
                np.testing.assert_allclose(edges, per_direction[0], atol=0.003)
            edges = per_direction[0]
            assert edges[0] == pytest.approx(cfg.platform_width / 2, abs=0.003)
            assert edges[-1] == pytest.approx(cfg.stairs_half_extent, abs=0.003)
            all_treads.append(np.diff(edges))
    treads = np.concatenate(all_treads)
    assert treads.std() > 0.02  # not the constant 0.30
    rescale_margin = 1.5  # the rescaling to the fixed extent widens the range a little
    assert (np.abs(treads / cfg.step_width - 1) < jitter * rescale_margin).all()


def _profile(model: mujoco.MjModel, origin: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast terrain heights every 2 mm from ``origin`` along ``direction`` up to 3.3 m: (distances, heights). A ray
    exactly on the seam of two boxes can miss both: it takes the previous height."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geom = np.zeros(1, np.int32)
    distances = np.arange(0.0, 3.3, 0.002)
    heights = []
    for d in distances:
        hit = mujoco.mj_ray(model, data, np.array([*(origin[:2] + d * direction), 5.0]), np.array([0.0, 0.0, -1.0]),
                            None, 1, -1, geom)  # fmt: skip
        heights.append(5.0 - hit if hit >= 0 else heights[-1])
    return distances, np.array(heights)


def test_riser_jitter():
    """With ``riser_jitter`` the risers of a staircase differ, within the jitter range up to the rescaling, and the
    staircase keeps its total height (platform) and its treads."""
    jitter = 0.25
    cfg = StairsTerrainCfg(num_levels=4, outer_border=2.0, riser_jitter=jitter)
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    origins = scene.terrain.terrain_origins.cpu().numpy()
    num_steps = int(1.5 / cfg.step_width)
    all_risers = []
    for level in (1, 3):
        step_height = cfg.step_height(level)
        for terrain_type in (1, 2):  # stairs_up, stairs_down
            distances, heights = _profile(model, origins[level, terrain_type], np.array((1.0, 0.0)))
            jumps = np.nonzero(np.abs(np.diff(heights)) > step_height * (1 - jitter) * 0.5)[0]
            assert len(jumps) == num_steps + 1
            # Treads unchanged: risers at the platform edge + k x step_width
            np.testing.assert_allclose(distances[jumps] + 0.001, 1.5 + cfg.step_width * np.arange(num_steps + 1),
                                       atol=0.003)  # fmt: skip
            risers = np.abs(np.diff(heights)[jumps])
            # Platform at (num_steps + 1) x step_height from the ground (sign: down for the pit, up for the pyramid)
            assert risers.sum() == pytest.approx((num_steps + 1) * step_height, abs=1e-3)
            all_risers.append(risers / step_height)
    risers = np.concatenate(all_risers)
    assert risers.std() > 0.03  # not constant
    assert (np.abs(risers - 1) < jitter * 1.5).all()


def test_tread_depth_variants():
    """``tread_depth_variants``: one staircase per variant and stair type (columns flat, ups, downs), each with a whole
    number of equal treads spanning the same 1.5 m (platform edge to crossing line); the curriculum places each world
    on the column of its type and variant and redraws the variant of the moved worlds only."""
    cfg = StairsTerrainCfg(num_levels=2, outer_border=2.0, tread_depth_variants=(0.22, 0.25, 0.30, 0.37))
    assert cfg.num_variants == 4 and cfg.num_columns == 9
    widths = cfg.variant_step_widths()
    np.testing.assert_allclose(widths, [1.5 / 7, 1.5 / 6, 1.5 / 5, 1.5 / 4], rtol=1e-6)
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    origins = scene.terrain.terrain_origins.cpu().numpy()
    assert origins.shape[1] == cfg.num_columns
    step_height = cfg.step_height(1)
    for terrain_type in (1, 2):
        for variant, width in enumerate(widths):
            column = int(cfg.column(torch.tensor(terrain_type), torch.tensor(variant)))
            distances, heights = _profile(model, origins[1, column], np.array((0.0, 1.0)))
            jumps = np.nonzero(np.abs(np.diff(heights)) > step_height / 2)[0]
            num_steps = round(1.5 / width)
            assert len(jumps) == num_steps + 1
            np.testing.assert_allclose(distances[jumps] + 0.001, 1.5 + width * np.arange(num_steps + 1), atol=0.003)
    # Curriculum: origin of (level, type, variant); moved worlds redraw their variant, the others keep it
    grid = torch.arange(2 * cfg.num_columns * 3, dtype=torch.float).view(2, cfg.num_columns, 3)
    level = torch.tensor([0, 1, 1, 0] * 8)
    terrain_type = torch.tensor([0, 1, 2, 2] * 8)
    env_origins = torch.zeros(32, 3)
    curriculum = TerrainCurriculum(cfg, grid, level, terrain_type, env_origins)
    assert len(set(curriculum.variant.tolist())) > 1
    assert torch.equal(env_origins, grid[level, cfg.column(terrain_type, curriculum.variant)])
    assert (cfg.column(terrain_type, curriculum.variant)[terrain_type == 0] == 0).all()
    before = curriculum.variant.clone()
    mask = torch.arange(32) < 16
    curriculum.update(mask, torch.zeros(32, dtype=torch.bool), torch.zeros(32, dtype=torch.bool))
    assert torch.equal(curriculum.variant[~mask], before[~mask])
    assert torch.equal(env_origins, grid[curriculum.level, cfg.column(terrain_type, curriculum.variant)])


@pytest.mark.parametrize("tread_jitter", [0.0, 0.3])
def test_open_styles_keep_tread_jitter(tread_jitter):
    """Open and narrow staircases with ``tread_jitter``: the treads of one staircase have different depths, with no
    gap between two treads, and the staircase keeps its extent."""
    cfg = StairsTerrainCfg(
        num_levels=4, outer_border=2.0, tread_jitter=tread_jitter, stair_styles=("open", "narrow_open")
    )
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    origins = scene.terrain.terrain_origins.cpu().numpy()
    level, step_height = 3, cfg.step_height(3)
    num_steps = int(1.5 / cfg.step_width)
    for column in range(1, cfg.num_columns):
        off_seams = np.array((0.0007, 0.0, 0.0))  # a ray exactly on a seam of two slabs goes down to the floor
        distances, heights = _profile(model, origins[level, column] + off_seams, np.array((1.0, 0.0)))
        jumps = np.nonzero(np.abs(np.diff(heights)) > step_height / 2)[0]
        assert len(jumps) == num_steps + 1  # one jump per riser: no hole between two treads
        # All the jumps go the same way, by one step height
        np.testing.assert_allclose(np.abs(np.diff(heights)[jumps]), step_height, atol=1e-3)
        assert len(set(np.sign(np.diff(heights)[jumps]))) == 1
        treads = np.diff(distances[jumps])
        assert treads.sum() == pytest.approx(1.5, abs=0.005)
        assert (np.ptp(treads) > 0.03) == (tread_jitter > 0)


def test_stair_styles():
    """``stair_styles``: the open-riser staircase looks like the closed one from above, but a horizontal ray just
    above a tread goes under the next tread (no riser); the narrow one keeps its arms and has a pit beside them."""
    cfg = StairsTerrainCfg(num_levels=4, outer_border=2.0, stair_styles=("closed", "open", "narrow_open"))
    assert cfg.num_variants == 3 and cfg.num_columns == 7
    assert cfg.narrow_variants() == [False, False, True]
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    origins = scene.terrain.terrain_origins.cpu().numpy()
    level, step_height = 3, cfg.step_height(3)
    geom = np.zeros(1, np.int32)

    def column(terrain_type, variant):
        return int(cfg.column(torch.tensor(terrain_type), torch.tensor(variant)))

    def height_at(xy):
        hit = mujoco.mj_ray(model, data, np.array([*xy, 5.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geom)
        return 5.0 - hit

    for terrain_type in (1, 2):
        closed, opened, narrow = (origins[level, column(terrain_type, variant)] for variant in range(3))
        off_seams = np.array((0.001, 0.0, 0.0))  # a ray exactly on a seam of two slabs goes down to the floor
        _, closed_heights = _profile(model, closed + off_seams, np.array((1.0, 0.0)))
        _, open_heights = _profile(model, opened + off_seams, np.array((1.0, 0.0)))
        _, narrow_heights = _profile(model, narrow + off_seams, np.array((1.0, 0.0)))
        np.testing.assert_allclose(open_heights - opened[2], closed_heights - closed[2], atol=1e-6)
        np.testing.assert_allclose(narrow_heights - narrow[2], closed_heights - closed[2], atol=1e-6)
        # Beside the arm (1.5 m off its axis, on the steps' span): the pit
        beside = height_at(narrow[:2] + np.array((2.0, 1.5)))
        assert beside < closed_heights.min() - 0.8  # 1 m below the lowest step top (the frame can be lower)
        assert height_at(narrow[:2] + np.array((2.0, 0.5))) > beside + 0.5
    # Stairs up: a horizontal ray 2 cm above the tread before a riser, toward it
    for variant, blocked in ((0, True), (1, False)):
        origin = origins[level, column(1, variant)]
        distances, heights = _profile(model, origin, np.array((1.0, 0.0)))
        riser = np.nonzero(np.diff(heights) > step_height / 2)[0][1]  # the second riser (the first one: platform)
        start = np.array([origin[0] + distances[riser] - 0.05, origin[1], heights[riser] + 0.02])
        hit = mujoco.mj_ray(model, data, start, np.array([1.0, 0.0, 0.0]), None, 1, -1, geom)
        assert (0 < hit < 0.06) if blocked else (hit < 0 or hit > 0.3), (variant, hit)


def test_obstacles():
    """``obstacles``: one column per kind after the staircases, the ground at the spawn point and beyond the crossing
    line, the obstacle of the level's size between them in every direction."""
    obstacles = ("crate", "blocks", "bar", "gap")
    ranges = ((0.05, 0.35), (0.05, 0.35), (0.03, 0.20), (0.05, 0.35))
    cfg = StairsTerrainCfg(
        num_levels=3, outer_border=2.0, stair_styles=("open", "narrow_open"), obstacles=obstacles,
        obstacle_size_ranges=ranges, obstacle_share=0.4,
    )  # fmt: skip
    assert cfg.num_columns == 9 and cfg.type_names == (*TERRAIN_TYPES, *obstacles)
    np.testing.assert_allclose(cfg.all_type_shares(), [0.12, 0.24, 0.24, 0.1, 0.1, 0.1, 0.1])
    types = torch.arange(7)
    assert cfg.column(types, torch.ones(7, dtype=torch.long)).tolist() == [0, 2, 4, 5, 6, 7, 8]
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    origins = scene.terrain.terrain_origins.cpu().numpy()
    heights_map = terrain_height_map(model, cfg.height_resolution)
    for level in range(cfg.num_levels):
        for index, (kind, (low, high)) in enumerate(zip(obstacles, ranges, strict=True)):
            size = low + (high - low) * level / 2
            origin = origins[level, 5 + index]
            assert origin[2] == 0.0
            for direction in ((1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)):
                off_seams = np.array((0.013, 0.013, 0.0))  # not on the seam of two boxes
                distances, heights = _profile(model, origin + off_seams, np.array(direction))
                ring = (distances > 1.52) & (distances < 2.98)
                np.testing.assert_allclose(heights[distances < 1.48], 0.0, atol=1e-6)
                np.testing.assert_allclose(heights[distances > 3.02], 0.0, atol=1e-6)
                if kind == "gap":
                    assert heights[ring].min() == pytest.approx(-0.5, abs=1e-6)
                    assert 0.002 * (heights < -0.1).sum() == pytest.approx(size, abs=0.005)
                elif kind == "blocks":
                    assert 0 < heights[ring].max() <= size + 1e-6 and len(set(heights[ring].round(4))) == 3
                else:
                    assert heights[ring].max() == pytest.approx(size, abs=1e-6)
                    depth = 0.002 * (heights > size / 2).sum()
                    assert depth == pytest.approx(0.1, abs=0.005) if kind == "bar" else 0.49 < depth < 1.21
                # The policy's height map sees it
                xy = torch.tensor(origin[:2] + 1.524 * np.array(direction) + 0.013, dtype=torch.float)
                assert heights_map.height(xy).item() == pytest.approx(heights[762], abs=1e-5)


def test_slopes_and_bridge():
    """The slopes go from the platform to the ground at the level's angle, without a step at either end, in the four
    directions (up: in the corners too); a bridge of the level's width crosses a deep void; the height map agrees with
    the ray casts and marks the slopes."""
    kinds, ranges = ("slope_up", "slope_down", "bridge"), ((5.0, 20.0), (5.0, 20.0), (1.2, 0.5))
    cfg = StairsTerrainCfg(
        num_levels=3, outer_border=2.0, obstacles=kinds, obstacle_size_ranges=ranges, obstacle_share=0.3
    )
    assert cfg.arm_types() == [False, False, False, False, True, True]
    scene = Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg()), device="cpu")
    model = scene.compile()
    origins = scene.terrain.terrain_origins.cpu().numpy()
    height_map = terrain_height_map(model, cfg.height_resolution)
    test_height_map_matches_ray_casts(model, height_map)
    directions = np.array(((1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)))
    for level in range(cfg.num_levels):
        up, down, bridge = origins[level, 3:]
        angle = np.radians(5.0 + 15.0 * level / 2)
        for origin, sign in ((up, 1.0), (down, -1.0)):
            assert origin[2] == pytest.approx(-sign * 1.5 * np.tan(angle), abs=1e-6)
            for direction in directions:
                distances, heights = _profile(model, origin + np.array((0.013, 0.013, 0.0)), direction)
                position = distances + 0.013 * direction.sum()
                expected = origin[2] + sign * np.tan(angle) * np.clip(position - 1.5, 0.0, 1.5)
                np.testing.assert_allclose(heights, expected, atol=2e-3)
                xy = torch.tensor(origin[:2] + 2.25 * direction + 0.013, dtype=torch.float)
                assert height_map.on_slope(xy) and not height_map.on_slope(xy + 1.5 * torch.tensor(direction).float())
        corner = torch.tensor(up[:2] + np.array((2.0, 2.6)), dtype=torch.float)  # the farther side sets the height
        assert height_map.height(corner).item() == pytest.approx(up[2] + 1.1 * np.tan(angle), abs=0.01)
        width = 1.2 - 0.7 * level / 2
        for direction in directions:
            side = np.array((-direction[1], direction[0]))
            across = np.arange(-1.5, 1.5, 0.02) + 0.003
            xy = torch.tensor(bridge[:2] + 2.0 * direction + across[:, None] * side, dtype=torch.float)
            heights = height_map.height(xy).numpy()
            assert 0.02 * (heights == 0).sum() == pytest.approx(width, abs=0.041)
            assert heights[np.abs(across) > width / 2 + 0.03] == pytest.approx(-2.0, abs=1e-5)
            _, along = _profile(model, bridge + np.array((0.013, 0.013, 0.0)), direction)
            np.testing.assert_allclose(along, 0.0, atol=1e-6)


def test_curriculum_easier_spawn():
    """``easier`` worlds spawn on a random level up to their own, and keep their level."""
    num = 400
    origins = torch.arange(4 * 3 * 3, dtype=torch.float).view(4, 3, 3)
    level, terrain_type = torch.full((num,), 2), torch.ones(num, dtype=torch.long)
    env_origins = torch.zeros(num, 3)
    curriculum = TerrainCurriculum(CFG, origins, level, terrain_type, env_origins)
    easier, none = torch.arange(num) < 300, torch.zeros(num, dtype=torch.bool)
    curriculum.update(torch.ones(num, dtype=torch.bool), none, none, easier=easier)
    assert (curriculum.level == 2).all()
    spawn_level = (env_origins.unsqueeze(1) == origins[:, 1]).all(-1).long().argmax(1)
    assert (spawn_level[~easier] == 2).all() and set(spawn_level[easier].tolist()) == {0, 1, 2}


def test_flat_grid():
    """``entity_cfg(flat=True)``: one flat box per cell, the same cells and the same ground around them."""
    cfg = StairsTerrainCfg(num_levels=3, outer_border=2.0, obstacles=("crate",), obstacle_size_ranges=((0.1, 0.3),))
    stairs, flat = (
        Scene(SceneCfg(num_envs=1, env_spacing=0.0, terrain=cfg.entity_cfg(flat=flat)), device="cpu")
        for flat in (False, True)
    )
    stairs_origins, flat_origins = stairs.terrain.terrain_origins, flat.terrain.terrain_origins
    assert torch.equal(stairs_origins[..., :2], flat_origins[..., :2]) and torch.all(flat_origins[..., 2] == 0)
    stairs_map, flat_map = (terrain_height_map(scene.compile(), 0.1) for scene in (stairs, flat))
    assert stairs_map.heights.shape == flat_map.heights.shape and stairs_map.origin == flat_map.origin
    border = torch.tensor([[0.0, -(4 * cfg.num_columns + 1.0)], [12.0 + 1.0, 0.0]])
    assert torch.all(flat_map.height(border) == 0) and torch.all(stairs_map.height(border) == 0)
    assert torch.all(flat_map.height(flat_origins[..., :2].reshape(-1, 2) + 2.0) == 0)
