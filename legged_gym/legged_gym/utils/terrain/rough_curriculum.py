"""Curriculum terrains for Velocity-RRW SDog2 training.

Provides two standalone terrains without altering any existing RRW terrains:
1. TerrainRoughCurriculum: 10-row rough terrain mix (flat/light noise, slopes,
   stairs up/down, discrete obstacles) up to ~13 cm step/block height.
2. TerrainRC27BarRamp: 70% RC27 75 mm round-tube bar rings with a smooth
   35 mm -> 250 mm curriculum ramp + 30% rough/flat anti-forgetting columns,
   storing exact per-tile bar ring geometry for +/-60 deg oblique spawning and
   crossing-progress rewards.
"""

import numpy as np
from isaacgym import gymapi, terrain_utils

from legged_gym.utils.terrain.rc27_bar import (
    concat_trimeshes,
    cylinder_trimesh,
    load_rc27_levels,
)
from legged_gym.utils.terrain.stumble_mix import TerrainStumbleMix


DEFAULT_BAR_RAMP_TOP_HEIGHTS = [
    0.035, 0.055, 0.075, 0.095, 0.115,
    0.135, 0.155, 0.175, 0.200, 0.250,
]


def _add_trimesh(gym, sim, mesh, static_friction, dynamic_friction, restitution):
    vertices, triangles = mesh
    if len(vertices) == 0 or len(triangles) == 0:
        return
    tm_params = gymapi.TriangleMeshParams()
    tm_params.nb_vertices = vertices.shape[0]
    tm_params.nb_triangles = triangles.shape[0]
    tm_params.transform.p.x = 0.0
    tm_params.transform.p.y = 0.0
    tm_params.transform.p.z = 0.0
    tm_params.static_friction = static_friction
    tm_params.dynamic_friction = dynamic_friction
    tm_params.restitution = restitution
    gym.add_triangle_mesh(
        sim,
        vertices.flatten(order="C"),
        triangles.flatten(order="C"),
        tm_params,
    )


def _make_rough_subterrain(kind, difficulty, cfg):
    """Build a single 8m x 8m rough subterrain with a safe flat center platform."""
    length_px = int(cfg.terrain_length / cfg.horizontal_scale)
    width_px = int(cfg.terrain_width / cfg.horizontal_scale)
    terrain = terrain_utils.SubTerrain(
        "terrain",
        width=width_px,
        length=length_px,
        vertical_scale=cfg.vertical_scale,
        horizontal_scale=cfg.horizontal_scale,
    )
    platform_size = getattr(cfg, "platform_size", 2.0)

    if kind == "flat_noise":
        z_scale = 0.005 + 0.025 * difficulty  # 0.5 cm .. 3.0 cm
        noise = TerrainStumbleMix.generate_fractal_noise_2d(
            cfg.terrain_length,
            cfg.terrain_width,
            length_px,
            width_px,
            frequency=10,
            zScale=z_scale,
        )
        noise = noise - np.mean(noise)
        terrain.height_field_raw = (noise / cfg.vertical_scale).astype(np.int16)

    elif kind == "bumpy":
        rough_amp = 0.02 + 0.03 * difficulty
        terrain_utils.random_uniform_terrain(
            terrain, min_height=-rough_amp, max_height=rough_amp,
            step=0.005, downsampled_scale=0.2,
        )

    elif kind in ("slope_up", "slope_down"):
        slope = (0.05 + 0.21 * difficulty) * (1.0 if kind == "slope_up" else -1.0)
        terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=platform_size)
        rough_amp = 0.005 + 0.015 * difficulty
        terrain_utils.random_uniform_terrain(
            terrain,
            min_height=-rough_amp,
            max_height=rough_amp,
            step=0.005,
            downsampled_scale=0.2,
        )

    elif kind in ("stairs_up", "stairs_down"):
        step_h = (0.025 + 0.105 * difficulty) * (1.0 if kind == "stairs_up" else -1.0)
        terrain_utils.pyramid_stairs_terrain(
            terrain,
            step_width=0.30,
            step_height=step_h,
            platform_size=platform_size,
        )

    elif kind == "discrete":
        max_h = 0.025 + 0.105 * difficulty  # 2.5 cm .. 13.0 cm
        terrain_utils.discrete_obstacles_terrain(
            terrain,
            max_height=max_h,
            min_size=0.5,
            max_size=1.4,
            num_rects=24,
            platform_size=platform_size,
        )

    else:
        raise ValueError(f"Unknown rough subterrain kind: {kind}")

    # Guarantee flat spawn pad around center so reset height is always clean.
    cx, cy = length_px // 2, width_px // 2
    pad = max(1, int(0.45 / cfg.horizontal_scale))
    center_h = int(terrain.height_field_raw[cx, cy])
    terrain.height_field_raw[cx - pad : cx + pad, cy - pad : cy + pad] = center_h
    return terrain


class TerrainRoughCurriculum:
    """Phase 1 Rough curriculum terrain (flat/noise, slopes, stairs, discrete blocks)."""

    DEFAULT_COL_KINDS = (
        "flat_noise",
        "flat_noise",
        "slope_up",
        "slope_down",
        "stairs_up",
        "stairs_up",
        "stairs_down",
        "discrete",
        "discrete",
        "discrete",
    )

    def __init__(self, cfg, num_envs):
        self.cfg = cfg
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.xSize = cfg.terrain_length * cfg.num_rows
        self.ySize = cfg.terrain_width * cfg.num_cols
        self.vertical_scale = cfg.vertical_scale
        self.horizontal_scale = cfg.horizontal_scale
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.tot_rows = self.length_per_env_pixels * cfg.num_rows
        self.tot_cols = self.width_per_env_pixels * cfg.num_cols

        kinds = getattr(cfg, "col_kinds", self.DEFAULT_COL_KINDS)
        self.col_kinds = [kinds[j % len(kinds)] for j in range(cfg.num_cols)]
        self.col_bar = 0

        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
        self.heightsamples = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)

        for j in range(cfg.num_cols):
            kind = self.col_kinds[j]
            for i in range(cfg.num_rows):
                difficulty = i / max(cfg.num_rows - 1, 1)
                sub = _make_rough_subterrain(kind, difficulty, cfg)
                self._place_subterrain(sub, i, j)

        self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(
            self.heightsamples,
            cfg.horizontal_scale,
            cfg.vertical_scale,
            cfg.slope_treshold,
        )

    def _place_subterrain(self, sub, row, col):
        sx = row * self.length_per_env_pixels
        ex = (row + 1) * self.length_per_env_pixels
        sy = col * self.width_per_env_pixels
        ey = (col + 1) * self.width_per_env_pixels
        self.heightsamples[sx:ex, sy:ey] = sub.height_field_raw

        ox = (row + 0.5) * self.env_length
        oy = (col + 0.5) * self.env_width
        cx = self.length_per_env_pixels // 2
        cy = self.width_per_env_pixels // 2
        oz = float(sub.height_field_raw[cx, cy]) * self.vertical_scale
        self.env_origins[row, col] = [ox, oy, oz]

    def add_terrain_to_sim(self, gym, sim, device="cpu"):
        _add_trimesh(
            gym,
            sim,
            (self.vertices, self.triangles),
            self.cfg.static_friction,
            self.cfg.dynamic_friction,
            self.cfg.restitution,
        )


class TerrainRC27BarRamp:
    """RC27 75 mm round-tube barrier rings with smooth 35->250 mm ramp + Rough columns.

    - Columns [0, col_bar): 4-bar square RC27 rings with smooth top-height ramp across rows 0..num_rows-1.
      Low rows (< 75 mm top height) embed the 75 mm tube cleanly into the ground so crest height starts
      at 35 mm and smoothly transitions into full hollow suspended RC27 pipes up to 250 mm.
    - Columns [col_bar, num_cols): Rough anti-forgetting columns (flat/noise, stairs, discrete/slope).
    - Records `ring_half_sides[row, col]` and `bar_top_heights[row]` for exact +/-60 deg spawning
      and privilege-only crossing rewards.
    """

    DEFAULT_ROUGH_KINDS = ("flat_noise", "stairs_up", "discrete")

    def __init__(self, cfg, num_envs):
        self.cfg = cfg
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.xSize = cfg.terrain_length * cfg.num_rows
        self.ySize = cfg.terrain_width * cfg.num_cols
        self.vertical_scale = cfg.vertical_scale
        self.horizontal_scale = cfg.horizontal_scale
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.tot_rows = self.length_per_env_pixels * cfg.num_rows
        self.tot_cols = self.width_per_env_pixels * cfg.num_cols

        self.col_bar = int(getattr(cfg, "col_bar", 7))
        self.segments = int(getattr(cfg, "bar_cylinder_segments", 16))
        self.min_zScale = float(getattr(cfg, "min_zScale", 0.0))
        self.max_zScale = float(getattr(cfg, "max_zScale", 0.02))
        self.ring_half_side_range = tuple(getattr(cfg, "ring_half_side_range", (1.35, 1.85)))

        rc27_levels = load_rc27_levels(getattr(cfg, "rc27_obstacle_dir", None))
        ref_spec = rc27_levels[0]
        self.bar_radius = float(ref_spec["radius"])
        self.bar_friction = float(ref_spec["friction"])
        self.base_radius = float(ref_spec["base_radius"])
        self.base_height = float(ref_spec["base_height"])

        top_heights = getattr(cfg, "row_bar_top_heights", DEFAULT_BAR_RAMP_TOP_HEIGHTS)
        if len(top_heights) != cfg.num_rows:
            src_x = np.linspace(0.0, 1.0, len(top_heights))
            dst_x = np.linspace(0.0, 1.0, cfg.num_rows)
            top_heights = np.interp(dst_x, src_x, top_heights).tolist()
        self.bar_top_heights = np.asarray(top_heights, dtype=np.float32)

        rough_kinds = getattr(cfg, "rough_col_kinds", self.DEFAULT_ROUGH_KINDS)
        self.col_kinds = []
        for j in range(cfg.num_cols):
            if j < self.col_bar:
                self.col_kinds.append("bar")
            else:
                self.col_kinds.append(rough_kinds[(j - self.col_bar) % len(rough_kinds)])

        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3), dtype=np.float32)
        self.ring_half_sides = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.float32)
        self.heightsamples = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)

        self._build_ground_heightfield()
        self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(
            self.heightsamples,
            cfg.horizontal_scale,
            cfg.vertical_scale,
            cfg.slope_treshold,
        )

    def _build_ground_heightfield(self):
        rng = np.random.default_rng(int(getattr(self.cfg, "terrain_seed", 42)))
        for j in range(self.cfg.num_cols):
            kind = self.col_kinds[j]
            for i in range(self.cfg.num_rows):
                difficulty = i / max(self.cfg.num_rows - 1, 1)
                if kind == "bar":
                    sub = terrain_utils.SubTerrain(
                        "terrain",
                        width=self.width_per_env_pixels,
                        length=self.length_per_env_pixels,
                        vertical_scale=self.vertical_scale,
                        horizontal_scale=self.horizontal_scale,
                    )
                    denom = max(self.col_bar - 1, 1)
                    z_scale = self.min_zScale + (j / denom) * (self.max_zScale - self.min_zScale)
                    if z_scale > 1e-6:
                        noise = TerrainStumbleMix.generate_fractal_noise_2d(
                            self.env_length,
                            self.env_width,
                            self.length_per_env_pixels,
                            self.width_per_env_pixels,
                            frequency=10,
                            zScale=z_scale,
                        )
                        noise = noise - np.mean(noise)
                        sub.height_field_raw = (noise / self.vertical_scale).astype(np.int16)
                    self.ring_half_sides[i, j] = float(
                        rng.uniform(self.ring_half_side_range[0], self.ring_half_side_range[1])
                    )
                else:
                    sub = _make_rough_subterrain(kind, difficulty, self.cfg)

                self._place_subterrain(sub, i, j)

    def _place_subterrain(self, sub, row, col):
        sx = row * self.length_per_env_pixels
        ex = (row + 1) * self.length_per_env_pixels
        sy = col * self.width_per_env_pixels
        ey = (col + 1) * self.width_per_env_pixels
        self.heightsamples[sx:ex, sy:ey] = sub.height_field_raw

        ox = (row + 0.5) * self.env_length
        oy = (col + 0.5) * self.env_width
        cx = self.length_per_env_pixels // 2
        cy = self.width_per_env_pixels // 2
        oz = float(sub.height_field_raw[cx, cy]) * self.vertical_scale
        self.env_origins[row, col] = [ox, oy, oz]

    def _build_bar_meshes_per_tile(self):
        tile_meshes = []
        include_posts = getattr(self.cfg, "include_corner_posts", True)
        r = self.bar_radius

        for j in range(self.col_bar):
            for i in range(self.cfg.num_rows):
                meshes = []
                top_h = float(self.bar_top_heights[i])
                ground_z = float(self.env_origins[i, j, 2])
                bar_z = ground_z + top_h - r
                ox = float(self.env_origins[i, j, 0])
                oy = float(self.env_origins[i, j, 1])
                half = float(self.ring_half_sides[i, j])
                side = 2.0 * half

                corners = np.array(
                    [
                        [ox - half, oy - half],
                        [ox + half, oy - half],
                        [ox + half, oy + half],
                        [ox - half, oy + half],
                    ],
                    dtype=np.float64,
                )

                for c_idx in range(4):
                    c0 = corners[c_idx]
                    c1 = corners[(c_idx + 1) % 4]
                    direction = (c1 - c0) / side
                    p0 = np.array([c0[0] - direction[0] * r, c0[1] - direction[1] * r, bar_z])
                    p1 = np.array([c1[0] + direction[0] * r, c1[1] + direction[1] * r, bar_z])
                    meshes.append(cylinder_trimesh(p0, p1, r, segments=self.segments))

                    if include_posts and (top_h > 2.0 * r + 0.005):
                        post_p0 = np.array([c0[0], c0[1], ground_z])
                        post_p1 = np.array([c0[0], c0[1], bar_z])
                        meshes.append(
                            cylinder_trimesh(post_p0, post_p1, r, segments=max(self.segments // 2, 8))
                        )
                        base_p1 = np.array([c0[0], c0[1], ground_z + self.base_height])
                        meshes.append(
                            cylinder_trimesh(
                                post_p0, base_p1, self.base_radius, segments=max(self.segments // 2, 8)
                            )
                        )

                tile_meshes.append(concat_trimeshes(meshes))
        return tile_meshes

    def add_terrain_to_sim(self, gym, sim, device="cpu"):
        _add_trimesh(
            gym,
            sim,
            (self.vertices, self.triangles),
            self.cfg.static_friction,
            self.cfg.dynamic_friction,
            self.cfg.restitution,
        )
        for tile_mesh in self._build_bar_meshes_per_tile():
            _add_trimesh(gym, sim, tile_mesh, self.bar_friction, self.bar_friction, self.cfg.restitution)
