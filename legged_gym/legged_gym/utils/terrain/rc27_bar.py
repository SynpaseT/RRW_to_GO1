"""RC27 barrier terrains for Robust Robot Walker (Isaac Gym).

Preserves the original RRW bar distributions:
- TerrainRC27Bar: 8m x 8m tiles with 4-bar square rings (same layout as TerrainStumbleMix)
  and curriculum rows 0..9 mapped to RC27 levels L0..L9 (120 mm .. 250 mm top height).
- TerrainRC27BarTrack: 5m x 60m straight evaluation track (same layout as TerrainStumbleBarTrack),
  with RC27 75 mm round pipes, hollow under-bar clearance, and end posts/bases.
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
from isaacgym import terrain_utils, gymapi

from legged_gym.utils.terrain.stumble_mix import TerrainStumbleMix


# Fallback RC27 L0..L9 specs (meters) if XML folder is unavailable; normally parsed from XML.
DEFAULT_RC27_LEVELS = [
    dict(level=0, top_height=0.120, center_z=0.0825, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=1, top_height=0.135, center_z=0.0975, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=2, top_height=0.150, center_z=0.1125, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=3, top_height=0.165, center_z=0.1275, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=4, top_height=0.180, center_z=0.1425, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=5, top_height=0.190, center_z=0.1525, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=6, top_height=0.200, center_z=0.1625, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=7, top_height=0.210, center_z=0.1725, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=8, top_height=0.220, center_z=0.1825, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
    dict(level=9, top_height=0.250, center_z=0.2125, radius=0.0375, base_radius=0.06, base_height=0.005, friction=0.8),
]


def load_rc27_levels(obstacle_dir):
    """Parse L0.xml .. L9.xml geometry from RC27_barrier_MJCF/obstacles."""
    if not obstacle_dir or not os.path.isdir(obstacle_dir):
        return [dict(x) for x in DEFAULT_RC27_LEVELS]

    levels = []
    for lvl in range(10):
        xml_path = os.path.join(obstacle_dir, f"L{lvl}.xml")
        if not os.path.isfile(xml_path):
            levels.append(dict(DEFAULT_RC27_LEVELS[lvl]))
            continue
        root = ET.parse(xml_path).getroot()
        bar = next(
            g for g in root.findall(".//worldbody//geom")
            if g.get("name", "").endswith("_bar_collision")
        )
        radius = float(bar.get("size").split()[0])
        fromto = [float(v) for v in bar.get("fromto").split()]
        center_z = 0.5 * (fromto[2] + fromto[5])

        base_geom = next(
            (g for g in root.findall(".//worldbody//geom") if g.get("name", "").endswith("_base_0")),
            None,
        )
        if base_geom is not None:
            base_radius = float(base_geom.get("size").split()[0])
            bft = [float(v) for v in base_geom.get("fromto").split()]
            base_height = abs(bft[5] - bft[2])
        else:
            base_radius = 0.06
            base_height = 0.005

        default_geom = root.find("default/geom")
        friction = float(default_geom.get("friction").split()[0]) if default_geom is not None else 0.8

        levels.append(dict(
            level=lvl,
            top_height=center_z + radius,
            center_z=center_z,
            radius=radius,
            base_radius=base_radius,
            base_height=base_height,
            friction=friction,
        ))
    return levels


def cylinder_trimesh(p0, p1, radius, segments=16):
    """Create a closed cylinder triangle mesh between 3D points p0 and p1 with outward normals."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    z_dir = axis / length

    # Build right-handed orthonormal frame (u, v, z_dir)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, z_dir)
    u /= np.linalg.norm(u)
    v = np.cross(z_dir, u)

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    ring_offsets = radius * (cos_a[:, None] * u[None, :] + sin_a[:, None] * v[None, :])

    ring0 = p0[None, :] + ring_offsets  # indices 0 .. segments-1
    ring1 = p1[None, :] + ring_offsets  # indices segments .. 2*segments-1
    c0_idx = 2 * segments
    c1_idx = 2 * segments + 1

    vertices = np.vstack([ring0, ring1, p0[None, :], p1[None, :]]).astype(np.float32)

    tris = []
    for k in range(segments):
        kn = (k + 1) % segments
        # Side quad (outward CCW when viewed from outside)
        tris.append([k, kn, segments + kn])
        tris.append([k, segments + kn, segments + k])
        # Bottom cap (outward normal = -z_dir)
        tris.append([c0_idx, kn, k])
        # Top cap (outward normal = +z_dir)
        tris.append([c1_idx, segments + k, segments + kn])

    triangles = np.asarray(tris, dtype=np.uint32)
    return vertices, triangles


def concat_trimeshes(meshes):
    """Efficiently concatenate a list of (vertices, triangles) tuples into one trimesh."""
    if not meshes:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    all_v = []
    all_t = []
    offset = 0
    for v, t in meshes:
        if len(v) == 0 or len(t) == 0:
            continue
        all_v.append(v.astype(np.float32, copy=False))
        all_t.append(t.astype(np.uint32, copy=False) + offset)
        offset += len(v)
    if not all_v:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    return np.concatenate(all_v, axis=0), np.concatenate(all_t, axis=0)


class TerrainRC27Bar:
    """RRW-compatible training terrain with RC27 round-tube barriers on original 4-bar ring layout.

    - Rows (0..num_rows-1) map to RC27 height levels L0..L9 (120 mm .. 250 mm pipe top).
    - Columns [0, col_bar) have 4-bar square rings centered on each 8m x 8m tile
      (matching TerrainStumbleMix bar distribution).
    - Remaining columns [col_bar, num_cols) are flat/lightly-rough ground tiles.
    """

    def __init__(self, cfg, num_envs):
        self.cfg = cfg
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.xSize = cfg.terrain_length * cfg.num_rows
        self.ySize = cfg.terrain_width * cfg.num_cols
        self.vertical_scale = cfg.vertical_scale
        self.horizontal_scale = cfg.horizontal_scale
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.tot_cols = int(self.ySize / cfg.horizontal_scale)
        self.tot_rows = int(self.xSize / cfg.horizontal_scale)

        self.min_zScale = cfg.min_zScale
        self.max_zScale = cfg.max_zScale
        self.pit_length = cfg.pit_length
        self.platform_size = cfg.platform_size
        self.border_width = cfg.border_width
        self.segments = getattr(cfg, "bar_cylinder_segments", 16)
        self.rc27_levels = load_rc27_levels(getattr(cfg, "rc27_obstacle_dir", None))

        self.env_origins = np.zeros((self.cfg.num_rows, self.cfg.num_cols, 3))
        self.heightsamples = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        print("TerrainRC27Bar heightsamples shape:", self.heightsamples.shape)

        self._build_ground_heightfield()
        self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(
            self.heightsamples,
            cfg.horizontal_scale,
            cfg.vertical_scale,
            cfg.slope_treshold,
        )

    def _build_ground_heightfield(self):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                terrain = terrain_utils.SubTerrain(
                    "terrain",
                    width=self.width_per_env_pixels,
                    length=self.length_per_env_pixels,
                    vertical_scale=self.vertical_scale,
                    horizontal_scale=self.horizontal_scale,
                )
                if j < self.cfg.col_bar:
                    denom = max(self.cfg.col_bar - 1, 1)
                    zScale = self.min_zScale + (j / denom) * (self.max_zScale - self.min_zScale)
                else:
                    denom = max(self.cfg.num_cols - self.cfg.col_bar - 1, 1)
                    zScale = self.min_zScale + ((j - self.cfg.col_bar) / denom) * (self.max_zScale - self.min_zScale)

                if zScale > 1e-6:
                    noise = TerrainStumbleMix.generate_fractal_noise_2d(
                        self.env_length,
                        self.env_width,
                        self.length_per_env_pixels,
                        self.width_per_env_pixels,
                        frequency=10,
                        zScale=zScale,
                    )
                    # Center noise around 0 so bar heights stay calibrated to mean ground level
                    noise = noise - np.mean(noise)
                    terrain.height_field_raw = (noise * (1.0 / self.cfg.vertical_scale)).astype(np.int16)
                self._add_terrain_to_map(terrain, i, j)

    def _add_terrain_to_map(self, terrain, row, col):
        start_x = row * self.length_per_env_pixels
        end_x = (row + 1) * self.length_per_env_pixels
        start_y = col * self.width_per_env_pixels
        end_y = (col + 1) * self.width_per_env_pixels
        self.heightsamples[start_x:end_x, start_y:end_y] = terrain.height_field_raw

        env_origin_x = (row + 0.5) * self.env_length
        env_origin_y = (col + 0.5) * self.env_width
        x0 = int(self.env_length / 2 / terrain.horizontal_scale)
        y0 = int(self.env_width / 2 / terrain.horizontal_scale)
        env_origin_z = terrain.height_field_raw[x0, y0] * terrain.vertical_scale
        self.env_origins[row, col] = [env_origin_x, env_origin_y, env_origin_z]

    def _level_spec_for_row(self, row_idx):
        level_indices = getattr(self.cfg, "row_bar_levels", None)
        if level_indices is not None:
            lvl = int(level_indices[min(row_idx, len(level_indices) - 1)])
        else:
            # Map 0..num_rows-1 evenly onto L0..L9 (exact 1:1 when num_rows == 10)
            lvl = round(row_idx / max(self.cfg.num_rows - 1, 1) * (len(self.rc27_levels) - 1))
        return self.rc27_levels[int(np.clip(lvl, 0, len(self.rc27_levels) - 1))]

    def _build_bar_meshes_per_tile(self):
        """Return one combined trimesh per bar tile so PhysX broadphase AABBs stay local."""
        tile_meshes = []
        include_posts = getattr(self.cfg, "include_corner_posts", True)
        for j in range(self.cfg.num_cols):
            if j >= self.cfg.col_bar:
                continue
            for i in range(self.cfg.num_rows):
                meshes = []
                spec = self._level_spec_for_row(i)
                r = spec["radius"]
                bar_z = self.env_origins[i, j, 2] + spec["center_z"]
                ground_z = self.env_origins[i, j, 2]
                ox, oy = self.env_origins[i, j, 0], self.env_origins[i, j, 1]

                # Original RRW TerrainStumbleMix bar ring distribution:
                # 4 bars forming a square around env_origin with side length in [0.8, 1.5] * pit_length
                side = float(np.random.uniform(self.pit_length * 0.8, self.pit_length * 1.5))
                half = 0.5 * side
                corners = np.array([
                    [ox - half, oy - half],
                    [ox + half, oy - half],
                    [ox + half, oy + half],
                    [ox - half, oy + half],
                ], dtype=np.float64)

                for c_idx in range(4):
                    c0 = corners[c_idx]
                    c1 = corners[(c_idx + 1) % 4]
                    direction = (c1 - c0) / side
                    # Extend by radius at each corner so adjacent tubes meet cleanly
                    p0 = np.array([c0[0] - direction[0] * r, c0[1] - direction[1] * r, bar_z])
                    p1 = np.array([c1[0] + direction[0] * r, c1[1] + direction[1] * r, bar_z])
                    meshes.append(cylinder_trimesh(p0, p1, r, segments=self.segments))

                    if include_posts:
                        # Vertical corner support post (below pipe) + RC27 60 mm base disc
                        post_p0 = np.array([c0[0], c0[1], ground_z])
                        post_p1 = np.array([c0[0], c0[1], bar_z])
                        meshes.append(cylinder_trimesh(post_p0, post_p1, r, segments=max(self.segments // 2, 8)))
                        base_p1 = np.array([c0[0], c0[1], ground_z + spec["base_height"]])
                        meshes.append(cylinder_trimesh(post_p0, base_p1, spec["base_radius"], segments=max(self.segments // 2, 8)))

                tile_meshes.append(concat_trimeshes(meshes))
        return tile_meshes

    def _add_trimesh(self, gym, sim, mesh, static_friction, dynamic_friction):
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
        tm_params.restitution = self.cfg.restitution
        gym.add_triangle_mesh(
            sim,
            vertices.flatten(order="C"),
            triangles.flatten(order="C"),
            tm_params,
        )

    def add_terrain_to_sim(self, gym, sim, device="cpu"):
        self._add_trimesh(gym, sim, (self.vertices, self.triangles), self.cfg.static_friction, self.cfg.dynamic_friction)
        bar_fric = self.rc27_levels[0]["friction"]
        for tile_mesh in self._build_bar_meshes_per_tile():
            self._add_trimesh(gym, sim, tile_mesh, bar_fric, bar_fric)


class TerrainRC27BarTrack:
    """RRW-compatible straight evaluation track with RC27 round-tube barriers.

    Matches TerrainStumbleBarTrack geometry/origin convention (5m x 60m, walking along +Y),
    replacing thin square bars with RC27 75 mm round pipes (L0..L9 or fixed anchor level).
    """

    def __init__(self, cfg, num_envs):
        self.cfg = cfg
        self.env_width = cfg.terrain_width
        self.env_length = cfg.terrain_length
        self.xSize = cfg.terrain_width * cfg.num_cols
        self.ySize = cfg.terrain_length * cfg.num_rows
        self.vertical_scale = cfg.vertical_scale
        self.horizontal_scale = cfg.horizontal_scale
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        self.tot_rows = int(self.ySize / cfg.horizontal_scale)
        self.tot_cols = int(self.xSize / cfg.horizontal_scale)

        self.num_bar_track = cfg.num_bars
        self.segments = getattr(cfg, "bar_cylinder_segments", 16)
        self.rc27_levels = load_rc27_levels(getattr(cfg, "rc27_obstacle_dir", None))
        self.bar_meta = []

        self.env_origins = np.zeros((self.cfg.num_rows, self.cfg.num_cols, 3))
        # Match TerrainStumbleBarTrack heightsamples shape: (tot_cols, tot_rows) -> indexed as [x_px, y_px]
        self.heightsamples = np.zeros((self.tot_cols, self.tot_rows), dtype=np.int16)
        print("TerrainRC27BarTrack heightsamples shape:", self.heightsamples.shape)

        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                env_origin_y = (i + 0.5) * self.env_length
                env_origin_x = (j + 0.5) * self.env_width
                self.env_origins[i, j] = [env_origin_x, env_origin_y, 0.0]

        self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(
            self.heightsamples,
            cfg.horizontal_scale,
            cfg.vertical_scale,
            cfg.slope_treshold,
        )

    def _bar_level_for_k(self, k):
        bar_levels = getattr(self.cfg, "bar_levels", None)
        if bar_levels is not None:
            lvl = int(bar_levels[min(k, len(bar_levels) - 1)])
        else:
            lvl = round(k / max(self.num_bar_track - 1, 1) * (len(self.rc27_levels) - 1))
        return self.rc27_levels[int(np.clip(lvl, 0, len(self.rc27_levels) - 1))]

    def _build_bar_meshes_per_bar(self):
        if not self.cfg.single_terrain:
            track_length = self.env_length / 3.0 / (self.num_bar_track + 2)
        else:
            track_length = self.env_length / (self.num_bar_track + 2)

        bar_meshes = []
        self.bar_meta = []
        include_posts = getattr(self.cfg, "include_corner_posts", True)
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                ox, oy, oz = self.env_origins[i, j]
                for k in range(self.num_bar_track):
                    meshes = []
                    spec = self._bar_level_for_k(k)
                    r = spec["radius"]
                    bar_z = oz + spec["center_z"]
                    center_y = oy - self.env_length / 2.0 + (k + 2) * track_length
                    x_min = ox - self.env_width / 2.0
                    x_max = ox + self.env_width / 2.0

                    p0 = np.array([x_min, center_y, bar_z])
                    p1 = np.array([x_max, center_y, bar_z])
                    meshes.append(cylinder_trimesh(p0, p1, r, segments=self.segments))

                    if include_posts:
                        for x_end in (x_min, x_max):
                            post_p0 = np.array([x_end, center_y, oz])
                            post_p1 = np.array([x_end, center_y, bar_z])
                            meshes.append(cylinder_trimesh(post_p0, post_p1, r, segments=max(self.segments // 2, 8)))
                            base_p1 = np.array([x_end, center_y, oz + spec["base_height"]])
                            meshes.append(cylinder_trimesh(post_p0, base_p1, spec["base_radius"], segments=max(self.segments // 2, 8)))

                    bar_meshes.append(concat_trimeshes(meshes))
                    if i == 0 and j == 0:
                        self.bar_meta.append(dict(
                            bar_idx=k,
                            level=spec["level"],
                            center_y=float(center_y),
                            top_height=float(spec["top_height"]),
                            center_z=float(spec["center_z"]),
                            radius=float(r),
                        ))
        return bar_meshes

    def _add_trimesh(self, gym, sim, mesh, static_friction, dynamic_friction):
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
        tm_params.restitution = self.cfg.restitution
        gym.add_triangle_mesh(
            sim,
            vertices.flatten(order="C"),
            triangles.flatten(order="C"),
            tm_params,
        )

    def add_terrain_to_sim(self, gym, sim, device="cpu"):
        self._add_trimesh(gym, sim, (self.vertices, self.triangles), self.cfg.static_friction, self.cfg.dynamic_friction)
        bar_fric = self.rc27_levels[0]["friction"]
        for bar_mesh in self._build_bar_meshes_per_bar():
            self._add_trimesh(gym, sim, bar_mesh, bar_fric, bar_fric)
