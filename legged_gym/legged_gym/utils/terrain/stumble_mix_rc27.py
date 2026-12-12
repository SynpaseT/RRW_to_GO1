"""Original RRW mixed terrain with RC27 round tubes in the bar columns."""

import numpy as np

from .rc27_bar import concat_trimeshes, cylinder_trimesh, load_rc27_levels
from .stumble_mix import TerrainStumbleMix


class TerrainStumbleMixRC27(TerrainStumbleMix):
    def add_obstacle_to_sim(self, gym, sim, device="cpu"):
        levels = load_rc27_levels(self.cfg.rc27_obstacle_dir)
        for col in range(self.cfg.col_bar):
            for row in range(self.cfg.num_rows):
                level = round(row / max(self.cfg.num_rows - 1, 1) * (len(levels) - 1))
                spec = levels[level]
                radius = spec["radius"]
                x, y, ground_z = self.env_origins[row, col]
                half_side = np.random.uniform(0.8, 1.5) * self.pit_length / 2
                bar_z = ground_z + spec["center_z"]
                corners = np.array([
                    [x - half_side, y - half_side, bar_z],
                    [x + half_side, y - half_side, bar_z],
                    [x + half_side, y + half_side, bar_z],
                    [x - half_side, y + half_side, bar_z],
                ])

                meshes = []
                for start, end in zip(corners, np.roll(corners, -1, axis=0)):
                    extension = (end - start) * (radius / (2 * half_side))
                    meshes.append(cylinder_trimesh(start - extension, end + extension, radius))

                    # Simple vertical supports meet the local rough surface.
                    i, j = np.rint(start[:2] / self.horizontal_scale).astype(int)
                    floor_z = self.heightsamples[i, j] * self.vertical_scale
                    if floor_z < bar_z:
                        foot = [start[0], start[1], floor_z]
                        meshes.append(cylinder_trimesh(foot, start, radius, segments=8))

                self.add_trimesh_to_sim(gym, sim, concat_trimeshes(meshes))
