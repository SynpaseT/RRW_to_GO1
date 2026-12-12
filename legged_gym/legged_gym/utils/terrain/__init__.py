import importlib

terrain_registry = dict(
    TerrainPerlin= "legged_gym.utils.terrain.perlin:TerrainPerlin",
    TerrainStumbleMix= "legged_gym.utils.terrain.stumble_mix:TerrainStumbleMix",
    TerrainStumbleMixRC27 = "legged_gym.utils.terrain.stumble_mix_rc27:TerrainStumbleMixRC27",
    TerrainStumbleBarTrack = "legged_gym.utils.terrain.stumble_bar_track:TerrainStumbleBarTrack",
    TerrainRC27Bar = "legged_gym.utils.terrain.rc27_bar:TerrainRC27Bar",
    TerrainRC27BarTrack = "legged_gym.utils.terrain.rc27_bar:TerrainRC27BarTrack",
    TerrainRoughCurriculum = "legged_gym.utils.terrain.rough_curriculum:TerrainRoughCurriculum",
    TerrainRC27BarRamp = "legged_gym.utils.terrain.rough_curriculum:TerrainRC27BarRamp",
)

def get_terrain_cls(terrain_cls):
    entry_point = terrain_registry[terrain_cls]
    module, class_name = entry_point.rsplit(":", 1)
    module = importlib.import_module(module)
    return getattr(module, class_name)
