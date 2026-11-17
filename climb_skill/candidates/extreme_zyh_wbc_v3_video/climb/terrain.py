"""Exact stage heights and traversable landing geometry for Isaac Lab."""
import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from .core import StairSpec, stair_boxes, stage_index


def stair_mesh(difficulty, cfg):
    spec=StairSpec(**cfg.stair_spec)
    stage=stage_index(difficulty,len(spec.heights))
    h=0. if cfg.flat else spec.heights[stage]
    meshes=[]
    for extents,center in stair_boxes(spec,h,spec.steps_by_stage[stage]):
        mesh=trimesh.creation.box(extents=extents)
        mesh.apply_translation(center)
        meshes.append(mesh)
    return meshes,np.array([spec.spawn_x,spec.width/2,0.])


@configclass
class StairTerrainCfg(SubTerrainBaseCfg):
    function=stair_mesh
    stair_spec: dict={}
    flat: bool=False


def generator(spec, seed=42):
    spec.validate()
    return TerrainGeneratorCfg(seed=seed,curriculum=True,size=(spec.length,spec.width),
        num_rows=len(spec.heights),num_cols=5,border_width=2.,border_height=.1,
        use_cache=False,difficulty_range=(0.,1.),sub_terrains={
            'stairs':StairTerrainCfg(proportion=.8,stair_spec=spec.to_dict()),
            'flat':StairTerrainCfg(proportion=.2,stair_spec=spec.to_dict(),flat=True)})
