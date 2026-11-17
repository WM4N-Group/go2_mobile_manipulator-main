"""Go2 Field body sample grid and stair-edge cost on the existing finite fixture."""
import json
from pathlib import Path
import torch
from isaaclab.utils import math as math_utils
from .field_core import edge_depth


def initialize(env):
    grids=json.loads((Path(__file__).resolve().parents[1]/'config/body_measure_points.json').read_text())
    env.field_sample_grids=[]
    for pattern,cfg in grids.items():
        grid=torch.stack(torch.meshgrid(*(torch.tensor(cfg[k],device=env.device,dtype=torch.float32)
            for k in ('x','y','z')),indexing='ij'),dim=-1).reshape(-1,3)
        transform=torch.tensor(cfg['transform'],device=env.device)
        quat=math_utils.quat_from_euler_xyz(*transform[3:].unbind()).expand(len(grid),4)
        points=math_utils.quat_apply(quat,grid)+transform[:3]
        ids,_=env._robot.find_bodies(pattern if pattern=='base' else '.*_'+pattern)
        for idx in ids:env.field_sample_grids.append((idx,points))
    env.field_sample_point_count=sum(len(p) for _,p in env.field_sample_grids)


def penetration(env):
    total=torch.zeros(env.num_envs,device=env.device)
    furthest=torch.full_like(total,-torch.inf)
    s=torch.arange(env.stairs.steps,device=env.device)
    risers=env.stairs.approach+s[None,:]*env.stairs.tread_depth
    risers=risers.expand(env.num_envs,-1)
    heights=(s[None,:]+1)*env._step_height()[:,None]
    active=(s[None,:]<env._step_counts()[:,None]) & env.is_stair[:,None]
    data=env._robot.data
    for idx,points in env.field_sample_grids:
        n=len(points)
        local=points[None].expand(env.num_envs,n,3)
        quat=data.body_quat_w[:,idx,None,:].expand(env.num_envs,n,4)
        world=math_utils.quat_apply(quat.reshape(-1,4),local.reshape(-1,3)).reshape(env.num_envs,n,3)
        world+=data.body_pos_w[:,idx,None,:]
        fixture=world-env._terrain.env_origins[:,None,:]
        depth=edge_depth(fixture,risers,heights,active)
        in_width=fixture[:,:,1].abs()<=env.stairs.width/2
        # Literal upstream _get_target_pos_vel proxy: omega(world) x local point.
        # This is NOT full physical point velocity; preserve source reward semantics.
        proxy=torch.cross(data.body_ang_vel_w[:,idx,None,:].expand_as(local),local,dim=-1).norm(dim=-1)
        total+=(depth*(proxy+1.e-3)*in_width).sum(-1)
        furthest=torch.maximum(furthest,fixture[:,:,0].amax(-1))
    passed=(furthest-env.stairs.approach).clamp_min(0.)
    passed=torch.minimum(passed,env._step_counts()*env.stairs.tread_depth)
    return total,passed
