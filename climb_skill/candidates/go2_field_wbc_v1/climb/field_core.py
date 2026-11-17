"""Pure task adapters for the pinned Go2 Field rules and finite stair fixture."""
import torch
import json
from pathlib import Path

FIELD=json.loads((Path(__file__).resolve().parents[1]/'config/field.json').read_text())


def field_failure(roll,pitch,root_state,joint_pos):
    return ((roll.abs()>FIELD['termination']['roll'])|(pitch.abs()>FIELD['termination']['pitch'])|
        ~torch.isfinite(root_state).all(-1)|~torch.isfinite(joint_pos).all(-1))


def edge_depth(points,risers,heights,active,residual=None):
    # Robot Parkour stairsup uses distance to a stair edge in x-z, not height
    # below a generic horizontal surface. Correct the upstream 1-D cat to Nx2.
    # points: N,K,3; risers/heights/active: N,S.
    if residual is None:residual=FIELD['residual_distance']
    distance=((points[:,:,0,None]-risers[:,None,:]).square()+
              (points[:,:,2,None]-heights[:,None,:]).square()).sqrt()
    distance=torch.where(active[:,None,:],distance,torch.inf)
    return (residual-distance.amin(-1)).clamp_min(0.)


def field_curriculum(level,passed,failed,raw_step_sum,passed_depth,nlevels):
    # Go2Field 100/200 thresholds, normalized by actually passed obstacle depth.
    normalized=raw_step_sum/(passed_depth+1.e-12)
    up=passed & ~failed & (normalized<FIELD['penetrate_depth_threshold_harder'])
    down=(~passed)|(normalized>FIELD['penetrate_depth_threshold_easier'])
    return (level+up.long()-down.long()).clamp(0,nlevels-1),normalized
