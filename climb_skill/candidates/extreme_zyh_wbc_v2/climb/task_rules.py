"""Extreme failure rules and zyh flat/foot geometry adapted to finite stairs."""
import math
import torch
from .settings import METHOD


def failure_terms(roll,pitch,root,joints,local_z):
    cfg=METHOD['termination']
    return {'roll':roll.abs()>cfg['roll'],'pitch':pitch.abs()>cfg['pitch'],
        'below_world_floor':local_z<cfg['min_root_height'],
        'nonfinite':~torch.isfinite(root).all(-1)|~torch.isfinite(joints).all(-1)}


def terrain_height(xy,step_height,count,stairs,is_stair):
    reached=(torch.floor((xy[...,0]-stairs.approach)/stairs.tread_depth)+1).clamp_min(0.)
    reached=torch.minimum(reached,count[:,None])
    inside=xy[...,1].abs()<=stairs.width/2
    return reached*step_height[:,None]*inside*is_stair[:,None]


def flat_gate(feet,forces,terrain):
    """zyh flat_surface_gate(ignore_edge_distance=True), using stair heights."""
    cfg=METHOD['flat'];bottom=feet[...,2]-cfg['foot_radius']
    same=(terrain.amax(-1)-terrain.amin(-1)).abs()<1.e-5
    at_surface=(bottom-terrain).abs()<=cfg['foot_height_tolerance']
    loaded=(forces[...,2]>=cfg['support_force']) & at_surface
    above=(bottom>=terrain-cfg['foot_height_tolerance']).all(-1)
    return (same & above & (loaded.sum(-1)>=2)).to(feet.dtype)


def body_plane_gate(root,step_height,count,stairs,is_stair):
    """V1 nominal footprint, adapted from one box to every finite stair plane."""
    footprint=root[:,None,:2]+root.new_tensor([[.45,.2],[.45,-.2],[-.45,.2],[-.45,-.2]])
    planes=terrain_height(footprint,step_height,count,stairs,is_stair)
    return (((planes.amax(-1)-planes.amin(-1)).abs()<1.e-5)
        & (footprint[:,:,1].abs()<=stairs.width/2).all(-1)).to(root.dtype)


def wbc_flat_mask(root,feet,step_height,count,stairs,is_stair):
    """Label flat approach/landing observations; release mixed-height stair states.

    Geometric only: jumping or dragging a foot cannot disable the label merely
    by losing contact. This is a learner label, never a policy input/action gate.
    """
    body=body_plane_gate(root,step_height,count,stairs,is_stair)>0
    planes=terrain_height(feet[:,:,:2],step_height,count,stairs,is_stair)
    center=terrain_height(root[:,None,:2],step_height,count,stairs,is_stair)
    matched=(planes-center).abs().amax(-1)<1.e-5
    inside=(feet[:,:,1].abs()<=stairs.width/2).all(-1)
    return (body & matched & inside).to(root.dtype)


def v1_motion_costs(root,yaw,feet,forces,terrain,foot_velocity,target,previous,previous_previous):
    """V1 gait_quality.py/flat_walking.py formulas, actual WBC target adapter."""
    c=METHOD['flat']
    loaded=(forces[...,2]>=c['support_force']) & (
        (feet[...,2]-c['foot_radius']-terrain).abs()<=c['foot_height_tolerance'])
    slip=((foot_velocity[...,:2].norm(dim=-1)-c['flat_slip_tolerance']).clamp_min(0)/c['flat_slip_scale']).square()
    return {'flight':~(forces[...,2]>2.).any(-1),
        'forward_heading_error':1.-yaw.cos(),
        'target_curvature':((target-2*previous+previous_previous)/.1).square().mean(-1),
        'contact_slip':(slip*loaded).sum(-1)/loaded.sum(-1).clamp_min(1),
        'path_deviation':((root[:,1].abs()-.03).clamp_min(0)/.20).square()}


def flat_costs(gravity,angular,foot_velocity,feet,forces,terrain,gate,planar_speed):
    """Literal zyh posture/angular/slip/speed formulas; finite terrain adapter."""
    c=METHOD['flat']
    posture=gate*(gravity[:,:2].abs()-math.sin(c['flat_stability_tolerance'])).clamp_min(0).square().sum(-1)
    rotation=gate*(angular[:,:2].abs()-c['flat_angular_velocity_tolerance']).clamp_min(0).square().sum(-1)
    loaded=((feet[...,2]-c['foot_radius']-terrain).abs()<=c['foot_height_tolerance']) & (forces[...,2]>=c['support_force'])
    excess=((foot_velocity[...,:2].norm(dim=-1)-c['flat_slip_tolerance']).clamp_min(0)/c['flat_slip_scale']).square()
    slip=gate*(excess*loaded).sum(-1)/loaded.sum(-1).clamp_min(1)
    overspeed=gate*(planar_speed/c['flat_speed_limit']-1).clamp_min(0).square()
    return {'flat_posture':posture,'flat_angular_velocity':rotation,'flat_loaded_slip':slip,'flat_overspeed':overspeed}


def curriculum(level,success,good_streak,bad_streak,nlevels):
    c=METHOD['curriculum']
    good=torch.where(success,good_streak+1,torch.zeros_like(good_streak))
    bad=torch.where(~success,bad_streak+1,torch.zeros_like(bad_streak))
    up=good>=c['promote_after'];down=bad>=c['demote_after']
    result=(level+up.long()-down.long()).clamp(0,nlevels-1)
    return result,torch.where(up|down,0,good),torch.where(up|down,0,bad)


def foot_edge_mask(feet,step_height,count,stairs,is_stair):
    indices=torch.arange(stairs.steps,device=feet.device)
    risers=stairs.approach+indices*stairs.tread_depth
    near=(feet[:,:,0,None]-risers).abs()<.05
    valid=(indices[None,:]<count[:,None]) & is_stair[:,None]
    return (near & valid[:,None,:]).any(-1) & (feet[:,:,1].abs()<=stairs.width/2)


def crossing_events(before,after,step_height,count,stairs,is_stair):
    """zyh 20ms edge interpolation, independently for every real riser and foot."""
    i=torch.arange(stairs.steps,device=after.device);r=stairs.approach+i*stairs.tread_depth
    valid=(i[None,:]<count[:,None]) & is_stair[:,None]
    cross=(before[:,:,0,None]<r) & (after[:,:,0,None]>=r) & valid[:,None,:]
    cross &= after[:,:,1,None].abs()<=stairs.width/2
    fraction=((r-before[:,:,0,None])/(after[:,:,0,None]-before[:,:,0,None]).clamp_min(1.e-8)).clamp(0,1)
    z=before[:,:,2,None]+fraction*(after[:,:,2,None]-before[:,:,2,None])-METHOD['flat']['foot_radius']
    low=cross & (z<(i[None,None,:]+1)*step_height[:,None,None]+.005)
    return cross,low
