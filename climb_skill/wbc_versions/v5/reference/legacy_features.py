"""Pure tensor helper matching the original 7999 terrain-pitch calculation."""
import torch


def terrain_pitch_from_heights(heights, resolution=.2, size_x=.6):
    heights = torch.nan_to_num(heights,nan=0.,posinf=1.,neginf=-1.).clamp(-5.,5.)
    count = int(round(size_x/resolution))+1
    half = int(count/2)
    back = (torch.arange(0,heights.shape[1],count,device=heights.device)[:,None]
            +torch.arange(half,device=heights.device)).flatten()
    front = (torch.arange(half,heights.shape[1],count,device=heights.device)[:,None]
             +torch.arange(half,device=heights.device)).flatten()
    delta = heights[:,front].mean(-1)-heights[:,back].mean(-1)
    return -torch.atan2(delta,torch.full_like(delta,(count/2)*resolution))
