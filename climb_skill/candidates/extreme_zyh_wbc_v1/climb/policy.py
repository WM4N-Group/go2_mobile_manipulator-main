"""Source-matched WBC MLP plus the existing 231-ray terrain adapter.

The zero-initialized first-hidden-layer projection is algebraically equivalent
 to concatenating the terrain encoding at the MLP input. No action residual,
 phase input, gate, frozen actor or teacher loss is used.
"""
import torch
from torch import nn
from rsl_rl.modules import ActorCritic
from .settings import METHOD

SCAN_SIZE=231
ACTOR_SIZE=531
CRITIC_SIZE=564

class WbcTerrainNetwork(nn.Module):
    def __init__(self,base,proprio_size):
        super().__init__()
        self.base=base
        self.proprio_size=proprio_size
        dims=[SCAN_SIZE,*METHOD['encoder_hidden_dims'],METHOD['encoder_output_size']]
        if METHOD['encoder_activation']!='CELU':raise ValueError('Pinned terrain encoder requires CELU')
        layers=[]
        for i,(a,b) in enumerate(zip(dims,dims[1:])):
            layers.append(nn.Linear(a,b))
            if i<len(dims)-2:layers.append(nn.CELU())
        self.encoder=nn.Sequential(*layers)
        self.height_projection=nn.Linear(dims[-1],base[0].out_features,bias=False)
        nn.init.zeros_(self.height_projection.weight)

    def forward(self,obs):
        hidden=self.base[0](obs[...,:self.proprio_size])
        hidden=hidden+self.height_projection(self.encoder(obs[...,self.proprio_size:]))
        for layer in list(self.base)[1:]:hidden=layer(hidden)
        return hidden

class WbcTerrainActorCritic(ActorCritic):
    def __init__(self,obs,obs_groups,num_actions,**kwargs):
        if obs['policy'].shape[-1]!=ACTOR_SIZE or obs['critic'].shape[-1]!=CRITIC_SIZE:
            raise ValueError('Terrain adapter requires actor531/critic564')
        if kwargs.get('actor_obs_normalization') or kwargs.get('critic_obs_normalization'):
            raise ValueError('Keep the original WBC unnormalized observation contract')
        base_obs={'policy':obs['policy'][...,:300],'critic':obs['critic'][...,:333]}
        super().__init__(base_obs,obs_groups,num_actions,**kwargs)
        self.actor=WbcTerrainNetwork(self.actor,300)
        self.critic=WbcTerrainNetwork(self.critic,333)

    def initialize_from_wbc(self,source):
        current=self.state_dict();mapped={}
        for key,value in source.items():
            target=key
            for prefix in ('actor.','critic.'):
                if key.startswith(prefix):target=key.replace(prefix,prefix+'base.',1)
            if target not in current or current[target].shape!=value.shape:
                raise ValueError(f'Incompatible WBC tensor {key}')
            mapped[target]=value
        expected={k for k in current if k.startswith(('actor.base.','critic.base.')) or k in ('std','log_std')}
        if set(mapped)!=expected:raise ValueError('Incomplete WBC network transfer')
        current.update(mapped);self.load_state_dict(current,strict=True)
        self.requires_grad_(True)
        return {'base_tensors_copied':len(mapped),'actor_base_trainable':True,
            'critic_base_trainable':True,'terrain_encoder':[231,128,64,32],
            'terrain_activation':'CELU','terrain_first_layer_projection_zero_initialized':True,
            'action_residual':False,'gate':False,'teacher_loss':False}
