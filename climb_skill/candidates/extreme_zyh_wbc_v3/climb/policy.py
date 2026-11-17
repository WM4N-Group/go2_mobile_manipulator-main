"""Source-matched WBC MLP plus the existing 231-ray terrain adapter.

The zero-initialized first-hidden-layer projection is algebraically equivalent
 to concatenating the terrain encoding at the MLP input. No action residual,
phase input or action gate is used. A frozen source actor supplies a flat-only KL loss.
"""
import copy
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
        if self.state_dependent_std:
            raise ValueError('Source WBC teacher requires the original state-independent exploration')
        self.wbc_teacher=copy.deepcopy(self.actor.base).requires_grad_(False).eval()
        self.register_buffer('wbc_teacher_std',torch.ones(num_actions))
        self.register_buffer('wbc_teacher_initialized',torch.tensor(False))
        self.register_buffer('wbc_teacher_source_hash',torch.zeros(32,dtype=torch.uint8))

    def initialize_from_wbc(self,source,source_sha256=None):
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
        self.wbc_teacher.load_state_dict(self.actor.base.state_dict(),strict=True)
        self.wbc_teacher.requires_grad_(False).eval()
        with torch.no_grad():
            self.wbc_teacher_std.copy_(self.std if self.noise_std_type=='scalar' else self.log_std.exp())
            self.wbc_teacher_initialized.fill_(True)
            if source_sha256 is not None:
                self.wbc_teacher_source_hash.copy_(torch.tensor(list(bytes.fromhex(source_sha256)),device=self.wbc_teacher_source_hash.device,dtype=torch.uint8))
        return {'base_tensors_copied':len(mapped),'actor_base_trainable':True,
            'critic_base_trainable':True,'terrain_encoder':[231,128,64,32],
            'terrain_activation':'CELU','terrain_first_layer_projection_zero_initialized':True,
            'action_residual':False,'gate':False,'teacher_loss':True,'teacher_frozen':True,
            'teacher_source_sha256':source_sha256}

    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'wbc_teacher'):self.wbc_teacher.eval()
        return self

    def flat_wbc_loss(self,obs):
        """Mean-only Gaussian KL with the frozen teacher covariance on both sides.

        The WBC specifies nominal actions, not the student's exploration noise.
        Neither student std nor teacher parameters receive this loss's gradient.
        """
        if not self.wbc_teacher_initialized:
            raise RuntimeError('Initialize or restore the source WBC teacher before training')
        mask=obs['wbc_flat_mask'].reshape(-1).detach()
        if not torch.isfinite(mask).all() or ((mask!=0)&(mask!=1)).any():
            raise ValueError('Expected current binary geometry labels for WBC flat retention')
        actor_obs=self.get_actor_obs(obs)
        mean=self.actor(actor_obs)
        with torch.no_grad():
            teacher_mean=self.wbc_teacher(actor_obs[:,:300])
            teacher_sigma=self.wbc_teacher_std.clamp_min(1.e-6)
        divergence=((teacher_mean-mean).square()/(2*teacher_sigma.square())).sum(-1)
        return (divergence*mask).mean(),mask.mean()
