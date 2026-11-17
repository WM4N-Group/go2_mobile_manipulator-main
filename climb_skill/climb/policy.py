"""Parkour-inspired terrain residuals, with an exact WBC warm start."""
import torch
from torch import nn
from rsl_rl.modules import ActorCritic

SCAN_SIZE=231
ACTOR_SIZE=300+SCAN_SIZE
CRITIC_SIZE=333+SCAN_SIZE
CONTEXT_SIZE=5  # four route phases + continuous residual gate; separate from frozen WBC inputs


class TerrainResidual(nn.Module):
    def __init__(self, base, proprio_size, output_size):
        super().__init__()
        self.base=base
        self.proprio_size=proprio_size
        # The proprioceptive input lets terrain corrections depend on gait/state.
        self.encoder=nn.Sequential(nn.Linear(SCAN_SIZE,128),nn.ELU(),
            nn.Linear(128,64),nn.ELU(),nn.Linear(64,32),nn.ELU())
        self.correction=nn.Sequential(nn.Linear(proprio_size+32,128),nn.ELU(),nn.Linear(128,output_size))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, observation):
        proprio=observation[...,:self.proprio_size]
        terrain=self.encoder(observation[...,self.proprio_size:])
        return self.base(proprio)+self.correction(torch.cat((proprio,terrain),dim=-1))


class ParkourActorCritic(ActorCritic):
    def __init__(self,obs,obs_groups,num_actions,**kwargs):
        if obs['policy'].shape[-1]!=ACTOR_SIZE or obs['critic'].shape[-1]!=CRITIC_SIZE:
            raise ValueError('Parkour Climb requires actor531/critic564')
        if kwargs.get('actor_obs_normalization') or kwargs.get('critic_obs_normalization'):
            raise ValueError('WBC warm-start contract requires unnormalized base observations')
        if obs_groups!={'policy':['policy'],'critic':['critic']}:
            raise ValueError('Unexpected observation grouping')
        base_obs={'policy':obs['policy'][...,:300],'critic':obs['critic'][...,:333]}
        super().__init__(base_obs,obs_groups,num_actions,**kwargs)
        self.actor=TerrainResidual(self.actor,300,num_actions)
        self.critic=TerrainResidual(self.critic,333,1)

    def initialize_from_wbc(self,source):
        """Require every base tensor and retain only newly initialized terrain tensors."""
        current=self.state_dict()
        mapped={}
        for key,value in source.items():
            target=key.replace('actor.','actor.base.',1) if key.startswith('actor.') else key
            if key.startswith('critic.'):target=key.replace('critic.','critic.base.',1)
            if target not in current or current[target].shape!=value.shape:
                raise ValueError(f'Incompatible WBC tensor: {key}')
            mapped[target]=value
        base_keys={k for k in current if k.startswith(('actor.base.','critic.base.')) or k in ('std','log_std')}
        if set(mapped)!=base_keys:
            raise ValueError(f'Incomplete WBC transfer: {base_keys-set(mapped)}')
        current.update(mapped)
        self.load_state_dict(current,strict=True)
        return {'strict_base_load':True,'full_network_strict_load':False,
            'base_tensors_copied':len(mapped),'terrain_tensors_initialized':len(current)-len(mapped),
            'initial_terrain_correction':0.,'base_trainable':True}


class BoundedTerrainResidual(TerrainResidual):
    def __init__(self, base, proprio_size, output_size, residual_limit=None, flat_limit=None):
        super().__init__(base,proprio_size,output_size)
        self.correction=nn.Sequential(nn.Linear(proprio_size+32+4,128),nn.ELU(),nn.Linear(128,output_size))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.residual_limit=residual_limit
        self.flat_limit=flat_limit

    def forward(self, observation):
        n=self.proprio_size
        proprio=observation[...,:n]
        terrain=self.encoder(observation[...,n:n+SCAN_SIZE])
        context=observation[...,n+SCAN_SIZE:]
        correction=self.correction(torch.cat((proprio,terrain,context[...,:4]),dim=-1))
        if self.residual_limit is not None:
            limit=self.flat_limit+(self.residual_limit-self.flat_limit)*context[...,4:5].clamp(0.,1.)
            correction=limit*torch.tanh(correction)
        return self.base(proprio)+correction


class FrozenWBCActorCritic(ParkourActorCritic):
    """Frozen original actor + bounded correction; original critic remains trainable."""
    def __init__(self,obs,obs_groups,num_actions,residual_limit=2.,flat_residual_limit=.1,**kwargs):
        if not 0 < flat_residual_limit <= residual_limit:
            raise ValueError('Invalid residual bounds')
        if obs['climb_context'].shape[-1]!=CONTEXT_SIZE:
            raise ValueError('Expected four phase indicators and one residual gate')
        super().__init__(obs,obs_groups,num_actions,**kwargs)
        self.actor=BoundedTerrainResidual(self.actor.base,300,num_actions,residual_limit,flat_residual_limit)
        self.critic=BoundedTerrainResidual(self.critic.base,333,1)
        self.actor.base.requires_grad_(False)

    def get_actor_obs(self,obs):
        return torch.cat((obs['policy'],obs['climb_context']),dim=-1)

    def get_critic_obs(self,obs):
        return torch.cat((obs['critic'],obs['climb_context']),dim=-1)

    def initialize_from_wbc(self,source):
        info=super().initialize_from_wbc(source)
        self.actor.base.requires_grad_(False)
        return {**info,'base_trainable':False,'actor_base_trainable':False,
            'critic_base_trainable':True,'teacher':'frozen_original_actor_base',
            'actor_residual_limit':self.actor.residual_limit,
            'flat_residual_limit':self.actor.flat_limit}

    def teacher_loss(self,obs,student_mean):
        # Same sampled (possibly noisy) WBC-compatible inputs, never a future state.
        with torch.no_grad():
            teacher=self.actor.base(obs['policy'][...,:300])
        weight=obs['wbc_teacher_weight'].squeeze(-1).clamp(0.,1.)
        return ((student_mean-teacher).square().mean(-1)*weight).mean()
