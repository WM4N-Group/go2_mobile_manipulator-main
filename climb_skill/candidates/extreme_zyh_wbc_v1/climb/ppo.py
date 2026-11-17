"""Installed RSL PPO with user-selected zyh V1 AMP/reference and PPO settings."""
import torch
from rsl_rl.algorithms import PPO
from .settings import METHOD,ROOT
from .amp import AMP,AMPConfig

class ExtremeZyhPPO(PPO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=dict(METHOD['amp']);cfg['dataset']=str(ROOT/cfg['dataset'])
        self.amp=AMP(AMPConfig(**cfg),self.device)
        self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=self.learning_rate)
        # Installed RSL uses the same V1 adaptive-KL bounds: 1e-5 .. 1e-2.
        # No V22-only learning-rate cap or standard-deviation clamp is applied.

    def process_env_step(self,obs,rewards,dones,extras):
        batch=extras.get('amp_transition')
        if batch is None:raise RuntimeError('Missing fresh before/after AMP physics states')
        # RslRlVecEnvWrapper returns int64 0/1, whereas V1's AMP expects bool.
        # Bitwise ~ on an integer zero is -1, which would disable every sample.
        shaped,fraction=self.amp.transition(batch['before'],batch['after'],batch['before_gate'],
            batch['after_gate'],dones.bool(),.02,movement=batch['movement'])
        extras.setdefault('log',{}).update(self.amp.last_diagnostics)
        extras['log']['AMP/eligible_fraction']=fraction
        super().process_env_step(obs,rewards+shaped,dones,extras)

    def update(self):
        losses=super().update()
        # RSL's runner invokes update outside inference_mode. AMP samples copied
        # into its normal replay buffer therefore support discriminator gradients.
        losses.update(self.amp.update())
        return losses
