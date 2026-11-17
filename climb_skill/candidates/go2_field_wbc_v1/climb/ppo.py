"""Upstream Go2 PPO optimizer selection, on the installed RSL-RL API."""
import torch
from rsl_rl.algorithms import PPO
from .field_core import FIELD

class FieldPPO(PPO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Go2RoughCfgPPO.algorithm.optimizer_class_name='AdamW', inherited by Field.
        if FIELD['optimizer']!='AdamW':raise ValueError('Pinned Field optimizer requires AdamW')
        self.optimizer=torch.optim.AdamW(self.policy.parameters(),lr=self.learning_rate,
            weight_decay=FIELD['weight_decay'])

    def update(self):
        losses=super().update()
        # The pinned PPO applies this floor once after all minibatch updates.
        with torch.no_grad():
            if hasattr(self.policy,'std'):
                self.policy.std.clamp_(min=FIELD['clip_min_std'])
            elif hasattr(self.policy,'log_std'):
                self.policy.log_std.clamp_(min=__import__('math').log(FIELD['clip_min_std']))
        return losses
