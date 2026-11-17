# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# SPDX-License-Identifier: BSD-3-Clause
"""rsl-rl 3.3 feed-forward PPO with an online frozen-WBC action loss.

The clipped PPO/value/KL update follows rsl_rl.algorithms.PPO. Unsupported
augmentation, RND and distributed modes are rejected instead of silently skipped.
"""
import torch
from rsl_rl.algorithms import PPO


class WBCPreservingPPO(PPO):
    def __init__(self,*args,teacher_loss_coef=1.,max_learning_rate=3.e-4,**kwargs):
        super().__init__(*args,**kwargs)
        if self.rnd or self.symmetry or self.is_multi_gpu or self.policy.is_recurrent:
            raise ValueError('WBCPreservingPPO supports single-device feed-forward PPO only')
        if teacher_loss_coef <= 0:
            raise ValueError('A positive WBC teacher coefficient is required')
        self.teacher_loss_coef=teacher_loss_coef
        if not 1.e-5 <= self.learning_rate <= max_learning_rate:
            raise ValueError('Expected 1e-5 <= learning_rate <= max_learning_rate')
        self.max_learning_rate=max_learning_rate
        # Exclude the frozen actor explicitly, including from optimizer snapshots.
        self.optimizer=torch.optim.Adam(
            [p for p in self.policy.parameters() if p.requires_grad],lr=self.learning_rate)

    def update(self):
        totals=dict(value=0.,surrogate=0.,entropy=0.,wbc_teacher=0.)
        batches=self.storage.mini_batch_generator(self.num_mini_batches,self.num_learning_epochs)
        for obs,actions,values,advantages,returns,old_logp,old_mu,old_sigma,_,_ in batches:
            if self.normalize_advantage_per_mini_batch:
                advantages=(advantages-advantages.mean())/(advantages.std()+1.e-8)
            self.policy.act(obs)
            logp=self.policy.get_actions_log_prob(actions)
            predicted=self.policy.evaluate(obs)
            mu,sigma,entropy=self.policy.action_mean,self.policy.action_std,self.policy.entropy
            if self.desired_kl is not None and self.schedule=='adaptive':
                with torch.no_grad():
                    kl=(torch.log(sigma/old_sigma+1.e-5)
                        +(old_sigma.square()+(old_mu-mu).square())/(2.*sigma.square())-.5).sum(-1).mean()
                    if kl>2.*self.desired_kl:
                        self.learning_rate=max(1.e-5,self.learning_rate/1.5)
                    elif 0.<kl<self.desired_kl/2.:
                        self.learning_rate=min(self.max_learning_rate,self.learning_rate*1.5)
                    for group in self.optimizer.param_groups:
                        group['lr']=self.learning_rate
            ratio=(logp-old_logp.squeeze(-1)).exp()
            advantage=advantages.squeeze(-1)
            surrogate=torch.maximum(-advantage*ratio,
                -advantage*ratio.clamp(1.-self.clip_param,1.+self.clip_param)).mean()
            if self.use_clipped_value_loss:
                clipped=values+(predicted-values).clamp(-self.clip_param,self.clip_param)
                value_loss=torch.maximum((predicted-returns).square(),(clipped-returns).square()).mean()
            else:
                value_loss=(predicted-returns).square().mean()
            teacher=self.policy.teacher_loss(obs,mu)
            loss=surrogate+self.value_loss_coef*value_loss-self.entropy_coef*entropy.mean()
            loss=loss+self.teacher_loss_coef*teacher
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
            self.optimizer.step()
            for key,val in [('value',value_loss),('surrogate',surrogate),('entropy',entropy.mean()),('wbc_teacher',teacher)]:
                totals[key]+=val.item()
        self.storage.clear()
        return {k:v/(self.num_learning_epochs*self.num_mini_batches) for k,v in totals.items()}
