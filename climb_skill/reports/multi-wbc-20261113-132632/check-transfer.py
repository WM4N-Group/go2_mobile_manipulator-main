import json,sys
from pathlib import Path
from bootstrap import activate
activate(checkpoint=sys.argv[1])
import bootstrap
from climb.contract import verify_reference,validate_wbc_checkpoint
verify_reference();source=validate_wbc_checkpoint(sys.argv[1])
import torch
from rsl_rl.modules import ActorCritic
from climb.policy import ParkourActorCritic
import policy_contract as wbc

torch.set_num_threads(2);torch.manual_seed(42)
groups={'policy':['policy'],'critic':['critic']}
base_obs={'policy':torch.randn(16,300),'critic':torch.randn(16,333)}
origin=torch.tensor(getattr(wbc,'ARM_OBSERVATION_REFERENCE',wbc.HOME_ARM))
base_obs['policy'][:,294:300]=-origin
base_obs['critic'][:,294:300]=-origin
obs={k:torch.cat((v,torch.randn(16,231)),dim=-1) for k,v in base_obs.items()}
kwargs=dict(actor_hidden_dims=source['source_contract']['actor_hidden_dims'],critic_hidden_dims=source['source_contract']['critic_hidden_dims'],activation='elu')
base=ActorCritic(base_obs,groups,12,**kwargs);policy=ParkourActorCritic(obs,groups,12,**kwargs)
checkpoint=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
base.load_state_dict(checkpoint['model_state_dict'],strict=True)
info=policy.initialize_from_wbc(checkpoint['model_state_dict'])
with torch.no_grad():
 a=base.act_inference(base_obs);b=policy.act_inference(obs)
 c=base.evaluate(base_obs);d=policy.evaluate(obs)
 torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(c,d,rtol=0,atol=0)
 torch.testing.assert_close(base.std,policy.std,rtol=0,atol=0)
result=dict(reference_version=bootstrap.REFERENCE_VERSION,schema=wbc.SCHEMA,source_iteration=int(checkpoint['iter']),source_checkpoint=source['path'],source_sha256=source['sha256'],arm_observation_reference=origin.tolist(),max_action_difference=float((a-b).abs().max()),max_value_difference=float((c-d).abs().max()),**info,passed=True)
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
