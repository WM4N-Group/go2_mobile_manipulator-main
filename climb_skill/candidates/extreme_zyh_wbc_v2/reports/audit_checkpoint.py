"""CPU audit of the actual no-AMP engineering checkpoint and WBC teacher."""
from pathlib import Path
import hashlib,json,sys,tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bootstrap import activate
SOURCE=Path('/mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt')
activate(SOURCE)
import torch
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage
from climb.policy import WbcTerrainActorCritic
from climb.ppo import ExtremeZyhPPO
from climb.core import StairSpec,StabilitySpec
from climb.contract import validate_climb_checkpoint,sha256

def equal(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:equal(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)

run=sorted((ROOT/'outputs').glob('*_engineering_noamp'))[-1]
assert json.loads((run/'completed.json').read_text())['engineering_smoke']
path=run/'model_1.pt'
spec=StairSpec(**json.loads((ROOT/'config/stairs.json').read_text())).to_dict()
stability=StabilitySpec(**json.loads((ROOT/'config/stability.json').read_text())).to_dict()
validate_climb_checkpoint(path,spec,stability)
saved=torch.load(path,map_location='cpu',weights_only=False)
source=torch.load(SOURCE,map_location='cpu',weights_only=False)['model_state_dict']
assert sha256(SOURCE)=='eaf224d18249cd4919dc21d4b92105f7d4bf27e65ca10566c1ff6352241d9801'
state=saved['model_state_dict']
assert all(torch.isfinite(v).all() for v in state.values())
assert 'amp_state' not in saved['infos']
assert saved['infos']['wbc_teacher_source_sha256']==sha256(SOURCE)
assert bytes(state['wbc_teacher_source_hash'].tolist()).hex()==sha256(SOURCE)
for k,v in source.items():
    if k.startswith('actor.'):equal(state[k.replace('actor.','wbc_teacher.',1)],v)
equal(state['wbc_teacher_std'],source['std'])
changes={}
for prefix in ('actor','critic'):
    changes[prefix+'_base_changed_tensors']=sum(not torch.equal(v,state[k.replace(prefix+'.',prefix+'.base.',1)]) for k,v in source.items() if k.startswith(prefix+'.'))
    assert changes[prefix+'_base_changed_tensors']>0
    changes[prefix+'_terrain_projection_max_abs']=float(state[prefix+'.height_projection.weight'].abs().max())
    assert changes[prefix+'_terrain_projection_max_abs']>0
obs=TensorDict({'policy':torch.randn(8,531),'critic':torch.randn(8,564),'wbc_flat_mask':torch.ones(8,1)},batch_size=[8])
groups={'policy':['policy'],'critic':['critic']}
def policy():return WbcTerrainActorCritic(obs,groups,12,actor_hidden_dims=[128]*3,critic_hidden_dims=[128]*3,activation='elu')
net=policy();net.load_state_dict(state,strict=True)
algorithm=ExtremeZyhPPO(net,RolloutStorage('rl',8,24,obs,[12],'cpu'),device='cpu')
assert not hasattr(algorithm,'amp')
assert all(not p.requires_grad for p in net.wbc_teacher.parameters())
optimized={id(p) for g in algorithm.optimizer.param_groups for p in g['params']}
assert all(id(p) not in optimized for p in net.wbc_teacher.parameters())
algorithm.optimizer.load_state_dict(saved['optimizer_state_dict'])
equal(algorithm.optimizer.state_dict(),saved['optimizer_state_dict'])
restored=policy();restored.load_state_dict(state,strict=True)
with torch.no_grad():
    equal(net.act_inference(obs),restored.act_inference(obs))
    equal(net.evaluate(obs),restored.evaluate(obs))
    equal(net.flat_wbc_loss(obs)[0],restored.flat_wbc_loss(obs)[0])
    equal(net.act_inference(obs.exclude('wbc_flat_mask')),net.act_inference(obs))
for k,v in saved['infos']['climb_curriculum'].items():assert v.shape==(8,),k
transfer=json.loads((run/'params/transfer_check.json').read_text())
assert transfer['base_tensors_copied']==17 and transfer['teacher_frozen']
assert transfer['max_initial_action_difference']==transfer['max_initial_value_difference']==0.
with tarfile.open(run/'params/climb-source.tar.gz') as archive:
    snap=json.load(archive.extractfile('SHA256.json'))
    assert snap==json.loads((ROOT/'SHA256.json').read_text())
    for name,digest in snap.items():assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,name
report={'passed':True,'engineering_only':True,'capability_validated':False,
    'run':str(run),'checkpoint':str(path),'checkpoint_sha256':sha256(path),
    'source_manifest_sha256':sha256(ROOT/'SHA256.json'),'source_checkpoint_sha256':sha256(SOURCE),
    'initial_transfer':transfer,**changes,'amp_enabled':False,'motion_reference_enabled':False,
    'teacher_matches_original_actor_and_std_exactly':True,'teacher_excluded_from_optimizer':True,
    'teacher_source_hash_matches_original':True,'policy_value_kl_reload_equal':True,
    'inference_needs_no_teacher_label':True,'ppo_optimizer_reload_equal':True,
    'curriculum_state_present':True,'source_archive_verified':True}
(ROOT/'reports/checkpoint-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
