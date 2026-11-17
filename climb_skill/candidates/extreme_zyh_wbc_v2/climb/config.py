"""Climb-only changes; the frozen WBC and Pace actuator source are unchanged."""
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
from locomanipulation_teleop_isaaclab.tasks.locomanipulation.locomanipulation_env_cfg import Go2FlatEnvCfg
from locomanipulation_teleop_isaaclab.tasks.locomanipulation.agents.rsl_rl_ppo_cfg import RoughPPORunnerCfg
from .core import StairSpec, StabilitySpec
from .terrain import generator
from .policy import ACTOR_SIZE, CRITIC_SIZE
from .settings import METHOD
import policy_contract as wbc

@configclass
class ClimbEnvCfg(Go2FlatEnvCfg):
    episode_length_s=45.
    observation_space=ACTOR_SIZE
    state_space=CRITIC_SIZE
    random_commands=False
    random_arm=False
    arm_motion=False
    stair_spec=StairSpec().to_dict()
    stability_spec=StabilitySpec().to_dict()
    post_success_seconds=0.  # evaluation extends the same physical episode after strict completion
    terrain=TerrainImporterCfg(prim_path='/World/ground',terrain_type='generator',
        terrain_generator=generator(StairSpec()),max_init_terrain_level=0,
        collision_group=-1,physics_material=Go2FlatEnvCfg().terrain.physics_material.copy())
    # A separate scanner preserves the WBC's local terrain/privileged feature contract.
    parkour_scanner=RayCasterCfg(prim_path='/World/envs/env_.*/Robot/base/base',
        offset=RayCasterCfg.OffsetCfg(pos=(.5,0.,2.)),ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=.1,size=(2.,1.),ordering='xy'),
        mesh_prim_paths=['/World/ground'],debug_vis=False)
    initial_stage=0
    random_initial_stage=True

    def __post_init__(self):
        self.scene.num_envs=1024
        for name in ('joint1','joint2','joint3','joint4','joint5','joint6'):
            self.robot.init_state.joint_pos[name]=0.

@configclass
class ClimbRunnerCfg(RoughPPORunnerCfg):
    experiment_name='go2_piper_climb_extreme_zyh_wbc_noamp_v2'
    max_iterations=20000
    save_interval=100
    policy=RslRlPpoActorCriticCfg(**RoughPPORunnerCfg().policy.to_dict())
    algorithm=RslRlPpoAlgorithmCfg(**RoughPPORunnerCfg().algorithm.to_dict())

    def __post_init__(self):
        contract=wbc.manifest()
        self.policy.actor_hidden_dims=list(contract['actor_hidden_dims'])
        self.policy.critic_hidden_dims=list(contract['critic_hidden_dims'])
        self.policy.class_name='climb.policy:WbcTerrainActorCritic'
        self.algorithm.class_name='climb.ppo:ExtremeZyhPPO'
        self.algorithm.learning_rate=METHOD['ppo']['learning_rate']
        self.algorithm.entropy_coef=METHOD['ppo']['entropy_coefficient']

    def configure_stability(self,settings):
        # Kept only as the entrypoint's configuration API. These are completion
        # report thresholds, not residual bounds or a teacher loss.
        StabilitySpec(**settings).validate()
