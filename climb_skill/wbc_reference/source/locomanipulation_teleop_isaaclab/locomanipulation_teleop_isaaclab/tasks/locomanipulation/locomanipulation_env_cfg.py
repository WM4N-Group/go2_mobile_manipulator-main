"""Only Flat/Rough blind tasks, sharing a standard PiPER robot and policy ABI."""
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelWithAdditiveBiasCfg, GaussianNoiseCfg
from ..legacy7999_events import randomize_joint_parameters
from locomanipulation_teleop_isaaclab.assets.go2_piper_standard_asset import GO2_CFG
import policy_contract as spec
import json

LEGACY = json.loads((spec.ROOT/'config/legacy7999_training.json').read_text())


def legacy_rough_generator():
    """Geometry/difficulty distribution from the saved 7999 training config."""
    kinds = {
        'flat': terrain_gen.MeshPlaneTerrainCfg,
        'boxes': terrain_gen.MeshRandomGridTerrainCfg,
        'star': terrain_gen.MeshStarTerrainCfg,
        'random_rough': terrain_gen.HfRandomUniformTerrainCfg,
        'hf_pyramid_slope': terrain_gen.HfPyramidSlopedTerrainCfg,
        'hf_pyramid_slope_inv': terrain_gen.HfInvertedPyramidSlopedTerrainCfg,
        'pyramid_stairs': terrain_gen.MeshPyramidStairsTerrainCfg,
        'pyramid_stairs_inv': terrain_gen.MeshInvertedPyramidStairsTerrainCfg,
    }
    saved = LEGACY['terrain_generator']
    sub = {}
    for name, cfg in saved['sub_terrains'].items():
        kwargs = {k: v for k, v in cfg.items() if k not in ('function', 'inverted')}
        sub[name] = kinds[name](**kwargs)
    kwargs = {k: v for k, v in saved.items() if k not in ('class_type', 'sub_terrains')}
    return TerrainGeneratorCfg(**kwargs, sub_terrains=sub)


def legacy_event(name):
    saved = LEGACY['events'][name]
    funcs = {
        'randomize_rigid_body_material': mdp.randomize_rigid_body_material,
        'randomize_rigid_body_com': mdp.randomize_rigid_body_com,
        'randomize_rigid_body_mass': mdp.randomize_rigid_body_mass,
        'apply_external_force_torque': mdp.apply_external_force_torque,
        'randomize_joint_parameters': randomize_joint_parameters,
        'randomize_actuator_gains': mdp.randomize_actuator_gains,
        'push_by_setting_velocity': mdp.push_by_setting_velocity,
    }
    params = dict(saved['params'])
    if 'asset_cfg' in params:
        asset = params['asset_cfg']
        params['asset_cfg'] = SceneEntityCfg(**{k:v for k,v in asset.items()
            if k in ('name','joint_names','body_names','preserve_order')})
    return EventTerm(func=funcs[saved['func'].split(':')[-1]],params=params,
        **{k:v for k,v in saved.items() if k not in ('func','params')})


def legacy_noise(name):
    saved = LEGACY[name]
    def gaussian(cfg):
        return GaussianNoiseCfg(**{k:v for k,v in cfg.items() if k!='func'})
    return NoiseModelWithAdditiveBiasCfg(noise_cfg=gaussian(saved['noise_cfg']),
        bias_noise_cfg=gaussian(saved['bias_noise_cfg']),
        sample_bias_per_component=saved['sample_bias_per_component'])


@configclass
class EventCfg:
    physics_material = legacy_event('physics_material')
    base_com = legacy_event('base_com')
    add_base_mass = legacy_event('add_base_mass')
    scale_all_link_masses = legacy_event('scale_all_link_masses')
    base_external_force_torque = legacy_event('base_external_force_torque')
    randomize_joint_parameters = legacy_event('randomize_joint_parameters')
    actuator_gains = legacy_event('actuator_gains')
    push_robot = legacy_event('push_robot')


@configclass
class Go2FlatEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.
    decimation = spec.DECIMATION
    action_space = 12
    observation_space = spec.FRAME_SIZE*spec.HISTORY
    state_space = 333
    observation_noise_model = legacy_noise('observation_noise_model')
    action_noise_model = legacy_noise('action_noise_model')
    desired_base_height = LEGACY['desired_base_height']
    desired_feet_height = LEGACY['desired_feet_height']
    desired_hip_offset = LEGACY['desired_hip_offset']
    sim = sim_utils.SimulationCfg(dt=spec.DT, render_interval=spec.DECIMATION,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,restitution=0.,
            friction_combine_mode='multiply',restitution_combine_mode='multiply'))
    scene = InteractiveSceneCfg(num_envs=2048, env_spacing=4., replicate_physics=True)
    robot = GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    events = EventCfg()
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane",
        collision_group=-1, physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,
            friction_combine_mode='multiply',restitution_combine_mode='multiply'))
    # Ground truth is for rewards/guards/evaluation, never actor input.
    # Isaac Sim 5.1 MJCF importer groups all rigid links under a "base" Xform.
    height_scanner = RayCasterCfg(prim_path="/World/envs/env_.*/Robot/base/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.,0.,1.)), ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=.2,size=(.6,.6)),
        mesh_prim_paths=["/World/ground"], debug_vis=False)
    contact_sensor = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/base/.*",
        history_length=3, update_period=spec.DT, track_air_time=True)
    command_curriculum_steps = 200000
    noise = True
    random_commands = True
    random_arm = True
    arm_motion = True
    termination_contact_force = 5.
    arm_tracking_limit = .12
    min_ground_clearance = .08


@configclass
class Go2RoughEnvCfg(Go2FlatEnvCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground",terrain_type="generator",
        terrain_generator=legacy_rough_generator(),
        max_init_terrain_level=LEGACY['max_init_terrain_level'],collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,
            friction_combine_mode='multiply',restitution_combine_mode='multiply'))
