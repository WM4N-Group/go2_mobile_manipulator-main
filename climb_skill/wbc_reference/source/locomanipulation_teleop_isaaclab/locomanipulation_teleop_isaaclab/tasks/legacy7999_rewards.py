# BSD-3-Clause; original project LICENSE applies.
# Exact active reward functions from upstream 4f735d06848d3230055832f260d73e9f90133186.
import torch
from isaaclab.utils import math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation


def track_height_exp(self) -> torch.Tensor:
    height_data_scanner = self._height_scanner.data.ray_hits_w[..., 2]
    height_data_scanner = torch.nan_to_num(height_data_scanner, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data_scanner = torch.clip(height_data_scanner, min=-5, max=5)
    mean_height_ray = torch.mean(height_data_scanner, dim=1)

    height_error = torch.square(self.cfg.desired_base_height + mean_height_ray  + self._pose_commands[:,1] - self._robot.data.root_state_w[:, 2])
    height_error_mapped = torch.exp(-height_error / 0.01)
    return height_error_mapped

def track_lin_vel_xy_exp(self) -> torch.Tensor:
    lin_vel_error = torch.sum(torch.square(self._velocity_commands[:, :2] - self._robot.data.root_lin_vel_b[:, :2]), dim=1)
    lin_vel_error_mapped = torch.exp(-lin_vel_error / 0.10)
    return lin_vel_error_mapped

def track_lin_vel_z_l2(self) -> torch.Tensor:
    z_vel_error = torch.square(self._robot.data.root_lin_vel_b[:, 2])
    return z_vel_error

def track_orientation_l2(self) -> torch.Tensor:
    height_data_scanner = self._height_scanner.data.ray_hits_w[..., 2]
    height_data_scanner = torch.nan_to_num(height_data_scanner, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data_scanner = torch.clip(height_data_scanner, min=-5, max=5)

    height_map_resolution = self._height_scanner.cfg.pattern_cfg.resolution
    height_map_x_points = int(round(self._height_scanner.cfg.pattern_cfg.size[0] / height_map_resolution)) + 1
    distance_between_front_and_back = (height_map_x_points / 2) * height_map_resolution

    cols_back = torch.arange(0, height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(
        int(height_map_x_points / 2)
    )
    cols_back = cols_back.flatten().to(height_data_scanner.device)
    selected_height_data_back = height_data_scanner[:, cols_back]

    cols_front = torch.arange(int(height_map_x_points / 2), height_data_scanner.shape[1], height_map_x_points).unsqueeze(
        1
    ) + torch.arange(int(height_map_x_points / 2))
    cols_front = cols_front.flatten().to(height_data_scanner.device)
    selected_height_data_front = height_data_scanner[:, cols_front]

    mean_height_ray_front = torch.mean(selected_height_data_front, dim=1)
    mean_height_ray_back = torch.mean(selected_height_data_back, dim=1)
    delta_z = mean_height_ray_front - mean_height_ray_back
    delta_s = torch.tensor(distance_between_front_and_back).to(self.device)
    terrain_pitch = -torch.atan2(delta_z, delta_s)
    terrain_roll = torch.zeros_like(terrain_pitch)

    root_roll_w, root_pitch_w, _ = math_utils.euler_xyz_from_quat(self._robot.data.root_quat_w)
    root_roll_w = torch.atan2(torch.sin(root_roll_w), torch.cos(root_roll_w))
    root_pitch_w = torch.atan2(torch.sin(root_pitch_w), torch.cos(root_pitch_w))

    base_orientation = torch.square(terrain_pitch + self._pose_commands[:,0] - root_pitch_w) + torch.square(terrain_roll - root_roll_w)
    return base_orientation

def track_ang_vel_xy_l2(self) -> torch.Tensor:
    ang_vel_error = torch.sum(torch.square(self._robot.data.root_ang_vel_b[:, :2]), dim=1)
    return ang_vel_error

def track_ang_vel_z_exp(self) -> torch.Tensor:
    yaw_rate_error = torch.square(self._velocity_commands[:, 2] - self._robot.data.root_ang_vel_b[:, 2])
    yaw_rate_error_mapped = torch.exp(-yaw_rate_error / 0.25)
    return yaw_rate_error_mapped

def undesired_contacts(self) -> torch.Tensor:
    net_contact_forces = self._contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, self._undesired_contact_body_ids], dim=-1), dim=1)[
        0
    ] > 1.0
    contacts = torch.sum(is_contact, dim=1)
    return contacts

def action_rate_l2(self) -> torch.Tensor:
    action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)
    return action_rate

def action_smoothness_l2(self) -> torch.Tensor:
    action_smoothness = torch.sum(
        torch.square(self._actions - 2 * self._previous_actions + self._previous_previous_actions), dim=1
    )
    return action_smoothness

def joints_acc_l2(self) -> torch.Tensor:
    joints_accel = torch.sum(torch.square(self._robot.data.joint_acc), dim=1)
    return joints_accel

def joints_torques_l2(self) -> torch.Tensor:
    joints_torques = torch.sum(torch.square(self._robot.data.applied_torque), dim=1)
    return joints_torques

def joints_energy_l1(self) -> torch.Tensor:
    joints_energy = torch.sum(torch.abs(self._robot.data.applied_torque * self._robot.data.joint_vel), dim=1)
    return joints_energy

def feet_height_clearance_periodic(self) -> torch.Tensor:
    height_data_scanner = self._height_scanner.data.ray_hits_w[..., 2]
    height_data_scanner = torch.nan_to_num(height_data_scanner, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data_scanner = torch.clip(height_data_scanner, min=-5, max=5)

    height_map_resolution = self._height_scanner.cfg.pattern_cfg.resolution
    height_map_x_points = int(round(self._height_scanner.cfg.pattern_cfg.size[0] / height_map_resolution)) + 1

    cols_back = torch.arange(0, height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(
        int(height_map_x_points / 2)
    )
    cols_back = cols_back.flatten().to(height_data_scanner.device)
    selected_height_data_back = height_data_scanner[:, cols_back]

    cols_front = torch.arange(int(height_map_x_points / 2), height_data_scanner.shape[1], height_map_x_points).unsqueeze(
        1
    ) + torch.arange(int(height_map_x_points / 2))
    cols_front = cols_front.flatten().to(height_data_scanner.device)
    selected_height_data_front = height_data_scanner[:, cols_front]

    mean_height_ray_front = torch.mean(selected_height_data_front, dim=1)
    mean_height_ray_back = torch.mean(selected_height_data_back, dim=1)
    should_move = torch.norm(self._velocity_commands[:, :3], dim=1) > 0.01
    contact_periodic_on = self._phase_signal < self._duty_factor

    feet_z_target_error = self.cfg.desired_feet_height + torch.cat(
        (mean_height_ray_front.unsqueeze(1).expand(-1, 2), mean_height_ray_back.unsqueeze(1).expand(-1, 2)), dim=1
    ) - self._robot.data.body_pos_w[:, self._feet_ids_robot, 2]
    feet_z_target_error = torch.where(feet_z_target_error < 0.0, feet_z_target_error * 0.2, feet_z_target_error)
    feet_z_target_error = torch.abs(feet_z_target_error)
    feet_z_target_error = torch.clamp(feet_z_target_error, min=0.0, max=self.cfg.desired_feet_height)

    feet_height_clearance_periodic_fl = torch.exp(-feet_z_target_error[:, 0] / 0.01) * should_move * ~contact_periodic_on[
        :, 0
    ]
    feet_height_clearance_periodic_fr = torch.exp(-feet_z_target_error[:, 1] / 0.01) * should_move * ~contact_periodic_on[
        :, 1
    ]
    feet_height_clearance_periodic_rl = torch.exp(-feet_z_target_error[:, 2] / 0.01) * should_move * ~contact_periodic_on[
        :, 2
    ]
    feet_height_clearance_periodic_rr = torch.exp(-feet_z_target_error[:, 3] / 0.01) * should_move * ~contact_periodic_on[
        :, 3
    ]
    feet_height_clearance_periodic = feet_height_clearance_periodic_fl + feet_height_clearance_periodic_fr
    feet_height_clearance_periodic += feet_height_clearance_periodic_rl + feet_height_clearance_periodic_rr
    return feet_height_clearance_periodic

def feet_to_hip_distance_l2(self) -> torch.Tensor:
    should_move = torch.norm(self._velocity_commands[:, :3], dim=1) > 0.01
    rot_w2h = math_utils.matrix_from_quat(math_utils.yaw_quat(self._robot.data.root_quat_w))
    feet_to_base_w = self._robot.data.body_pos_w[:, self._feet_ids_robot, :3] - self._robot.data.root_state_w[
        :, :3
    ].unsqueeze(1)
    feet_to_base_h = torch.matmul(rot_w2h.transpose(1, 2), feet_to_base_w.transpose(1, 2))

    hip_to_base_w = self._robot.data.body_pos_w[:, self._hip_ids_robot, :3] - self._robot.data.root_state_w[
        :, :3
    ].unsqueeze(1)
    hip_to_base_h = torch.matmul(rot_w2h.transpose(1, 2), hip_to_base_w.transpose(1, 2))

    desired_hip_offset = self._desired_hip_offset
    feet_to_hip_distance_x = torch.square(feet_to_base_h[:, 0] - hip_to_base_h[:, 0])
    feet_to_hip_distance_y = torch.square(feet_to_base_h[:, 1] + desired_hip_offset.unsqueeze(0) - hip_to_base_h[:, 1])
    feet_to_hip_distance = -torch.mean(torch.sqrt(feet_to_hip_distance_x + feet_to_hip_distance_y), dim=1)
    feet_to_hip_distance = feet_to_hip_distance * torch.where(
        should_move, torch.ones_like(feet_to_hip_distance), torch.full_like(feet_to_hip_distance, 3.0)
    )
    return feet_to_hip_distance

def feet_vertical_surface_contacts(self) -> torch.Tensor:
    forces_z = torch.abs(self._contact_sensor.data.net_forces_w[:, self._feet_contact_sensor_ids, 2])
    forces_xy = torch.linalg.norm(self._contact_sensor.data.net_forces_w[:, self._feet_contact_sensor_ids, :2], dim=2)
    feet_vertical_surface_contacts = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    feet_vertical_surface_contacts *= torch.clamp(-self._robot.data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return feet_vertical_surface_contacts

def periodic_contact_suggestion(self) -> torch.Tensor:
    contacts_foot = (
        self._contact_sensor.data.net_forces_w_history[:, :, self._feet_contact_sensor_ids, :].norm(dim=-1).max(dim=1)[0]
        > 1.0
    )
    should_move = torch.norm(self._velocity_commands[:, :3], dim=1) > 0.01
    contact_periodic_on = self._phase_signal < self._duty_factor
    periodic_contact_suggestion = (
        torch.sum(contact_periodic_on * contacts_foot, dim=1) + torch.sum(~contact_periodic_on * ~contacts_foot, dim=1)
    ) * should_move / 4.0
    return periodic_contact_suggestion

def stance_contact_suggestion(self) -> torch.Tensor:
    contacts_foot = (
        self._contact_sensor.data.net_forces_w_history[:, :, self._feet_contact_sensor_ids, :].norm(dim=-1).max(dim=1)[0]
        > 1.0
    )
    should_move = torch.norm(self._velocity_commands[:, :3], dim=1) > 0.01
    stance_contact_suggestion = torch.sum(contacts_foot, dim=1) * ~should_move / 4.0
    return stance_contact_suggestion

def _get_privileged_observation(self):
    asset_cfg = SceneEntityCfg("robot", joint_names=[".*"])
    asset: Articulation = self.scene[asset_cfg.name]

    # PD of the joints
    hip_stiffness = asset.actuators["hip"].stiffness
    thigh_stiffness = asset.actuators["thigh"].stiffness
    calf_stiffness = asset.actuators["calf"].stiffness

    hip_damping = asset.actuators["hip"].damping
    thigh_damping = asset.actuators["thigh"].damping
    calf_damping = asset.actuators["calf"].damping

    default_stiffness = asset.data.default_joint_stiffness[0][0]
    default_damping = asset.data.default_joint_damping[0][0]

    # height error
    height_data_scanner = self._height_scanner.data.ray_hits_w[..., 2]
    height_data_scanner = torch.nan_to_num(height_data_scanner, nan=0.0, posinf=1.0, neginf=-1.0)
    height_data_scanner = torch.clip(height_data_scanner, min=-5, max=5) # Handle inf values
    mean_height_ray = torch.mean(height_data_scanner, dim=1)
    height_error = torch.abs(self.cfg.desired_base_height + mean_height_ray - self._robot.data.root_state_w[:, 2])

    # terrain orientation
    height_map_resolution = self._height_scanner.cfg.pattern_cfg.resolution
    height_map_x_points = int(round(self._height_scanner.cfg.pattern_cfg.size[0] / height_map_resolution)) + 1
    height_map_y_points = int(round(self._height_scanner.cfg.pattern_cfg.size[1] / height_map_resolution))
    distance_between_front_and_back = (height_map_x_points/2)* height_map_resolution

    cols_back = torch.arange(0, height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(int(height_map_x_points/2))
    cols_back = cols_back.flatten().to(height_data_scanner.device)
    selected_height_data_back = height_data_scanner[:, cols_back]

    cols_front = torch.arange(int(height_map_x_points/2), height_data_scanner.shape[1], height_map_x_points).unsqueeze(1) + torch.arange(int(height_map_x_points/2))
    cols_front = cols_front.flatten().to(height_data_scanner.device)
    selected_height_data_front = height_data_scanner[:, cols_front]

    mean_height_ray_front = torch.mean(selected_height_data_front, dim=1)
    mean_height_ray_back = torch.mean(selected_height_data_back, dim=1)
    delta_z = mean_height_ray_front - mean_height_ray_back
    delta_s = torch.tensor(distance_between_front_and_back).to(self.device)
    terrain_pitch = -torch.atan2(delta_z, delta_s)

    contacts_foot = self._contact_sensor.data.net_forces_w_history[:, :, self._feet_contact_sensor_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0

    obs_privileged = torch.cat((
                        hip_stiffness/default_stiffness, thigh_stiffness/default_stiffness, calf_stiffness/default_stiffness, #P gain
                        hip_damping/default_damping, thigh_damping/default_damping, calf_damping/default_damping, #D gain
                        self._robot.data.root_lin_vel_b,
                        height_error.unsqueeze(1),
                        terrain_pitch.unsqueeze(1),
                        contacts_foot,
                        )
                    , dim=-1)
    return obs_privileged
