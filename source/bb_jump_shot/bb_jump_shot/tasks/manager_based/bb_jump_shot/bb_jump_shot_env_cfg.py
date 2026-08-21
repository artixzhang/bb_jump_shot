# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp

from bb_jump_shot.robots.unitree_g1_bb import G1_BB_CFG
from bb_jump_shot.robots.unitree_g1_bb import G1Constants
from bb_jump_shot.objects.bb_ball import BB_BALL_CFG
from bb_jump_shot.objects.bb_hoop import BB_HOOP_CFG
from bb_jump_shot.objects.bb_blank_plane import BB_BLANK_PLANE_CFG


@configclass
class BbJumpShotSceneCfg(InteractiveSceneCfg):
    ground = BB_BLANK_PLANE_CFG.copy()
    robot = G1_BB_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    hoop = BB_HOOP_CFG.copy()
    ball = BB_BALL_CFG.copy()
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=2000.0),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=G1Constants.G1_ACTUATED_JOINT_NAMES,
        scale=G1Constants.G1_ACTION_SCALES,
        use_default_offset=True,
    )

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        root_lin_vel = ObsTerm(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("robot")})
        root_ang_vel = ObsTerm(func=mdp.root_ang_vel_w, params={"asset_cfg": SceneEntityCfg("robot")})
        projected_gravity = ObsTerm(func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        time_elapsed = ObsTerm(func=mdp.time_elapsed_phase)
        frame_buffer = ObsTerm(func=mdp.frame_buffer_obs)
        ball_restitution = ObsTerm(func=mdp.ball_restitution_obs)
        release_ball_target_pos = ObsTerm(func=mdp.release_ball_target_pos)
        release_ball_target_vel = ObsTerm(func=mdp.release_ball_target_vel)
        cmd = ObsTerm(func=mdp.cmd_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(PolicyCfg):
        ball_pos_rel = ObsTerm(func=mdp.ball_pos_rel_robot)
        ball_lin_vel = ObsTerm(func=mdp.ball_lin_vel_w)
        ball_ang_vel = ObsTerm(func=mdp.ball_ang_vel_w)

        def __post_init__(self) -> None:
            super().__post_init__()
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()

@configclass
class EventCfg:
    # reset
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    reset_robot_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {},
            "velocity_range": {},
        },
    )

    reset_ball = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("ball"),
            "pose_range": {},
            "velocity_range": {},
        }
    )


@configclass
class RewardsCfg:
    # (1) Constant survival reward
    survival = RewTerm(func=mdp.is_alive, weight=1.0)
    # (2) Failure penalty
    terminated = RewTerm(func=mdp.is_terminated, weight=-2.0)


@configclass
class TerminationsCfg:
    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BbJumpShotEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: BbJumpShotSceneCfg = BbJumpShotSceneCfg(num_envs=4096, env_spacing=15.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 2
        self.episode_length_s = 6.0
        self.viewer.eye = (3.0, 2.0, 5.0)
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
