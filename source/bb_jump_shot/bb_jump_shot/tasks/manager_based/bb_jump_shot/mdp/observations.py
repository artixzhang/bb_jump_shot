# source/bb_jump_shot/bb_jump_shot/tasks/manager_based/bb_jump_shot/mdp/observations.py
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def time_elapsed_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """返回当前阶段用时（标量, shape: [N, 1]）"""
    if hasattr(env, "time_elapsed_phase"):
        return env.time_elapsed_phase / env.max_episode_length_s
    return torch.zeros((env.num_envs, 1), device=env.device)


def frame_buffer_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """返回展平后的 5 帧历史 Buffer (shape: [N, 435])"""
    if hasattr(env, "frame_buffer"):
        return env.frame_buffer.reshape(env.num_envs, -1)
    return torch.zeros((env.num_envs, 5 * (29 * 3)), device=env.device)


def ball_restitution_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """篮球弹性系数 (shape: [N, 1])"""
    if hasattr(env, "ball_restitution"):
        return env.ball_restitution
    return torch.full((env.num_envs, 1), 0.8, device=env.device)


def release_ball_target_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """释放球目标位置 (shape: [N, 3])"""
    if hasattr(env, "release_ball_target_pos_env"):
        return env.release_ball_target_pos_env
    return torch.tensor([[0.6, 0.0, 1.7]], device=env.device).expand(env.num_envs, -1)


def release_ball_target_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """释放球目标速度 (shape: [N, 3])"""
    if hasattr(env, "release_ball_target_vel"):
        return env.release_ball_target_vel
    return torch.tensor([[3.90, 0.0, 6.30]], device=env.device).expand(env.num_envs, -1)


def cmd_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """当前指令 one-hot (shape: [N, 3])"""
    if hasattr(env, "cmd"):
        return env.cmd
    return torch.tensor([[1.0, 0.0, 0.0]], device=env.device).expand(env.num_envs, -1)


def ball_pos_rel_robot(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: 篮球相对于机器人的位置 (shape: [N, 3])"""
    robot = env.scene["robot"]
    ball = env.scene["ball"]
    return ball.data.root_pos_w - robot.data.root_pos_w


def ball_lin_vel_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: 篮球线速度 (shape: [N, 3])"""
    ball = env.scene["ball"]
    return ball.data.root_lin_vel_w


def ball_ang_vel_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: 篮球角速度 (shape: [N, 3])"""
    ball = env.scene["ball"]
    return ball.data.root_ang_vel_w