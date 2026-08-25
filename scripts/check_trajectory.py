"""Script to playback trajectory in Isaac Lab with correct DFS -> BFS joint mapping."""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Playback trajectory in Isaac Lab."
)
parser.add_argument(
    "--task",
    type=str,
    default="Template-Bb-Jump-Shot-v0",
    help="Name of the task.",
)
parser.add_argument(
    "--traj_path",
    type=str,
    default="/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/trajectory/shoot.pkl",
    help="Path to trajectory pkl file.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import joblib
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import bb_jump_shot.tasks

G1_ACTUATED_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",  # 0
    "left_hip_roll_joint",  # 1
    "left_hip_yaw_joint",  # 2
    "left_knee_joint",  # 3
    "left_ankle_pitch_joint",  # 4
    "left_ankle_roll_joint",  # 5
    "right_hip_pitch_joint",  # 6
    "right_hip_roll_joint",  # 7
    "right_hip_yaw_joint",  # 8
    "right_knee_joint",  # 9
    "right_ankle_pitch_joint",  # 10
    "right_ankle_roll_joint",  # 11
    "waist_yaw_joint",  # 12
    "waist_roll_joint",  # 13
    "waist_pitch_joint",  # 14
    "left_shoulder_pitch_joint",  # 15
    "left_shoulder_roll_joint",  # 16
    "left_shoulder_yaw_joint",  # 17
    "left_elbow_joint",  # 18
    "left_wrist_roll_joint",  # 19
    "left_wrist_pitch_joint",  # 20
    "left_wrist_yaw_joint",  # 21
    "right_shoulder_pitch_joint",  # 22
    "right_shoulder_roll_joint",  # 23
    "right_shoulder_yaw_joint",  # 24
    "right_elbow_joint",  # 25
    "right_wrist_roll_joint",  # 26
    "right_wrist_pitch_joint",  # 27
    "right_wrist_yaw_joint",  # 28
]


def main():
    print(f"[*] 加载轨迹数据: {args_cli.traj_path}")
    traj_data = joblib.load(args_cli.traj_path)

    T = len(traj_data["root_pos"])
    fps = traj_data.get("fps", 100)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    scene = env.unwrapped.scene
    robot = scene["robot"]
    ball = scene["ball"]
    device = env.unwrapped.device

    joint_ids, _ = robot.find_joints(
        G1_ACTUATED_JOINT_NAMES, preserve_order=True
    )

    dof_tensor = torch.tensor(traj_data["dof"], dtype=torch.float32, device=device)

    root_pose_tensor = torch.tensor(
        np.concatenate(
            [traj_data["root_pos"], traj_data["root_rot"]], axis=-1
        ),
        dtype=torch.float32,
        device=device,
    )
    ball_pose_tensor = torch.tensor(
        np.concatenate([traj_data["obj_pos"], traj_data["obj_rot"]], axis=-1),
        dtype=torch.float32,
        device=device,
    )

    env.reset()
    frame_dt = 1.0 / fps

    while simulation_app.is_running():
        for t in range(T):
            if not simulation_app.is_running():
                break
            step_start_time = time.time()

            robot.write_root_pose_to_sim(root_pose_tensor[t : t + 1])
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))

            robot.write_joint_state_to_sim(
                dof_tensor[t : t + 1],
                torch.zeros((1, len(joint_ids)), device=device),
                joint_ids=joint_ids,  # <- 核心：直接指定 joint_ids
            )

            ball.write_root_pose_to_sim(ball_pose_tensor[t : t + 1])
            ball.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))

            scene.write_data_to_sim()
            simulation_app.update()

            elapsed = time.time() - step_start_time
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()