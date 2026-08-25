"""直接打印第 97 帧在 MuJoCo 和 Isaac Lab 中的每一个关节角赋值"""

import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Template-Bb-Jump-Shot-v0")
parser.add_argument(
    "--traj_path",
    type=str,
    default="/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/trajectory/shoot.pkl",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import joblib
import torch
from isaaclab_tasks.utils import parse_env_cfg

import bb_jump_shot.tasks


def main():
    traj_data = joblib.load(args_cli.traj_path)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    scene = env.unwrapped.scene

    # 1. 建立映射
    joint_indices = [
        traj_data["dof_names"].index(name) for name in robot.data.joint_names
    ]
    dof_tensor = torch.tensor(
        traj_data["dof"][:, joint_indices],
        dtype=torch.float32,
        device=env.unwrapped.device,
    )

    t = 97  # 投篮瞬间帧
    dof_raw_frame = traj_data["dof"][t]

    print("\n" + "=" * 80)
    print(f"{'关节名称 (Joint Name)':<30} | {'原始 PKL (DFS)':<15} | {'发给 Isaac Lab 的值':<15}")
    print("=" * 80)

    for i, sim_j_name in enumerate(robot.data.joint_names):
        raw_idx = traj_data["dof_names"].index(sim_j_name)
        val_in_raw = dof_raw_frame[raw_idx]
        val_sent_to_sim = dof_tensor[t, i].item()
        print(f"{sim_j_name:<30} | {val_in_raw:<15.4f} | {val_sent_to_sim:<15.4f}")

    print("=" * 80 + "\n")

    print(f"{'刚体名称 (Body Name)':<30}")
    print("=" * 80)

    for i, sim_j_name in enumerate(robot.data.body_names):
        print(f"\'{robot.data.body_names[i]}\',")
    print(f"Total bodies: {len(robot.data.body_names)}")
    print("=" * 80 + "\n")



    # 保持在第 97 帧，供在视口中观察
    root_pos = traj_data["root_pos"][t : t + 1]
    root_rot = traj_data["root_rot"][t : t + 1]
    import numpy as np

    root_pose = torch.tensor(
        np.concatenate([root_pos, root_rot], axis=-1),
        dtype=torch.float32,
        device=env.unwrapped.device,
    )

    while simulation_app.is_running():
        robot.write_root_pose_to_sim(root_pose)
        robot.write_joint_state_to_sim(
            dof_tensor[t : t + 1],
            torch.zeros((1, robot.num_joints), device=env.unwrapped.device),
        )
        scene.write_data_to_sim()
        simulation_app.update()
        time.sleep(0.05)


if __name__ == "__main__":
    main()