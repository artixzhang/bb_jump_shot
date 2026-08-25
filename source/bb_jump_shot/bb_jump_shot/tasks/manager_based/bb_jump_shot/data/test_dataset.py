# test_dataset.py

import torch
from motion_dataset import MotionDataset

# 1. 显式指定与 Isaac Lab 中完全一致的标准 32 个 Rigid Body 名称列表
G1_BODY_NAMES = [
    'pelvis',
    'left_hip_pitch_link',
    'right_hip_pitch_link',
    'waist_yaw_link',
    'left_hip_roll_link',
    'right_hip_roll_link',
    'waist_roll_link',
    'left_hip_yaw_link',
    'right_hip_yaw_link',
    'torso_link',
    'left_knee_link',
    'right_knee_link',
    'left_shoulder_pitch_link',
    'right_shoulder_pitch_link',
    'left_ankle_pitch_link',
    'right_ankle_pitch_link',
    'left_shoulder_roll_link',
    'right_shoulder_roll_link',
    'left_ankle_roll_link',
    'right_ankle_roll_link',
    'left_shoulder_yaw_link',
    'right_shoulder_yaw_link',
    'left_elbow_link',
    'right_elbow_link',
    'left_wrist_roll_link',
    'right_wrist_roll_link',
    'left_wrist_pitch_link',
    'right_wrist_pitch_link',
    'left_wrist_yaw_link',
    'right_wrist_yaw_link',
    'left_hand',
    'right_hand',
]

CLIPS_CFG = {
    "shoot": "/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/trajectory/shoot.pkl",
    "hold": "/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/trajectory/hold.pkl",
    "stand": "/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/trajectory/stand.pkl",
}
URDF_PATH = "/home/artix/Projects/bb_jump_shot/source/bb_jump_shot/assets/robots/g1/urdf/unitree_g1_bb.urdf"

# 2. 初始化
dataset = MotionDataset(CLIPS_CFG, URDF_PATH, body_names=G1_BODY_NAMES, device="cuda:0")

# 3. 校验并打印
print("=" * 60)
print(f"成功加载 Clips: {list(dataset.keys())}")
print(f"追踪的 Body Links ({len(dataset.body_names)} 个): {dataset.body_names}")
print("=" * 60)

for name in dataset.keys():
    clip = dataset[name]
    print(f"\n[Clip: {name}]")
    print(f"  - 帧数: {clip.num_frames} ({clip.num_frames * clip.dt:.2f}s)")
    print(f"  - dof_pos 形状: {clip.dof_pos.shape}")
    print(f"  - body_pos_w 形状: {clip.body_pos_w.shape}")
    print(f"  - 左右手索引: {clip.hand_indices} -> {[clip.body_names[i] for i in clip.hand_indices]}")
    print(f"  - 手-球相对向量 hand_rel_pos 形状: {clip.hand_rel_pos.shape}")
    print(f"  - 门控权重 w_rel 范围: [{clip.w_rel.min().item():.2f}, {clip.w_rel.max().item():.2f}]")

# 4. 测试直接属性访问与时间切片
shoot = dataset["shoot"]
batch_indices = torch.tensor([0, 10, 50], device="cuda:0")

print("\n[切片测试 (Batch=3)]")
print("  - 直接索引 dof_pos:", shoot.dof_pos[batch_indices].shape)           # [3, 29]
print("  - 直接索引 body_pos_w:", shoot.body_pos_w[batch_indices].shape)     # [3, 32, 3]
print("  - lookahead(num=8):", shoot.lookahead(batch_indices, 8).shape)     # [3, 232]
print("  - history(num=3):", shoot.history_joint_pos(batch_indices, 3).shape)         # [3, 3, 29]
print("=" * 60)