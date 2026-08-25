# scripts/create_static_clips.py
import joblib
import numpy as np
from pathlib import Path

# 1. 29 自由度标准关节顺序（必须严格与你的数据 dof_names 一致）
DOF_NAMES = [
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', 
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 
    'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint'
]

CONTACT_NAMES = ['left_foot_ground', 'right_foot_ground', 'left_hand_ball', 'right_hand_ball']

# 2. 你的 G1 关节字典数据（按名称映射到 29 维数组）
# 示例：将你的关节角度 dict 转换为 [1, 29] 的 numpy 数组
def dict_to_dof_array(joint_dict: dict) -> np.ndarray:
    dof = np.zeros((1, len(DOF_NAMES)), dtype=np.float32)
    for i, name in enumerate(DOF_NAMES):
        dof[0, i] = joint_dict.get(name, 0.0)
    return dof


def create_static_clip(
    output_path: str,
    joint_dict: dict,
    root_pos: list[float],          # [x, y, z] 躯干根节点位置 (通常 G1 站立高度 z 约 0.75~0.78)
    obj_pos: list[float],           # [x, y, z] 篮球初始相对坐标
    is_holding_ball: bool = True,   # True 表示持球 (hold), False 表示无球 (stand)
):
    """生成标准化单帧 MotionClip PKL 文件"""
    
    # 关节角度 [1, 29]
    dof = dict_to_dof_array(joint_dict)
    
    # 根节点位置与四元数 [1, 3], [1, 4] (w, x, y, z)
    root_pos_arr = np.array([root_pos], dtype=np.float32)
    root_rot_arr = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32) # 朝向 +X
    
    # 篮球位置与四元数 [1, 3], [1, 4]
    obj_pos_arr = np.array([obj_pos], dtype=np.float32)
    obj_rot_arr = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    
    # 接触状态 [1, 4] (左脚, 右脚, 左手球, 右手球)
    if is_holding_ball:
        contact_arr = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32) # 双脚踩地，双手持球
    else:
        contact_arr = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32) # 双脚踩地，双手无球
        
    data = {
        'root_pos': root_pos_arr,       # [1, 3]
        'root_rot': root_rot_arr,       # [1, 4] (w, x, y, z)
        'dof': dof,                     # [1, 29]
        'obj_pos': obj_pos_arr,         # [1, 3]
        'obj_rot': obj_rot_arr,         # [1, 4]
        'contact': contact_arr,         # [1, 4]
        'contact_names': CONTACT_NAMES,
        'dof_names': DOF_NAMES,
        'fps': 100.0,
    }
    
    # 保存为 PKL
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, output_path)
    print(f"[SUCCESS] Saved static clip to: {output_path}")


if __name__ == "__main__":
    # 1. 填入你的 hold 关节角度字典
    hold_joint_dict = {
        'left_hip_pitch_joint': -0.1,
        'left_hip_roll_joint': 0.0,
        'left_hip_yaw_joint': 0.0,
        'left_knee_joint': 0.3,
        'left_ankle_pitch_joint': -0.2,
        'left_ankle_roll_joint': 0.0,
        'right_hip_pitch_joint': -0.1,
        'right_hip_roll_joint': 0.0,
        'right_hip_yaw_joint': 0.0,
        'right_knee_joint': 0.3,
        'right_ankle_pitch_joint': -0.2,
        'right_ankle_roll_joint': 0.0,
        'waist_yaw_joint': 0.0,
        'waist_roll_joint': 0.0,
        'waist_pitch_joint': 0.0,
        'left_shoulder_pitch_joint': 0.1745,
        'left_shoulder_roll_joint': 0.1745,
        'left_shoulder_yaw_joint': -0.2618,
        'left_elbow_joint': -0.0873,
        'left_wrist_roll_joint': -0.1745,
        'left_wrist_pitch_joint': 0.0,
        'left_wrist_yaw_joint': 0.0,
        'right_shoulder_pitch_joint': 0.1745,
        'right_shoulder_roll_joint': -0.1745,
        'right_shoulder_yaw_joint': 0.2618,
        'right_elbow_joint': -0.0873,
        'right_wrist_roll_joint': 0.1745,
        'right_wrist_pitch_joint': 0.0,
        'right_wrist_yaw_joint': 0.0
    }
    create_static_clip(
        output_path="hold.pkl",
        joint_dict=hold_joint_dict,
        root_pos=[0.0, 0.0, 0.785],       # G1 持球预备站姿高度
        obj_pos=[0.25, 0.0, 0.85],       # 篮球在胸前/手里的坐标 (相对 root)
        is_holding_ball=True,
    )

    # 2. 填入你的 stand 关节角度字典
    stand_joint_dict = {
        'left_hip_pitch_joint': -0.1,
        'left_hip_roll_joint': 0.0,
        'left_hip_yaw_joint': 0.0,
        'left_knee_joint': 0.3,
        'left_ankle_pitch_joint': -0.2,
        'left_ankle_roll_joint': 0.0,
        'right_hip_pitch_joint': -0.1,
        'right_hip_roll_joint': 0.0,
        'right_hip_yaw_joint': 0.0,
        'right_knee_joint': 0.3,
        'right_ankle_pitch_joint': -0.2,
        'right_ankle_roll_joint': 0.0,
        'waist_yaw_joint': 0.0,
        'waist_roll_joint': 0.0,
        'waist_pitch_joint': 0.0,
        'left_shoulder_pitch_joint': 0.0,
        'left_shoulder_roll_joint': 0.1745,
        'left_shoulder_yaw_joint': 0.0,
        'left_elbow_joint': 1.309,
        'left_wrist_roll_joint': 0.0,
        'left_wrist_pitch_joint': 0.0,
        'left_wrist_yaw_joint': -0.0873,
        'right_shoulder_pitch_joint': 0.0,
        'right_shoulder_roll_joint': -0.1745,
        'right_shoulder_yaw_joint': 0.0,
        'right_elbow_joint': 1.309,
        'right_wrist_roll_joint': 0.0,
        'right_wrist_pitch_joint': 0.0,
        'right_wrist_yaw_joint': 0.0873,
    }
    create_static_clip(
        output_path="stand.pkl",
        joint_dict=stand_joint_dict,
        root_pos=[0.0, 0.0, 0.785],       # G1 自然站立高度
        obj_pos=[1.0, 0.0, 0.123],       # 站立时球不在手中（可设为远端）
        is_holding_ball=False,
    )