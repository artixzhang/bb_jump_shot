# source/bb_jump_shot/bb_jump_shot/tasks/manager_based/bb_jump_shot/data/motion_dataset.py

from __future__ import annotations

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import joblib
except ImportError:
    raise ImportError("[MotionDataset] joblib is required: pip install joblib")

try:
    import pinocchio as pin
except ImportError:
    raise ImportError("[MotionDataset] Pinocchio is required: pip install pin")


def pin_quat_to_isaac(q_pin: np.ndarray) -> np.ndarray:
    """Pinocchio [x, y, z, w] -> Isaac Lab [w, x, y, z]"""
    return np.concatenate([q_pin[..., 3:4], q_pin[..., 0:3]], axis=-1)


def isaac_quat_to_pin(q_isaac: np.ndarray) -> np.ndarray:
    """Isaac Lab [w, x, y, z] -> Pinocchio [x, y, z, w]"""
    return np.concatenate([q_isaac[..., 1:4], q_isaac[..., 0:1]], axis=-1)


def central_diff(data: torch.Tensor, dt: float) -> torch.Tensor:
    """中心差分计算速度 [T, D]"""
    vel = torch.zeros_like(data)
    if data.shape[0] > 1:
        vel[1:-1] = (data[2:] - data[:-2]) / (2.0 * dt)
        vel[0] = (data[1] - data[0]) / dt
        vel[-1] = (data[-1] - data[-2]) / dt
    return vel


def quat_angular_velocity(quats: torch.Tensor, dt: float) -> torch.Tensor:
    """四元数有限差分计算角速度 [T, 3] (输入为 [w, x, y, z])"""
    T = quats.shape[0]
    ang_vel = torch.zeros((T, 3), dtype=torch.float32, device=quats.device)
    if T <= 1:
        return ang_vel

    dq = (quats[1:] - quats[:-1]) / dt
    q_mid = quats[:-1]
    wx = 2.0 * (-q_mid[:, 1] * dq[:, 0] + q_mid[:, 0] * dq[:, 1] - q_mid[:, 3] * dq[:, 2] + q_mid[:, 2] * dq[:, 3])
    wy = 2.0 * (-q_mid[:, 2] * dq[:, 0] + q_mid[:, 3] * dq[:, 1] + q_mid[:, 0] * dq[:, 2] - q_mid[:, 1] * dq[:, 3])
    wz = 2.0 * (-q_mid[:, 3] * dq[:, 0] - q_mid[:, 2] * dq[:, 1] + q_mid[:, 1] * dq[:, 2] + q_mid[:, 0] * dq[:, 3])

    ang_vel[:-1] = torch.stack([wx, wy, wz], dim=-1)
    ang_vel[-1] = ang_vel[-2]
    return ang_vel


class MotionClip:
    """单个动作切片对象，所有数据均为 GPU 显存中的 PyTorch 张量"""

    def __init__(
        self,
        name: str,
        data_dict: dict,
        robot_model: pin.Model,
        robot_data: pin.Data,
        body_names: List[str],
        device: torch.device,
        contact_decay_time: float = 0.08,
    ):
        self.name = name
        self.device = device
        self.fps = float(data_dict.get("fps", 100.0))
        self.dt = 1.0 / self.fps

        self.dof_names: List[str] = data_dict["dof_names"]
        self.body_names: List[str] = body_names

        raw_dof = np.asarray(data_dict["dof"], dtype=np.float32)
        raw_root_pos = np.asarray(data_dict["root_pos"], dtype=np.float32)
        raw_root_rot = np.asarray(data_dict["root_rot"], dtype=np.float32)
        self.num_frames = raw_dof.shape[0]

        # 1. 正向运动学计算
        body_pos_arr, body_rot_arr = self._compute_fk(
            robot_model, robot_data, raw_dof, raw_root_pos, raw_root_rot
        )

        # 2. 关节与根节点张量
        self.dof_pos = torch.tensor(raw_dof, dtype=torch.float32, device=device)
        self.dof_vel = central_diff(self.dof_pos, self.dt)
        self.root_pos = torch.tensor(raw_root_pos, dtype=torch.float32, device=device)
        self.root_rot = torch.tensor(raw_root_rot, dtype=torch.float32, device=device)
        self.root_lin_vel = central_diff(self.root_pos, self.dt)
        self.root_ang_vel = quat_angular_velocity(self.root_rot, self.dt)

        # 3. 刚体连杆张量 [T, Num_Bodies, ...]
        self.body_pos_w = torch.tensor(body_pos_arr, dtype=torch.float32, device=device)
        self.body_rot_w = torch.tensor(body_rot_arr, dtype=torch.float32, device=device)
        self.body_lin_vel_w = central_diff(self.body_pos_w, self.dt)
        self.body_ang_vel_w = torch.zeros_like(self.body_pos_w)
        for b in range(self.body_rot_w.shape[1]):
            self.body_ang_vel_w[:, b] = quat_angular_velocity(self.body_rot_w[:, b], self.dt)

        # 4. 物体与接触张量
        has_obj = "obj_pos" in data_dict and data_dict["obj_pos"] is not None
        if has_obj:
            raw_obj_pos = np.asarray(data_dict["obj_pos"], dtype=np.float32)
            raw_obj_rot = np.asarray(data_dict["obj_rot"], dtype=np.float32)
            raw_contact = np.asarray(data_dict["contact"], dtype=np.float32)
        else:
            raw_obj_pos = np.zeros((self.num_frames, 3), dtype=np.float32)
            raw_obj_rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (self.num_frames, 1))
            raw_contact = np.zeros((self.num_frames, 4), dtype=np.float32)

        self.obj_pos = torch.tensor(raw_obj_pos, dtype=torch.float32, device=device)
        self.obj_rot = torch.tensor(raw_obj_rot, dtype=torch.float32, device=device)
        self.obj_lin_vel = central_diff(self.obj_pos, self.dt)
        self.obj_ang_vel = quat_angular_velocity(self.obj_rot, self.dt)
        self.contact_hand = torch.tensor(raw_contact[:, 2:4], dtype=torch.float32, device=device)

        # 5. 手-球相对几何与门控权重
        self.hand_indices = self._resolve_hand_indices()
        self.hand_rel_pos = self.body_pos_w[:, self.hand_indices] - self.obj_pos.unsqueeze(1)
        self.w_rel = self._compute_contact_gating(contact_decay_time)

    def _compute_fk(
        self, model: pin.Model, data: pin.Data, dof: np.ndarray, root_pos: np.ndarray, root_rot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        num_bodies = len(self.body_names)
        body_pos = np.zeros((self.num_frames, num_bodies, 3), dtype=np.float32)
        body_rot = np.zeros((self.num_frames, num_bodies, 4), dtype=np.float32)

        frame_ids = [model.getFrameId(name) for name in self.body_names if model.existFrame(name)]
        if len(frame_ids) != num_bodies:
            missing = set(self.body_names) - {model.frames[fid].name for fid in frame_ids}
            raise ValueError(f"[MotionClip] URDF model missing specified body links: {missing}")

        joint_idx_map = [model.joints[model.getJointId(name)].idx_q for name in self.dof_names]

        for t in range(self.num_frames):
            q_pin = np.zeros(model.nq, dtype=np.float64)
            q_pin[0:3] = root_pos[t]
            q_pin[3:7] = isaac_quat_to_pin(root_rot[t:t + 1])[0]
            for pkl_i, pin_q_i in enumerate(joint_idx_map):
                q_pin[pin_q_i] = dof[t, pkl_i]

            pin.forwardKinematics(model, data, q_pin)
            pin.updateFramePlacements(model, data)

            for b_i, fid in enumerate(frame_ids):
                oMf = data.oMf[fid]
                body_pos[t, b_i] = oMf.translation
                q_xyzw = pin.Quaternion(oMf.rotation).coeffs()
                body_rot[t, b_i] = pin_quat_to_isaac(q_xyzw)

        return body_pos, body_rot

    def _resolve_hand_indices(self) -> List[int]:
        l_idx, r_idx = 0, 0
        for i, name in enumerate(self.body_names):
            if "left_hand" in name or "left_wrist" in name:
                l_idx = i
            elif "right_hand" in name or "right_wrist" in name:
                r_idx = i
        return [l_idx, r_idx]

    def _compute_contact_gating(self, decay_time: float) -> torch.Tensor:
        contact_active = (self.contact_hand[:, 0] > 0.5) | (self.contact_hand[:, 1] > 0.5)
        T = self.num_frames
        w = torch.zeros((T, 1), dtype=torch.float32, device=self.device)
        last_contact_t = -999.0
        sigma = max(1e-3, decay_time / 2.0)

        for t in range(T):
            cur_time = t * self.dt
            if contact_active[t]:
                w[t, 0] = 1.0
                last_contact_t = cur_time
            else:
                dt_after = cur_time - last_contact_t
                if dt_after < decay_time:
                    w[t, 0] = np.exp(-0.5 * (dt_after / sigma) ** 2)
                else:
                    w[t, 0] = 0.0
        return w

    def lookahead(self, frame_idx: torch.Tensor, num_frames: int = 8, step: int = 2) -> torch.Tensor:
        """获取未来前瞻关节角度展平张量 [N, num_frames * D]"""
        offsets = (torch.arange(1, num_frames + 1, device=self.device) * step).unsqueeze(0)
        query_idx = (frame_idx.unsqueeze(1) + offsets).clamp(0, self.num_frames - 1)
        return self.dof_pos[query_idx]

    def history_joint_pos(self, frame_idx: torch.Tensor, history_len: int = 3) -> torch.Tensor:
        """获取历史关节角度序列 [N, history_len, D] (首帧自动前填)"""
        offsets = torch.arange(history_len, 0, -1, device=self.device).unsqueeze(0)
        query_idx = (frame_idx.unsqueeze(1) - offsets).clamp(0, self.num_frames - 1)
        return self.dof_pos[query_idx]

    def history_joint_vel(self, frame_idx: torch.Tensor, history_len: int = 3) -> torch.Tensor:
        """获取历史关节速度序列 [N, history_len, D] (首帧自动前填)"""
        offsets = torch.arange(history_len, 0, -1, device=self.device).unsqueeze(0)
        query_idx = (frame_idx.unsqueeze(1) - offsets).clamp(0, self.num_frames - 1)
        return self.dof_vel[query_idx]


class MotionDataset:
    """动作数据集管理器"""

    def __init__(
        self,
        clips_config: Dict[str, str | Path],
        robot_urdf_path: str | Path,
        body_names: List[str] | None = None,
        device: str | torch.device = "cuda:0",
    ):
        self.device = torch.device(device)
        self.urdf_path = Path(robot_urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"[MotionDataset] URDF not found: {self.urdf_path}")

        self.robot_model = pin.buildModelFromUrdf(str(self.urdf_path), pin.JointModelFreeFlyer())
        self.robot_data = self.robot_model.createData()

        # 如果未传入 body_names，提取 URDF 中的非 universe 实体
        if body_names is not None:
            self.body_names = body_names
        else:
            self.body_names = [f.name for f in self.robot_model.frames if f.name != "universe"]

        self.clips: Dict[str, MotionClip] = {}
        for clip_name, pkl_path in clips_config.items():
            path = Path(pkl_path)
            if not path.exists():
                raise FileNotFoundError(f"[MotionDataset] File not found for '{clip_name}': {path}")

            raw_data = joblib.load(path)
            self.clips[clip_name] = MotionClip(
                name=clip_name,
                data_dict=raw_data,
                robot_model=self.robot_model,
                robot_data=self.robot_data,
                body_names=self.body_names,
                device=self.device,
            )

    def __getitem__(self, clip_name: str) -> MotionClip:
        return self.clips[clip_name]

    def __contains__(self, clip_name: str) -> bool:
        return clip_name in self.clips

    def keys(self):
        return self.clips.keys()