"""Dex-Mimic elastic-band physics for the WBC MuJoCo worker."""
# Portions derived from Open-X-Humanoid/xSIM_MUJOCO (Apache-2.0).
# Modifications Copyright (c) 2026, Loong: Dex ROS2 simulation integration.
# See ../licenses/xSIM_MUJOCO-LICENSE.txt.
import struct

import mujoco
import numpy as np
from typing import Literal


class ElasticBand:

    def __init__(self, property: Literal['spring', 'elastic'] = 'elastic', enable=True):
        # 刚度按本体重量反推：m=65.8 kg → 645 N；悬挂点 z=3 m；带子挂在 waist_pitch_link，
        # 该点比 pelvis 高 0.162 m。k=300 时 L=0 只有 300×(3-1.262)=521 N < 645 N，
        # 带子根本吊不住本体（脚一直贴地），解带时又瞬间抽走 521 N，策略会直接摔。
        # k=450 时 L=0 提供 782 N，平衡点在 pelvis≈1.40 m（脚离地约 0.4 m），
        # 每按一次 ▼DOWN 平衡降低 0.1 m，4 次后脚底贴地，与 GUI 的操作顺序一致。
        self.stiffness = 450
        self.damping = 100
        self.point = np.array([0, 0, 3])
        self.length = 0
        self.enable = enable
        self.property = property

    def Advance(self, x, dx):
        """
        Args:
          δx: desired position - current position
          dx: current velocity
        """
        δx = self.point - x
        distance = np.linalg.norm(δx)
        if distance < 1e-6:
            # 挂点与悬挂点重合时方向无定义，直接返回零力以避免除零。
            return np.zeros(3)
        direction = δx / distance
        v = np.dot(dx, direction)
        if self.property =="spring":
            f = (self.stiffness *
                (distance - self.length) - self.damping * v) * direction
        else:
            # 只有当距离大于自然长度时才产生拉力
            if distance > self.length:
                f = (self.stiffness * (distance - self.length) - self.damping * v) * direction
            else:
                # 距离小于等于自然长度时不产生力
                f = np.zeros_like(direction)
        # f[0]=0
        # f[1]=0
        return f

SHOULDERS = ('robot/shoulder_pitch_l_link', 'robot/shoulder_pitch_r_link')
POSE_HEADER = struct.Struct('=d?7x6d')  # Wall time, visibility, both anchors, then aligned qpos.
RELEASE_SECONDS = .8
SOLES_ABOVE_FLOOR_M = .035


class Suspension:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.body = model.body('robot/waist_pitch_link').id
        # Each joint origin is a fixed attachment point on the torso harness.
        self.shoulders = [model.body(name).id for name in SHOULDERS]
        pelvis = model.body('robot/pelvis').id
        self.weight = -model.body_subtreemass[pelvis] * model.opt.gravity[2]
        self.bands = [ElasticBand(), ElasticBand()]
        for band in self.bands:
            band.stiffness *= .5
            band.damping *= .5
        self.active = False
        self.release_start = None
        self.velocity = np.zeros(6)

    def reset_height(self, pelvis_z_index):
        """Set the Dex-Mimic equilibrium height, with the band already lowered near the ground."""
        for shoulder, band in zip(self.shoulders, self.bands):
            point = self.data.xpos[shoulder]
            band.point = np.array([point[0], point[1], band.point[2]])
            stretch = (self.weight / 2.) / band.stiffness
            band.length = band.point[2] - point[2] - SOLES_ABOVE_FLOOR_M - stretch
        self.data.qpos[pelvis_z_index] += SOLES_ABOVE_FLOOR_M
        self.active = True
        self.release_start = None

    def apply(self, engaged):
        """Apply the Dex-Mimic wrench and its linear unloading over simulation time."""
        data, body = self.data, self.body
        wrench = data.xfrc_applied[body]
        wrench.fill(0.)
        if not self.active:
            return 0.
        if not engaged and self.release_start is None:
            self.release_start = data.time

        scale = 1.
        if self.release_start is not None:
            elapsed = data.time - self.release_start
            scale = max(0., 1. - elapsed / RELEASE_SECONDS)
            if scale <= 1e-9:
                self.active = False
                self.release_start = None
                return 0.

        mujoco.mj_objectVelocity(self.model, data, int(mujoco.mjtObj.mjOBJ_XBODY), body, self.velocity, 0)
        tension = 0.
        for shoulder, band in zip(self.shoulders, self.bands):
            point = data.xpos[shoulder]
            velocity = self.velocity[3:] + np.cross(self.velocity[:3], point - data.xpos[body])
            force = scale * band.Advance(point, velocity)
            wrench[:3] += force
            wrench[3:] += np.cross(point - data.xipos[body], force)
            tension += float(np.linalg.norm(force))
        return tension
