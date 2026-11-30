# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, Open X-Humanoid
# Adapted from Dex-RL Deploy_Tienkung/common/robot_interface.py.
"""Dex-RL parallel ankle transmission for the WBC hardware control loop."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


ANKLE_JOINTS = (
    'ankle_pitch_l_joint', 'ankle_roll_l_joint',
    'ankle_pitch_r_joint', 'ankle_roll_r_joint',
)


class JointState(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray


class JointCommand(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


class DexRLAnkleTransmission:
    """Convert both ankle pairs using one calibrated feedback sample per cycle.

    Use one instance on the hardware loop's control thread. The caller owns
    motor ID ordering, calibration, feedback freshness and command publishing.
    """

    def __init__(self, joint_names, *, solver=None):
        names = tuple(joint_names)
        if len(names) != 29 or len(set(names)) != 29 or not set(ANKLE_JOINTS).issubset(names):
            raise ValueError('Expected the 29-axis WBC joint order with all four ankle joints')
        self._ankles = np.array([names.index(name) for name in ANKLE_JOINTS])
        if solver is None:
            try:
                from sptlib_python import funcSPTrans
            except ImportError as error:
                raise RuntimeError('Install the Dex-RL sptlib_python wheel for this Python and platform') from error
            solver = funcSPTrans()
        self._solver = solver

    def control_cycle(
        self, motor_feedback: JointState, joint_control: Callable[[JointState], JointCommand]
    ) -> JointCommand:
        """Feed serial state to joint_control and return calibrated motor commands.

        Input and output vectors use the WBC contract order. The ankle slots
        on the motor side contain L55/L56/R65/R66 in that order. Normalize raw
        feedback and restore output motor direction and offsets in the driver.
        Positions, velocities and efforts are in rad, rad/s and Nm.
        """
        ankles = self._ankles
        solver = self._solver
        feedback = JointState(*_vectors(motor_feedback, 29, 'Motor feedback'))
        q_motor, qd_motor, tau_motor = (v[ankles] for v in feedback)

        solver.set_p_est(q_motor, qd_motor, tau_motor)
        solver.calcFK()
        solver.calcIK()
        ok, *state = solver.get_s_state()
        if not ok:
            raise RuntimeError('Dex-RL ankle parallel-to-serial conversion failed')
        q_joint, qd_joint, tau_joint = _vectors(state, 4, 'Serial ankle feedback')
        serial = JointState(*(v.copy() for v in feedback))
        serial.position[ankles] = q_joint
        serial.velocity[ankles] = qd_joint
        serial.effort[ankles] = tau_joint

        command = JointCommand(*_vectors(joint_control(serial), 29, 'Joint command'))
        q_des, qd_des, _, kp, kd = (v[ankles] for v in command)
        if np.any(kp <= 0) or np.any(kd < 0):
            raise ValueError('Dex-RL ankle conversion requires positive KP and nonnegative KD')

        # Dex-RL encodes the converted torque in motor position under PD control.
        tau_des = kp * (q_des - q_joint) + kd * (qd_des - qd_joint)
        solver.set_s_des(*_vectors((q_des, qd_des, tau_des), 4, 'Serial ankle command'))
        solver.calc_joint_pos_ref()
        solver.calc_joint_tor_des()
        ok, *desired = solver.get_p_des()
        if not ok:
            raise RuntimeError('Dex-RL ankle serial-to-parallel conversion failed')
        _, qd_des_motor, tau_des_motor = _vectors(desired, 4, 'Parallel ankle command')
        q_des_motor = (tau_des_motor - kd * (qd_des_motor - qd_motor)) / kp + q_motor
        if not np.isfinite(q_des_motor).all():
            raise ValueError('Non-finite parallel ankle position command')

        motors = JointCommand(*(v.copy() for v in command))
        motors.position[ankles] = q_des_motor
        motors.velocity[ankles] = qd_des_motor
        motors.effort[ankles] = 0.0
        return motors


def _vectors(values, size, label):
    arrays = tuple(np.asarray(v, dtype=np.float64) for v in values)
    if any(v.shape != (size,) or not np.isfinite(v).all() for v in arrays):
        raise ValueError(f'{label} must contain finite {size}-element vectors')
    return arrays
