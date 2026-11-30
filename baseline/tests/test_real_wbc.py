from enum import Enum
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gait import contract
from real_wbc.control import HANDOFF_TICKS, HardwareCycle, StandingPolicy
from real_wbc.node import _AnkleConversionGuard
from test_dex_rl_ankle import CoupledSolver


class Mode(Enum):
    STOP = 1
    ZERO = 2
    WALKAMP = 3


class FakeDexRL:
    floating_base_dof = 6
    sim = False
    initialized = True

    def __init__(self):
        joints = {name: np.zeros(35) for name in ('q_a_', 'q_dot_a_', 'tau_a_', 'q_d_',
                                                    'q_dot_d_', 'tau_d_', 'q_d_s_')}
        self.robot_data_ = SimpleNamespace(**joints, joint_kp_p_=np.full(29, 20.), joint_kd_p_=np.full(29, 2.),
                                           get_robot_quat=lambda: [1., 0., 0., 0.],
                                           get_angular_velocity=lambda: np.zeros(3))
        self.fun_s2p = CoupledSolver()
        self.sent = []
        self.feedback = [.18, .10]
        self.feedback_age = 0.

    def update_sensor_states(self):
        stamp = time.monotonic() - self.feedback_age
        self.last_received = dict.fromkeys(('leg', 'waist', 'arm', 'imu'), stamp)

    def update_robot_state(self):
        self.robot_data_.q_a_[10:12] = self.feedback

    def update_param(self, current_state):
        self.mode = current_state

    def convert_to_motor_commands(self):
        # Exercise final packet calibration independently of the ankle operator.
        self.robot_data_.q_d_[10:12] += .01

    def publish_motor_commands(self, flag):
        self.sent.append((self.mode, self.robot_data_.q_d_[6:].copy()))


class HoldingStop:
    def __init__(self, data):
        self.data = data
        self.entries = 0

    def on_enter(self):
        self.entries += 1
        self.position = self.data.q_a_[6:].copy()

    def on_exit(self):
        self.position = None

    def run(self, flag):
        self.data.q_d_[6:] = self.position
        self.data.q_dot_d_[6:] = 0.
        self.data.tau_d_[6:] = 0.
        self.data.joint_kp_p_.fill(50.)
        self.data.joint_kd_p_.fill(1.)
        self.data.joint_kd_p_[[4, 10]] = 3.


class HardwareIntegrationTest(unittest.TestCase):
    def test_cycle_converts_before_wbc_and_before_motor_publication(self):
        io = FakeDexRL()
        data = io.robot_data_

        def zero_command(flag):
            np.testing.assert_allclose(data.q_a_[10:12], [.14, .04])
            data.q_d_[:] = data.q_a_
            data.joint_kp_p_.fill(20.)
            data.joint_kd_p_.fill(2.)

        observations = []

        def policy_command(state, quaternion, gyro):
            observations.append(state.position.copy())
            target = state.position.copy()
            target[5] += .1
            return target

        zero = SimpleNamespace(on_enter=lambda: None, on_exit=lambda: None, run=zero_command,
                               q_factor_=1., interp_max_=1.)
        policy = SimpleNamespace(enter=lambda quat: None, step=policy_command,
                                 kp=np.full(29, 20.), kd=np.full(29, 2.))
        stop = HoldingStop(data)
        hardware = HardwareCycle(io, stop, zero, policy, Mode, publish=True)
        flag = SimpleNamespace(fsm_state_command='gotoZERO', enable=True)
        for i in range(23):
            hardware.step(flag, i*.01)
        np.testing.assert_allclose(io.sent[-1][1][4:6], [.19, .11])

        flag.fsm_state_command = 'gotoWALKAMP'
        hardware.step(flag, .23, wbc_requested=True)
        np.testing.assert_allclose(observations[0][4:6], [.14, .04])
        np.testing.assert_allclose(data.q_d_s_[10:12], [.14, .04])
        np.testing.assert_array_equal(io.sent[-1][1], io.sent[-2][1])

        io.feedback = [.20, .11]
        hardware.step(flag, .24)
        self.assertEqual(len(observations), 1)
        self.assertEqual(io.fun_s2p.calls.count('get_s_state'), 25)
        self.assertEqual(io.fun_s2p.calls.count('get_p_des'), 25)
        np.testing.assert_allclose(io.fun_s2p.feedback[0][:2], io.feedback)

        flag.fsm_state_command = 'gotoSTOP'
        hardware.step(flag, .25)
        self.assertEqual(io.sent[-1][0], Mode.STOP)
        np.testing.assert_allclose(data.q_d_s_[10:12], [.155, .045])
        np.testing.assert_allclose(io.sent[-1][1][4:6], [.21, .12])
        np.testing.assert_array_equal(data.joint_kp_p_[4:6], [50., 50.])
        np.testing.assert_array_equal(data.joint_kd_p_[4:6], [3., 1.])

        io.feedback = [.22, .12]
        hardware.step(flag, .26)
        self.assertEqual(stop.entries, 1)
        np.testing.assert_allclose(data.q_d_s_[10:12], [.155, .045])
        np.testing.assert_allclose(io.sent[-1][1][4:6], [.22, .125])
        self.assertEqual(io.fun_s2p.calls.count('get_s_state'), 27)
        self.assertEqual(io.fun_s2p.calls.count('get_p_des'), 27)

        hardware.damping_stop(flag)
        hardware.step(flag, .27)
        np.testing.assert_array_equal(data.joint_kp_p_, 0)
        np.testing.assert_array_equal(data.joint_kd_p_, 1)
        self.assertEqual(io.fun_s2p.calls.count('get_p_des'), 27)

        io.feedback = [.18, .10]
        flag.fsm_state_command = 'gotoZERO'
        hardware.step(flag, .28)
        flag.fsm_state_command = 'gotoSTOP'
        hardware.step(flag, .29)
        self.assertEqual(stop.entries, 2)
        np.testing.assert_allclose(data.q_d_s_[10:12], [.14, .04])
        self.assertEqual(io.fun_s2p.calls.count('get_p_des'), 29)

    def test_handoff_requires_a_new_request_and_uses_the_same_gains_as_zero(self):
        io = FakeDexRL()
        data = io.robot_data_
        zero_position = np.zeros(29)
        zero_position[4:6] = [.14, .08]
        wbc_position = zero_position + .02

        def zero_command(flag):
            data.q_d_[6:] = zero_position
            data.joint_kp_p_.fill(50.)
            data.joint_kd_p_.fill(3.)

        entries = []
        calls = []

        def wbc_step(state, quaternion, gyro):
            calls.append(state.position.copy())
            return wbc_position.copy()

        zero = SimpleNamespace(on_enter=lambda: None, on_exit=lambda: None, run=zero_command,
                               q_factor_=1., interp_max_=1.)
        preview = SimpleNamespace(ik=SimpleNamespace(limits=None), goal=lambda frame: np.zeros(1))
        controller = SimpleNamespace(root_feedback=False, reference={'root_R': np.eye(3)[None]})
        with patch('real_wbc.control.OmniPreview', return_value=preview), \
             patch('real_wbc.control.initial_controller', return_value=controller):
            policy = StandingPolicy()
        policy.enter = entries.append
        policy.step = wbc_step
        expected_kp = np.array(contract['kp'])
        expected_kd = np.array(contract['kd'])
        expected_kp[[19, 26]], expected_kd[[19, 26]] = 150., 5.
        expected_kp[[20, 21, 27, 28]], expected_kd[[20, 21, 27, 28]] = 200., 2.

        hardware = HardwareCycle(io, HoldingStop(data), zero, policy, Mode, publish=True)
        flag = SimpleNamespace(fsm_state_command='gotoZERO', enable=True)
        hardware.step(flag, 0.)
        np.testing.assert_array_equal(data.joint_kp_p_, expected_kp)
        np.testing.assert_array_equal(data.joint_kd_p_, expected_kd)

        flag.fsm_state_command = 'gotoWALKAMP'
        hardware.step(flag, .01, wbc_requested=True)
        self.assertEqual(hardware.phase, Mode.ZERO)
        for i in range(2, 24):
            hardware.step(flag, i*.01)
        self.assertEqual(hardware.phase, Mode.ZERO)
        io.feedback_age = .15
        hardware.step(flag, .24, wbc_requested=True)
        self.assertEqual(hardware.phase, Mode.ZERO)
        self.assertEqual(entries, [])
        io.feedback_age = 0.
        for i in range(25, 48):
            hardware.step(flag, i*.01)
        last_zero_motor_command = io.sent[-1][1].copy()

        hardware.step(flag, .48, wbc_requested=True)
        self.assertEqual(hardware.phase, Mode.WALKAMP)
        self.assertEqual(len(entries), 1)
        np.testing.assert_allclose(calls[0][4:6], [.14, .04])
        np.testing.assert_array_equal(data.q_d_s_[6:], zero_position)
        np.testing.assert_array_equal(io.sent[-1][1], last_zero_motor_command)
        np.testing.assert_array_equal(data.joint_kp_p_, expected_kp)
        np.testing.assert_array_equal(data.joint_kd_p_, expected_kd)

        for tick in range(1, HANDOFF_TICKS + 1):
            hardware.step(flag, .48 + tick*.01)
            self.assertEqual(len(calls), tick // 2 + 1)
            s = tick / HANDOFF_TICKS
            blend = s**2 * (3. - 2. * s)
            np.testing.assert_allclose(data.q_d_s_[6:], (1. - blend)*zero_position + blend*wbc_position)
            np.testing.assert_array_equal(data.joint_kp_p_, expected_kp)
            np.testing.assert_array_equal(data.joint_kd_p_, expected_kd)
        np.testing.assert_array_equal(data.q_d_s_[6:], wbc_position)

        flag.fsm_state_command = 'gotoZERO'
        hardware.step(flag, .79)
        np.testing.assert_array_equal(data.joint_kp_p_, expected_kp)
        np.testing.assert_array_equal(data.joint_kd_p_, expected_kd)
        flag.fsm_state_command = 'gotoWALKAMP'
        hardware.step(flag, .80, wbc_requested=True)
        self.assertEqual(hardware.phase, Mode.ZERO)
        self.assertEqual(len(entries), 1)

    def test_invalid_hardware_interface_is_rejected_before_solver_creation(self):
        for setting, value in (('sim', True), ('initialized', False), ('fun_s2p', None)):
            with self.subTest(setting=setting):
                io = FakeDexRL()
                setattr(io, setting, value)
                with patch('real_wbc.control.DexRLAnkleTransmission') as transmission:
                    with self.assertRaisesRegex(ValueError, 'initialized Dex-RL real interface'):
                        HardwareCycle(io, None, None, None, Mode)
                    transmission.assert_not_called()

    def test_legacy_ankle_conversion_is_blocked(self):
        interface = _AnkleConversionGuard()
        for method in (interface.ankle_parallel_to_serial, interface.ankle_serial_to_parallel):
            with self.assertRaisesRegex(RuntimeError, 'owns ankle conversion'):
                method()
