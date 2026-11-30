import json
from pathlib import Path
import unittest

import numpy as np

from dex_mimic.deployment.dex_rl_ankle import DexRLAnkleTransmission, JointCommand, JointState


class CoupledSolver:
    # Independent, invertible coupling for each foot. Geometry is supplied by SPT on hardware.
    matrix = np.kron(np.eye(2), [[0.5, 0.5], [0.5, -0.5]])

    def __init__(self):
        self.calls = []
        self.read_ok = True
        self.write_ok = True

    def set_p_est(self, q, qd, tau):
        self.calls.append('set_p_est')
        self.feedback = q, qd, tau

    def calcFK(self): self.calls.append('calcFK')

    def calcIK(self): self.calls.append('calcIK')

    def get_s_state(self):
        self.calls.append('get_s_state')
        q, qd, tau = self.feedback
        return self.read_ok, self.matrix @ q, self.matrix @ qd, 2 * self.matrix @ tau

    def set_s_des(self, q, qd, tau):
        self.calls.append('set_s_des')
        self.desired = q, qd, tau

    def calc_joint_pos_ref(self): self.calls.append('calc_joint_pos_ref')

    def calc_joint_tor_des(self): self.calls.append('calc_joint_tor_des')

    def get_p_des(self):
        self.calls.append('get_p_des')
        q, qd, tau = self.desired
        return self.write_ok, 2 * self.matrix @ q, 2 * self.matrix @ qd, self.matrix @ tau


class AnkleConversionTest(unittest.TestCase):
    def setUp(self):
        contract = Path(__file__).resolve().parents[1] / 'bundle' / 'contract.json'
        # Exercise the name lookup independently of the deployed array positions.
        self.joint_names = list(reversed(json.loads(contract.read_text())['joint_names']))
        self.slots = [24, 23, 18, 17]
        self.solver = CoupledSolver()
        self.ankles = DexRLAnkleTransmission(self.joint_names, solver=self.solver)
        self.feedback = JointState(np.zeros(29), np.zeros(29), np.zeros(29))
        self.feedback.position[self.slots] = [.18, .10, -.12, .04]
        self.feedback.velocity[self.slots] = [.2, -.1, -.3, .1]
        self.feedback.effort[self.slots] = [3., 1., 2., -4.]

    def test_left_roll_commands_both_motors_with_dex_rl_pd(self):
        def control(state):
            np.testing.assert_allclose(state.position[self.slots], [.14, .04, -.04, -.08])
            np.testing.assert_allclose(state.velocity[self.slots], [.05, .15, -.1, -.2])
            np.testing.assert_allclose(state.effort[self.slots], [4., 2., -2., 6.])
            state.position[self.slots[1]] += .1
            state.position[0] = .3
            return JointCommand(state.position, state.velocity, np.ones(29), np.full(29, 20.), np.full(29, 2.))

        result = self.ankles.control_cycle(self.feedback, control)
        np.testing.assert_allclose(result.position[self.slots], [.23, .05, -.12, .04])
        np.testing.assert_allclose(result.velocity[self.slots], [.2, -.1, -.3, .1])
        np.testing.assert_array_equal(result.effort[self.slots], 0.)
        np.testing.assert_array_equal(result.kp, 20.)
        np.testing.assert_array_equal(result.kd, 2.)
        self.assertEqual(result.position[0], .3)
        self.assertEqual(result.effort[0], 1.)
        np.testing.assert_allclose(self.feedback.position[self.slots], [.18, .10, -.12, .04])
        self.assertEqual(self.solver.calls, ['set_p_est', 'calcFK', 'calcIK', 'get_s_state',
                                             'set_s_des', 'calc_joint_pos_ref', 'calc_joint_tor_des', 'get_p_des'])

    def test_bad_feedback_or_solver_failure_yields_no_motor_command(self):
        def no_control(_):
            self.fail('Invalid feedback reached joint control')

        bad = self.feedback.position.copy()
        bad[self.slots[0]] = np.nan
        with self.assertRaisesRegex(ValueError, 'Motor feedback'):
            self.ankles.control_cycle(self.feedback._replace(position=bad), no_control)
        self.solver.read_ok = False
        with self.assertRaisesRegex(RuntimeError, 'parallel-to-serial'):
            self.ankles.control_cycle(self.feedback, no_control)

        self.solver.read_ok, self.solver.write_ok = True, False

        def control(state):
            return JointCommand(*state, np.full(29, 30.), np.full(29, 2.))

        with self.assertRaisesRegex(RuntimeError, 'serial-to-parallel'):
            self.ankles.control_cycle(self.feedback, control)
        self.solver.write_ok = True
        with self.assertRaisesRegex(ValueError, 'positive KP'):
            self.ankles.control_cycle(self.feedback, lambda state: control(state)._replace(kp=np.zeros(29)))
        result = self.ankles.control_cycle(self.feedback, control)
        np.testing.assert_allclose(result.position, self.feedback.position)
