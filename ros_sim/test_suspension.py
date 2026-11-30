import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np

from ros_sim.suspension import RELEASE_SECONDS, SOLES_ABOVE_FLOOR_M, Suspension
from ros_sim.worker import Worker


class SuspensionTest(unittest.TestCase):
    def test_reset_carries_body_weight_then_release_clears_wrench(self):
        model = mujoco.MjModel.from_xml_string('''
            <mujoco><worldbody><body name="robot/pelvis" pos="0 0 .96">
              <freejoint/><geom size=".05" mass="60"/>
              <body name="robot/waist_pitch_link" pos="0 0 .16">
                <geom pos=".05 0 0" size=".05" mass="5"/>
                <body name="robot/shoulder_pitch_l_link" pos="0 .15 .18"/>
                <body name="robot/shoulder_pitch_r_link" pos="0 -.15 .18"/>
              </body>
            </body></worldbody></mujoco>
        ''')
        data = mujoco.MjData(model)
        band = Suspension(model, data)
        self.assertEqual(band.apply(False), 0.)
        mujoco.mj_forward(model, data)
        original_height = data.qpos[2]
        band.reset_height(2)
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.qpos[2] - original_height, SOLES_ABOVE_FLOOR_M)
        self.assertAlmostEqual(band.apply(True), band.weight)
        wrench = data.xfrc_applied[band.body]
        torque = np.zeros(3)
        for shoulder, rope in zip(band.shoulders, band.bands):
            point = data.xpos[shoulder]
            np.testing.assert_array_equal(rope.point[:2], point[:2])
            self.assertGreater(rope.point[2], point[2])
            force = rope.Advance(point, np.zeros(3))
            np.testing.assert_allclose(force, [0., 0., band.weight/2])
            torque += np.cross(point - data.xipos[band.body], force)
        np.testing.assert_allclose(wrench[3:], torque, atol=1e-12)
        self.assertAlmostEqual(band.apply(False), band.weight)
        data.time += RELEASE_SECONDS / 2
        self.assertAlmostEqual(band.apply(False), band.weight / 2)
        data.time += RELEASE_SECONDS / 2
        self.assertEqual(band.apply(False), 0.)
        self.assertFalse(band.active)
        np.testing.assert_array_equal(wrench, np.zeros(6))

    def test_preparation_skips_policy_and_first_handoff_target_is_continuous(self):
        worker = Worker.__new__(Worker)
        worker.ticks = worker.segment_start = 0
        worker.preparing, worker.handoff_start = True, None
        worker.prepare_target = np.zeros(29)
        worker.targets, worker.compute_ms = [], []
        worker.planned, worker.stages, worker.requested = [None], [None], [None]
        phase = SimpleNamespace(cmd=(0.,)*3, kind='stand')
        worker.preview = SimpleNamespace(command=Mock(), goal=lambda frame: np.zeros(1),
                                         angles=np.zeros(5), phase=lambda frame: phase)
        worker.ctl = SimpleNamespace(frame=0, frames=5,
                                     reference={'goal': np.zeros((5, 1)), 'root_R': np.zeros((5, 3, 3))})

        def step():
            worker.ctl.frame += 1
            return np.ones(29)

        worker.ctl.step = Mock(side_effect=step)
        self.assertEqual(worker.infer([], (0.,)*3, prepare=True), [0.]*29)
        worker.ctl.step.assert_not_called()
        self.assertEqual(worker.stages[-1], 'prepare')

        worker.ticks = 2
        self.assertEqual(worker.infer([], (0.,)*3), [0.]*29)
        worker.ctl.step.assert_called_once_with()
        self.assertEqual(worker.stages[-1], 'stand')

        worker.ticks = 4
        target = worker.infer([], (0.,)*3)
        self.assertTrue(0. < target[0] < 1.)
        np.testing.assert_array_equal(target, np.asarray(target, dtype=np.float32))
