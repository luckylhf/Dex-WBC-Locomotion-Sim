"""Dex-RL motor I/O, ZERO state and online record12 WBC."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from dex_mimic.deployment.dex_rl_ankle import DexRLAnkleTransmission, JointCommand, JointState
from dex_mimic.deployment.runtime import quat_to_mat
from gait import contract
from realtime.omni_preview import ZERO, OmniPreview, yaw_rot
from realtime.sim import initial_controller


HANDOFF_TICKS = 30  # 0.3 s at 100 Hz, with both endpoints included.
ZERO_SETTLE_SECONDS = .20
ZERO_FEEDBACK_MAX_AGE = .10
ZERO_POSITION_TOLERANCE = .10  # rad
ZERO_VELOCITY_TOLERANCE = .20  # rad/s
PREVIEW_TRIM_FRAME = 400


class WalkingPolicy:
    """50 Hz footstep references and frozen record12 inference."""

    def __init__(self):
        root = Path(__file__).resolve().parents[1]
        self.calibration = json.loads((root / 'ros_sim/forward_calibration.json').read_text())
        self.options = json.loads((root / 'realtime/omni_calibration.json').read_text())
        self.preview = OmniPreview(self.calibration, self.options)
        with TemporaryDirectory(prefix='dex-wbc-real-') as directory:
            self.controller = initial_controller(self.preview, Path(directory))
        if self.controller.root_feedback:
            raise ValueError('This hardware entry requires a proprioceptive WBC policy')
        self.limits = self.preview.ik.limits
        self.kp = np.array(contract['kp'], dtype=float)
        self.kd = np.array(contract['kd'], dtype=float)
        # Dex-Mimic uses these gains for both its preparation pose and standing.
        for side in ('l', 'r'):
            elbow_yaw = contract['joint_names'].index(f'elbow_yaw_{side}_joint')
            wrists = [contract['joint_names'].index(f'wrist_{axis}_{side}_joint')
                      for axis in ('pitch', 'roll')]
            self.kp[elbow_yaw], self.kd[elbow_yaw] = 150., 5.
            self.kp[wrists], self.kd[wrists] = 200., 2.

    def enter(self, quaternion):
        rotation = quat_to_mat(quaternion)
        self.heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        self.preview = OmniPreview(self.calibration, self.options, model=self.preview.ik.model)
        self.frame = 0
        self.controller.reset()

    def step(self, state, quaternion, gyro, walk_command):
        preview = self.preview
        frame = self.frame
        if frame >= PREVIEW_TRIM_FRAME:
            frame = preview.trim_history(frame)
        preview.command(frame, walk_command)
        ctl = self.controller
        # The planner owns the clock. Inference reuses one writable reference slot.
        ctl.frame = 0
        ctl.reference['goal'][0] = preview.goal(frame)
        ctl.reference['root_R'][0] = yaw_rot(self.heading + preview.angles[frame])
        target = ctl.step(state.position, state.velocity, quaternion, gyro)
        self.frame = frame + 1
        return np.clip(target, self.limits[:, 0], self.limits[:, 1])


class HardwareCycle:
    """100 Hz Dex-RL motor cycle. Only alternate ticks update the WBC target."""

    def __init__(self, interface, stop, zero, policy, states, *, publish=False):
        if not interface.initialized or interface.sim is not False or interface.fun_s2p is None:
            raise ValueError('HardwareCycle requires an initialized Dex-RL real interface and ankle solver')
        self.interface = interface
        self.data = interface.robot_data_
        self.stop_state = stop
        self.zero = zero
        self.policy = policy
        self.states = states
        self.publish = publish
        self.phase = states.STOP
        self._stop_holding = False
        self._damping = False
        self._last_serial_command = None
        self._zero_stable_since = None
        self.transmission = DexRLAnkleTransmission(contract['joint_names'], solver=interface.fun_s2p)
        self.zeros = np.zeros(len(contract['joint_names']))
        self.tail = slice(interface.floating_base_dof, None)

    def step(self, flag, time_passed, *, wbc_requested=False, walk_command=ZERO):
        io, data, tail = self.interface, self.data, self.tail
        io.update_sensor_states()
        io.update_robot_state()
        data.time_now_ = time_passed
        feedback = JointState(*(values[tail].copy() for values in (data.q_a_, data.q_dot_a_, data.tau_a_)))
        if not flag.enable:
            flag.fsm_state_command = 'gotoSTOP'
            return self.damping_stop(flag, feedback.position)
        if self._damping and flag.fsm_state_command != 'gotoZERO':
            return self.damping_stop(flag, feedback.position)
        self._damping = False
        serial_command = None

        def joint_control(state):
            nonlocal serial_command
            command = self._joint_command(state, flag, wbc_requested, walk_command)
            serial_command = JointCommand(*(value.copy() for value in command))
            return serial_command

        command = self.transmission.control_cycle(feedback, joint_control)
        result = self._send(command, flag)
        self._last_serial_command = serial_command
        return result

    def _zero_ready(self, state):
        last = self._last_serial_command
        now = time.monotonic()
        fresh = all(now - self.interface.last_received.get(group, -np.inf) <= ZERO_FEEDBACK_MAX_AGE
                    for group in ('leg', 'waist', 'arm', 'imu'))
        if (not fresh or last is None or self.zero.q_factor_ < self.zero.interp_max_
                or np.max(np.abs(last.position - state.position)) > ZERO_POSITION_TOLERANCE
                or np.max(np.abs(state.velocity)) > ZERO_VELOCITY_TOLERANCE):
            self._zero_stable_since = None
            return False
        elapsed = self.data.time_now_
        if self._zero_stable_since is None:
            self._zero_stable_since = elapsed
        return elapsed - self._zero_stable_since >= ZERO_SETTLE_SECONDS

    def _transition(self, flag, state, wbc_requested):
        zero_ready = self.phase == self.states.ZERO and self._zero_ready(state)
        if flag.fsm_state_command == 'gotoSTOP':
            phase = self.states.STOP
        elif flag.fsm_state_command == 'gotoZERO':
            phase = self.states.ZERO
        elif flag.fsm_state_command == 'gotoWALKAMP' and wbc_requested and zero_ready:
            # WALKAMP is only the Dex-RL driver's 29-axis publication allowlist entry.
            phase = self.states.WALKAMP
        else:
            return
        if phase == self.phase:
            return
        self._exit_phase()
        self.phase = phase
        if phase == self.states.ZERO:
            self.zero.on_enter()
            self._zero_stable_since = None
        elif phase == self.states.WALKAMP:
            self.tick = 0
            self._handoff_origin = self._last_serial_command
            self._walk_armed = False

    def _exit_phase(self):
        if self.phase == self.states.ZERO:
            self.zero.on_exit()
        elif self._stop_holding:
            self.stop_state.on_exit()
            self._stop_holding = False

    def _joint_command(self, state, flag, wbc_requested, walk_command):
        data, tail = self.data, self.tail
        data.q_a_[tail], data.q_dot_a_[tail], data.tau_a_[tail] = state
        self._transition(flag, state, wbc_requested)
        if self.phase != self.states.WALKAMP:
            if self.phase == self.states.STOP and not self._stop_holding:
                # Dex-RL STOP latches the measured pose after parallel-to-serial conversion.
                self.stop_state.on_enter()
                self._stop_holding = True
            controller = self.stop_state if self.phase == self.states.STOP else self.zero
            controller.run(flag)
            kp, kd = ((self.policy.kp, self.policy.kd) if self.phase == self.states.ZERO
                      else (data.joint_kp_p_, data.joint_kd_p_))
            command = JointCommand(data.q_d_[tail], data.q_dot_d_[tail], data.tau_d_[tail],
                                   kp, kd)
        else:
            quaternion = data.get_robot_quat()
            if self.tick == 0:
                self.policy.enter(quaternion)
            if walk_command == ZERO:
                self._walk_armed = True
            if self.tick % 2 == 0:
                velocity = walk_command if self._walk_armed and self.tick >= HANDOFF_TICKS else None
                self.target = self.policy.step(state, quaternion, data.get_angular_velocity(), velocity or ZERO)
            target = JointCommand(self.target, self.zeros, self.zeros, self.policy.kp, self.policy.kd)
            command = self._handoff_command(target)
            self.tick += 1
        data.q_d_s_[tail] = command.position
        return command

    def _handoff_command(self, target):
        start = self._handoff_origin
        if self.tick == 0:
            return start
        if self.tick >= HANDOFF_TICKS:
            return target
        progress = self.tick / HANDOFF_TICKS
        blend = progress**2 * (3. - 2. * progress)
        # ZERO and standing WBC share gains, so only the position target is blended.
        position = (1. - blend) * start.position + blend * target.position
        return JointCommand(position, self.zeros, self.zeros, target.kp, target.kd)

    def damping_stop(self, flag, position=None):
        self._exit_phase()
        self.phase = self.states.STOP
        self._damping = True
        self._last_serial_command = None
        position = self.zeros if position is None else position
        # Damping-only stop matches Dex-RL's fault path and bypasses the position-PD conversion.
        return self._send(JointCommand(position, self.zeros, self.zeros, self.zeros, np.ones_like(self.zeros)), flag)

    def _send(self, command, flag):
        io, data, tail = self.interface, self.data, self.tail
        data.q_d_[tail], data.q_dot_d_[tail], data.tau_d_[tail] = command[:3]
        data.joint_kp_p_[:], data.joint_kd_p_[:] = command[3:]
        io.update_param(current_state=self.phase)
        io.convert_to_motor_commands()
        if self.publish:
            io.publish_motor_commands(flag)
        return command
