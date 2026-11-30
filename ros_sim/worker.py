"""Run the frozen WBC and native physics behind the ROS version boundary."""
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from gait import contract, dt
from realtime.omni import FootMeasurements
from realtime.omni_preview import OmniPreview, yaw_rot
from realtime.sim import initialize
from realtime.viewer_common import grow_reference, writable_reference
from ros_sim.suspension import POSE_HEADER, Suspension

HANDOFF_SECONDS = .3


class Worker:
    def __init__(self, out):
        self.out = out
        self.calibration = Path(__file__).with_name('forward_calibration.json')
        self.calibration_data = json.loads(self.calibration.read_text())
        self.options = json.loads((Path(__file__).resolve().parents[1] / 'realtime/omni_calibration.json').read_text())
        self.preview = OmniPreview(self.calibration_data, self.options)
        self.ctl, self.plant = initialize(self.preview, out, 400)
        writable_reference(self.ctl)
        if self.ctl.root_feedback:
            raise ValueError('ROS simulation requires the frozen proprioceptive controller')
        self.measures = FootMeasurements(self.plant)
        m, d, aids = self.plant.model, self.plant.data, self.plant.aids
        self.kp = m.actuator_gainprm[aids, 0].copy()
        self.kd = -m.actuator_biasprm[aids, 2].copy()
        if not np.array_equal(self.kp, -m.actuator_biasprm[aids, 1]):
            raise ValueError('Frozen actuator is not a position servo')
        if not np.allclose(self.kp, contract['kp']) or not np.allclose(self.kd, contract['kd']):
            raise ValueError('Frozen actuator gains differ from the contract')
        self.substeps = round(.01 / m.opt.timestep)
        if (self.substeps * 2 != contract['decimation'] or not np.isclose(m.opt.timestep, .005)):
            raise ValueError('Expected two physics substeps per ROS command')
        self.viewer = None
        self.suspension = Suspension(m, d)
        self.peak_tension = 0.
        self.ticks = 0
        self.segment_start = 0
        self.initial_pose = d.qpos.copy()
        self.prepare_target = self.initial_pose[self.plant.qadr].astype(np.float32)
        self.preparing = False
        self.handoff_start = None
        self.reset_frames, self.plan_segments = [], []
        self.trace, self.gaps, self.poses, self.times = [], [], [], []
        self.requested, self.planned, self.stages, self.targets, self.compute_ms = [], [], [], [], []
        self.record((0., 0., 0.), (0., 0., 0.), 'stand')

    def record(self, requested, planned, stage):
        row, gap = self.measures.snapshot(self.ticks // 2)
        self.trace.append(row)
        self.gaps.append(gap)
        self.times.append(float(self.plant.data.time))
        self.poses.append(self.plant.data.qpos.copy())
        self.requested.append(requested)
        self.planned.append(planned)
        self.stages.append(stage)

    def feedback(self):
        q, qd, quat, gyro = self.plant.sensors()
        return [v.tolist() for v in (q, qd, quat, gyro)]

    def plan_segment(self, end_frame, *, include_future=False):
        preview, start = self.preview, self.segment_start
        count = end_frame - start
        blocks = [dict(kind=b.kind, side='LR'[b.side], start_s=(start+b.start)*dt,
                       end_s=(start+(b.end if include_future else min(b.end, count)))*dt, cmd=b.cmd)
                  for b in preview.blocks if b.start < count]
        return preview.angles[:count], np.asarray(preview.positions[:count])-preview.offset, blocks

    def reset(self):
        """Restore the WBC start pose at the band equilibrium and clear the last plan."""
        if self.ticks % 2:
            raise RuntimeError('Reset must occur on a policy tick')
        frame = self.ticks // 2
        if frame > self.segment_start:
            self.plan_segments.append(self.plan_segment(frame))
        self.segment_start = frame
        self.reset_frames.append(frame)
        self.preview = OmniPreview(self.calibration_data, self.options, model=self.plant.model)
        self.ctl.reset()
        self.preparing = True
        self.handoff_start = None

        p, m, d = self.plant, self.plant.model, self.plant.data
        elapsed = d.time
        mujoco.mj_resetData(m, d)
        d.time = elapsed
        d.qpos[:] = self.initial_pose
        d.ctrl[p.aids] = d.qpos[p.qadr]
        mujoco.mj_forward(m, d)
        self.suspension.reset_height(p.rq + 2)
        mujoco.mj_forward(m, d)
        self.trace[-1], self.gaps[-1] = self.measures.snapshot(frame)
        self.poses[-1] = d.qpos.copy()
        self.requested[-1] = self.planned[-1] = (0., 0., 0.)
        self.stages[-1] = 'prepare'
        return self.feedback()

    def infer(self, state, command, prepare=False):
        start = time.perf_counter()
        frame = self.ctl.frame
        if frame != self.ticks // 2 - self.segment_start or self.ticks % 2:
            raise RuntimeError('Unexpected policy clock')
        if frame + 2 >= self.ctl.frames:
            grow_reference(self.ctl, 400)
        command = tuple(command)
        self.preview.command(frame, command)
        self.ctl.reference['goal'][frame] = self.preview.goal(frame)
        self.ctl.reference['root_R'][frame] = yaw_rot(self.preview.angles[frame])
        block = self.preview.phase(frame)
        self.planned[-1], self.stages[-1], self.requested[-1] = block.cmd, block.kind, command
        if prepare:
            # Leave the policy history empty while position PD holds the reset stance.
            target = self.prepare_target
            self.stages[-1] = 'prepare'
            self.ctl.frame += 1
        else:
            target = self.ctl.step(*state)
            self.compute_ms.append((time.perf_counter() - start) * 1000)
            if self.preparing:
                self.preparing = False
                self.handoff_start = frame
            if self.handoff_start is not None:
                progress = (frame - self.handoff_start) * dt / HANDOFF_SECONDS
                if progress >= 1.:
                    self.handoff_start = None
                else:
                    blend = progress**2 * (3. - 2. * progress)
                    target = (1. - blend) * self.prepare_target + blend * target
        target = np.asarray(target, dtype=np.float32)
        self.targets.append(target.copy())
        return target.tolist()

    def advance(self, target, kp, kd, speed, effort, suspend=False):
        if not (np.array_equal(kp, self.kp) and np.array_equal(kd, self.kd) and not any(speed) and not any(effort)):
            raise ValueError('Unsupported actuator command for the frozen plant')
        target = np.asarray(target, dtype=np.float32)
        if target.shape != self.kp.shape or not np.isfinite(target).all():
            raise ValueError('Invalid joint targets')
        p, m, d = self.plant, self.plant.model, self.plant.data
        d.ctrl[p.aids] = target
        tension = self.suspension.apply(suspend)
        self.peak_tension = max(self.peak_tension, tension)
        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
            rub, body = self.measures.contacts()[1:]
            self.measures.rub_steps += rub
            self.measures.body_steps += body
        self.ticks += 1
        mujoco.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or abs(d.time - self.ticks*.01) > 1e-8:
            raise FloatingPointError('Invalid MuJoCo state or physics clock reset')
        if self.ticks % 2 == 0:
            self.record(self.requested[-1], self.planned[-1], self.stages[-1])
        if self.viewer is not None:
            anchors = [band.point for band in self.suspension.bands] if self.suspension.active else None
            self.viewer.publish(d.qpos, anchors)
        viewer_code = self.viewer.process.poll() if self.viewer is not None else None
        return dict(state=self.feedback(), body_contacts=self.measures.body_steps, viewer_exit_code=viewer_code,
                    suspension_active=self.suspension.active, suspension_tension_n=tension)

    def save(self, trials, completed, ros):
        out = self.out
        if not np.allclose(np.diff(self.times), dt, atol=1e-9, rtol=0):
            raise ValueError('Non-continuous recorded physics clock')
        data = self.plant.data
        body = self.suspension.body
        if np.any(data.xfrc_applied[:body]) or np.any(data.xfrc_applied[body+1:]) or np.any(data.qfrc_applied):
            raise ValueError('Unexpected applied force')
        np.save(out/'telemetry.npy', self.trace)
        np.save(out/'clearance.npy', self.gaps)
        np.savez_compressed(out/'rollout.trajectory.npz', qpos=self.poses, physics_time=self.times,
                            control_dt=dt, joint_targets=self.targets, policy_sha256=contract['policy_sha256'],
                            model_sha256=contract['model_sha256'])
        segments = self.plan_segments + [self.plan_segment(len(self.poses), include_future=True)]
        yaw, root, blocks = zip(*segments)
        np.savez_compressed(out/'commands.npz', requested=self.requested, planned=self.planned,
                            stage=self.stages, ref_yaw=np.concatenate(yaw), reference_root=np.concatenate(root))
        run = dict(completed=completed, duration_s=float(self.plant.data.time), physics_resets=len(self.reset_frames),
                   physics_steps=self.ticks*self.substeps, policy_updates=len(self.compute_ms),
                   prepare_updates=len(self.targets)-len(self.compute_ms),
                   actuator_commands=self.ticks, trials=trials, ros=ros, no_external_support=self.peak_tension == 0.,
                   suspension_peak_tension_n=self.peak_tension,
                   suspension_reset_seconds=[frame*dt for frame in self.reset_frames],
                   rub_substeps=self.measures.rub_steps, nonsupport_ground_substeps=self.measures.body_steps,
                   minimum_pelvis_height_m=float(np.min(np.asarray(self.poses)[:, 2])),
                   policy_compute_ms_p95=float(np.percentile(self.compute_ms, 95)) if self.compute_ms else None,
                   calibration_sha256=hashlib.sha256(self.calibration.read_bytes()).hexdigest(),
                   blocks=[block for segment in blocks for block in segment])
        (out/'run.json').write_text(json.dumps(run, indent=2)+'\n')
        return run


class ViewerProcess:
    """Send pose snapshots without waiting for display refresh or user input."""

    def __init__(self, model_path, out):
        self.connection, display = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.connection.setblocking(False)
        try:
            with display:
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name('viewer.py')), str(model_path),
                     str(display.fileno()), str(out/'viewer_timing.json')],
                    pass_fds=(display.fileno(),), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        except BaseException:
            self.connection.close()
            raise

    def publish(self, qpos, anchors=None):
        points = (0.,)*6 if anchors is None else np.asarray(anchors).ravel()
        try:
            self.connection.send(POSE_HEADER.pack(time.monotonic(), anchors is not None, *points) + qpos.tobytes())
        except (BlockingIOError, BrokenPipeError, ConnectionResetError):
            pass

    def close(self):
        self.connection.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()


def main():
    worker = Worker(Path(sys.argv[1]))
    if '--viewer' in sys.argv[2:]:
        worker.viewer = ViewerProcess(worker.ctl.bundle / 'model.mjb', worker.out)
        worker.viewer.publish(worker.plant.data.qpos)
    print(json.dumps(dict(joints=contract['joint_names'], state=worker.feedback(),
                          kp=worker.kp.tolist(), kd=worker.kd.tolist())), flush=True)
    commands = {'infer': worker.infer, 'advance': worker.advance, 'reset': worker.reset, 'save': worker.save}
    try:
        for line in sys.stdin:
            method, values = json.loads(line)
            result = commands[method](*values)
            print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        if worker.viewer is not None:
            worker.viewer.close()


if __name__ == '__main__':
    main()
