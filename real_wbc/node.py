"""Run record12 WBC on the ROS 2 interface used by Dex-RL."""

import argparse
import math
from pathlib import Path
from queue import Empty
import sys
import time

from ros_sim.joy import BACK_LIMIT, LIMITS, valid_joy


MOTOR_TOPICS = ('/leg/cmd_ctrl', '/waist/cmd_ctrl', '/arm/cmd_ctrl')
PERIOD = .01
FORWARD_LIMIT = .4


def _walk_velocity(joystick, flag):
    """Use the Dex-RL velocity fields in the neutral selector mode only."""
    axes = joystick.joy_map
    if not flag.enable or joystick.check_button_pressed_nums(axes):
        return None
    speeds = flag.x_speed_command, flag.y_speed_command, flag.yaw_speed_command
    if not all(math.isfinite(speed) for speed in speeds):
        return None
    vx, vy, yaw = (
        0. if abs(stick) < .05 else round(min(upper, max(lower, speed)), 2)
        for stick, speed, (lower, upper) in zip(
            (axes.y1, axes.x1, axes.x2), speeds,
            ((-BACK_LIMIT, FORWARD_LIMIT), (-LIMITS[1], LIMITS[1]), (-LIMITS[2], LIMITS[2])),
        )
    )
    return (0. if 0. < vx < .10 else vx, vy, yaw)


class _AnkleConversionGuard:
    def _reject_conversion(self):
        raise RuntimeError('The WBC hardware cycle owns ankle conversion')

    ankle_parallel_to_serial = _reject_conversion
    ankle_serial_to_parallel = _reject_conversion


def _check_layout(names, mapping):
    aliases = {'knee_pitch': 'knee', 'elbow_pitch': 'elbow', 'elbow_yaw': 'wrist_yaw'}
    for index, joint in enumerate(names):
        name = joint.removesuffix('_joint')
        if not name.startswith('waist_'):
            base, side = name.rsplit('_', 1)
            name = f'{side}_{aliases.get(base, base)}'
        if mapping.get_index_by_name(name) != index:
            raise ValueError(f'Dex-RL motor order differs from the WBC contract at {joint}')
    if mapping.whole_motor_nums != len(names):
        raise ValueError('Dex-RL motor count differs from the WBC contract')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dex-rl-root', required=True, type=Path, help='Dex-RL checkout containing Deploy_Tienkung')
    parser.add_argument('--config', type=Path, help='Dex-RL real-robot configuration override')
    parser.add_argument('--publish', action='store_true', help='Send commands to the real motor topics')
    args = parser.parse_args(argv)

    deploy = args.dex_rl_root.resolve() / 'Deploy_Tienkung'
    config_path = args.config or deploy / 'config/dex_config_real.yaml'
    if not (deploy / 'common/robot_interface.py').is_file() or not config_path.is_file():
        parser.error('Dex-RL Deploy_Tienkung and its real-robot configuration are required')
    sys.path.insert(0, str(deploy))

    import rclpy
    import yaml
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import Joy

    from common.joystick import JoystickHumanoid
    from common.robot_data import RobotData
    from common.robot_interface import RobotInterfaceImpl
    from FSM.fsm_base import FSMStateName
    from policy.stop.fsm_stop import FSMStateStop
    from policy.zero.fsm_zero import FSMStateZero

    from gait import contract
    from realtime.viewer_common import ensure_models
    from .control import HardwareCycle, WalkingPolicy

    config = yaml.safe_load(config_path.read_text())
    if config.get('sim') is not False or config.get('dt') != PERIOD or config.get('motor_num') != 29:
        parser.error('Expected Dex-RL real mode with 29 motors and a 100 Hz control period')
    ensure_models()
    policy = WalkingPolicy()
    data = RobotData(29, 35)
    data.config_file_ = str(config_path)

    class WBCMotorInterface(_AnkleConversionGuard, RobotInterfaceImpl):
        pass

    interface = WBCMotorInterface(data, str(config_path), sim=False)
    _check_layout(contract['joint_names'], interface.id_map)
    stop = FSMStateStop(data)
    zero = FSMStateZero(data)
    joystick = JoystickHumanoid(str(config_path))
    joystick.init()
    joystick.get_joy_flag().fsm_state_command = 'gotoSTOP'

    rclpy.init(args=[])
    node = rclpy.create_node('dex_wbc_real')
    try:
        interface.init(node)
        loop = HardwareCycle(interface, stop, zero, policy, FSMStateName, publish=args.publish)
        joy_time = None
        joy_timed_out = False
        walk_command = None
        a_pressed = False
        wbc_requested = False
        started = False
        start = time.monotonic()

        def receive_joy(message):
            nonlocal joy_time, joy_timed_out, a_pressed, wbc_requested, walk_command
            if valid_joy(message.axes):
                joystick.joy_map_read(message)
                joystick.joy_flag_update()
                flag = joystick.get_joy_flag()
                walk_command = _walk_velocity(joystick, flag)
                pressed = message.axes[8] == 1.0
                if not flag.enable or flag.fsm_state_command != 'gotoWALKAMP':
                    wbc_requested = False
                elif pressed and not a_pressed:
                    wbc_requested = True
                a_pressed = pressed
                joy_time = time.monotonic()
                joy_timed_out = False

        def shared_command_topics():
            return args.publish and any(node.count_publishers(topic) > 1 for topic in MOTOR_TOPICS)

        def tick():
            nonlocal started, joy_timed_out, wbc_requested, walk_command
            now = time.monotonic()
            flag = joystick.get_joy_flag()
            if shared_command_topics():
                raise RuntimeError('Another ROS node is publishing on the Dex-RL motor command topics')
            if joy_time is None:
                return
            if now - joy_time > .3:
                wbc_requested = False
                walk_command = None
                if started:
                    flag.fsm_state_command = 'gotoSTOP'
                    loop.damping_stop(flag)
                    if not joy_timed_out:
                        joy_timed_out = True
                        node.get_logger().warning('Joy timed out. Re-enter ZERO before enabling WBC.')
                return
            if not started and flag.fsm_state_command != 'gotoZERO':
                return
            try:
                previous = loop.phase
                requested, wbc_requested = wbc_requested, False
                loop.step(flag, now - start, wbc_requested=requested, walk_command=walk_command)
                started = True
                if previous != loop.phase:
                    phase = 'WBC' if loop.phase == FSMStateName.WALKAMP else loop.phase.name
                    node.get_logger().info(f'Entered {phase}')
                elif requested and loop.phase == FSMStateName.ZERO:
                    node.get_logger().warning('ZERO is not ready. Wait for it to settle, then press A again.')
            except (Empty, TimeoutError) as error:
                if started:
                    raise RuntimeError('Dex-RL feedback lost') from error

        node.create_subscription(Joy, '/sbus_data', receive_joy, 5)
        node.create_timer(PERIOD, tick)
        node.get_logger().info('Motor publication enabled' if args.publish else 'Shadow mode: motor publication disabled')
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            if started and args.publish and rclpy.ok() and not shared_command_topics():
                loop.damping_stop(joystick.get_joy_flag())
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
