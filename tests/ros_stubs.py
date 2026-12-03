"""Message/Node substitutes for adapter tests; these do NOT emulate DDS or ROS."""
import sys
import types
from types import SimpleNamespace as NS


class Drive:
    def __init__(self):
        self.header = NS(stamp=None)
        self.drive = NS(steering_angle=0., speed=0.)


class Node:
    test_preset="baseline"  # Inherited regression tests; fast preset has a dedicated test.
    def __init__(self, name):
        self.name = name
        self.parameters = {}
        self.publishers = []
        self.subscriptions = []
        self.logs = []

    def declare_parameter(self, key, value):
        self.parameters[key] = self.test_preset if key=="racing_preset" else value

    def get_parameter(self, key):
        return NS(value=self.parameters[key])

    def create_publisher(self, kind, topic, qos):
        p = NS(topic=topic, messages=[], publish=None)
        p.publish = lambda msg: p.messages.append(msg)
        self.publishers.append(p)
        return p

    def create_subscription(self, kind, topic, callback, qos):
        self.subscriptions.append(NS(topic=topic, callback=callback))

    def create_timer(self, period, callback):
        return NS(period=period, callback=callback)

    def get_clock(self):
        return NS(now=lambda: NS(to_msg=lambda: None))

    def get_logger(self):
        return NS(info=self.logs.append)


def install():
    modules = {
        'rclpy': {}, 'rclpy.node': {'Node': Node},
        'rclpy.executors': {'ExternalShutdownException': type('ExternalShutdownException', (Exception,), {})},
        'rclpy.qos': {'qos_profile_sensor_data': object()},
        'ackermann_msgs': {}, 'ackermann_msgs.msg': {'AckermannDriveStamped': Drive},
        'nav_msgs': {}, 'nav_msgs.msg': {'Odometry': NS},
        'sensor_msgs': {}, 'sensor_msgs.msg': {'LaserScan': NS},
        'std_msgs': {}, 'std_msgs.msg': {'Bool': NS, 'Int32': NS, 'String': NS},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


def odom(pose, vx=0., vy=0., yaw_rate=0.):
    import math
    x, y, yaw = pose
    return NS(pose=NS(pose=NS(position=NS(x=x, y=y), orientation=NS(x=0., y=0., z=math.sin(yaw/2), w=math.cos(yaw/2)))),
              twist=NS(twist=NS(linear=NS(x=vx, y=vy),angular=NS(z=yaw_rate))))
