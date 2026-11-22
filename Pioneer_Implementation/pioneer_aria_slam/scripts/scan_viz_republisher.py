#!/usr/bin/env python3
import copy

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan


class ScanVizRepublisher(Node):
    def __init__(self):
        super().__init__("scan_viz_republisher")
        self.declare_parameter("input_topic", "/scan")
        self.declare_parameter("output_topic", "/scan_viz")
        self.declare_parameter("stamp_delay_s", 0.35)
        self.declare_parameter("use_latest_tf_time", False)

        input_topic = self.get_parameter("input_topic").value
        output_topic = self.get_parameter("output_topic").value
        self.stamp_delay_s = float(self.get_parameter("stamp_delay_s").value)
        self.use_latest_tf_time = bool(self.get_parameter("use_latest_tf_time").value)

        input_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        output_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self.publisher = self.create_publisher(LaserScan, output_topic, output_qos)
        self.subscription = self.create_subscription(
            LaserScan, input_topic, self.on_scan, input_qos
        )
        if self.use_latest_tf_time:
            self.get_logger().info(
                f"Republishing {input_topic} as {output_topic} with stamp=0 "
                "so RViz uses the latest TF"
            )
        else:
            self.get_logger().info(
                f"Republishing {input_topic} as {output_topic} with "
                f"{self.stamp_delay_s:.2f}s visualization delay"
            )

    def on_scan(self, msg):
        out = copy.deepcopy(msg)
        if self.use_latest_tf_time:
            out.header.stamp.sec = 0
            out.header.stamp.nanosec = 0
        else:
            stamp = self.get_clock().now() - Duration(seconds=self.stamp_delay_s)
            out.header.stamp = stamp.to_msg()
        self.publisher.publish(out)


def main():
    rclpy.init()
    node = ScanVizRepublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
