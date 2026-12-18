#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np

class PIDLineFollower(Node):
    def __init__(self):
        super().__init__('pid_line_follower')

        # Subscriptions & Publishers
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.debug_pub = self.create_publisher(Image, '/camera/line_debug', 10)

        self.bridge = CvBridge()

        # ==================== PID PARAMETERS ====================
        self.kp = 0.0028       # Proportional gain (turning strength)
        self.ki = 0.00005      # Integral gain (cleans up small drift)
        self.kd = 0.0009       # Derivative gain (stops wobbling)

        # PID Internal States
        self.prev_error = 0.0
        self.integral = 0.0
        self.integral_limit = 500.0   # Anti-windup limit
        self.prev_time = self.get_clock().now()

        # Speed Settings
        self.base_speed = 0.55         # Forward speed on straight paths (m/s)
        self.min_speed = 0.10          # Minimum speed on sharp turns (m/s)
        self.max_turn_speed = 1.5      # Maximum angular turn speed (rad/s)

        self.get_logger().info("PID Line Follower Started! Ready to track.")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error: {e}")
            return

        h, w, _ = cv_image.shape

        # 1. Focus on bottom 35% of camera view (the ground directly ahead)
        crop_top = int(h * 0.65)
        crop = cv_image[crop_top:h, 0:w]

        # 2. Convert to grayscale & threshold the line
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        
        # Binary inverse for dark/black line on light ground
        _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

        # 3. Find line center using moments
        M = cv2.moments(thresh)
        twist = Twist()

        current_time = self.get_clock().now()
        dt = (current_time - self.prev_time).nanoseconds / 1e9

        if M['m00'] > 2000 and dt > 0.0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])

            screen_center = w / 2.0
            error = cx - screen_center  # Pixels off-center

            # ================= PID CALCULATION =================
            # P Term
            P = self.kp * error

            # I Term (with anti-windup clamping)
            self.integral += error * dt
            self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
            I = self.ki * self.integral

            # D Term (rate of error change)
            derivative = (error - self.prev_error) / dt
            D = self.kd * derivative

            # Total PID steering command
            pid_output = -(P + I + D)

            # Clamp turning speed to limits
            twist.angular.z = float(np.clip(pid_output, -self.max_turn_speed, self.max_turn_speed))

            # Dynamic speed adjustment: Slow down on sharp turns
            curve_severity = min(abs(error) / screen_center, 1.0)
            twist.linear.x = float(self.base_speed * (1.0 - 0.7 * curve_severity))

            # Update past states for next cycle
            self.prev_error = error
            self.prev_time = current_time

            # Visual overlay for debugging
            cv2.circle(crop, (cx, cy), 7, (0, 0, 255), -1)   # Red circle = line centroid
            cv2.line(crop, (int(screen_center), 0), (int(screen_center), h), (255, 0, 0), 2) # Blue line = center

        else:
            # Line lost: search behavior
            twist.linear.x = 0.04
            twist.angular.z = 0.4
            self.prev_time = current_time

        # Publish wheel motor command
        self.cmd_vel_pub.publish(twist)

        # Publish debug visualization image
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(crop, encoding="bgr8")
            self.debug_pub.publish(debug_msg)
        except CvBridgeError:
            pass

def main(args=None):
    rclpy.init(args=args)
    node = PIDLineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop_twist = Twist()
        node.cmd_vel_pub.publish(stop_twist)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()