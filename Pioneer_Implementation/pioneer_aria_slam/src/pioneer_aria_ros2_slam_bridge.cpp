/*
 * ROS2 + ARIA bridge for a Pioneer P3AT.
 *
 * This node runs on the external computer, connects to the robot through ARIA,
 * and exposes the minimum ROS2 interfaces normally needed before running a 2D
 * SLAM node such as slam_toolbox:
 *
 *   - subscribes: /cmd_vel       geometry_msgs/msg/Twist
 *   - publishes:  /odom          nav_msgs/msg/Odometry
 *   - publishes:  /scan          sensor_msgs/msg/LaserScan, if ARIA connects a laser
 *   - publishes:  /sonar_i       sensor_msgs/msg/Range, for each ARIA sonar
 *   - broadcasts: odom -> base_link
 *
 * Example:
 *
 *   ros2 run <your_package> pioneer_aria_ros2_slam_bridge \
 *     --ros-args -p host_last_octet:=21 -p remote_port:=8101
 *
 * If your Pioneer is at a different final IP number, only change the last octet:
 *
 *   --ros-args -p host_last_octet:=34
 *
 * Then run SLAM separately, for example:
 *
 *   ros2 launch slam_toolbox online_async_launch.py
 */

#include "Aria.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/range.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/transform_broadcaster.h"

using namespace std::chrono_literals;

namespace
{
constexpr double kPi = 3.14159265358979323846;

double degToRad(double degrees)
{
  return degrees * kPi / 180.0;
}

double radToDeg(double radians)
{
  return radians * 180.0 / kPi;
}

double clamp(double value, double low, double high)
{
  return std::max(low, std::min(value, high));
}

double normalizeAngle(double radians)
{
  while (radians > kPi) {
    radians -= 2.0 * kPi;
  }
  while (radians < -kPi) {
    radians += 2.0 * kPi;
  }
  return radians;
}

geometry_msgs::msg::Quaternion yawToQuaternion(double yaw_rad)
{
  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, yaw_rad);
  return tf2::toMsg(q);
}
}  // namespace

class PioneerAriaRos2SlamBridge : public rclcpp::Node
{
public:
  PioneerAriaRos2SlamBridge()
  : Node("pioneer_aria_ros2_slam_bridge")
  {
    declareParameters();
    readParameters();
    connectRobot();
    last_cmd_vel_time_ = now();

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic_, 10);
    if (connect_laser_) {
      scan_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(scan_topic_, 10);
    }
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      cmd_vel_topic_,
      10,
      std::bind(&PioneerAriaRos2SlamBridge::cmdVelCallback, this, std::placeholders::_1));

    publish_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / publish_rate_hz_),
      std::bind(&PioneerAriaRos2SlamBridge::publishRobotState, this));

    watchdog_timer_ = create_wall_timer(100ms, std::bind(&PioneerAriaRos2SlamBridge::watchdog, this));

    RCLCPP_INFO(
      get_logger(),
      "Connected to Pioneer through ARIA at %s:%d. Publishing odom='%s', scan='%s'.",
      remote_host_.c_str(),
      remote_port_,
      odom_topic_.c_str(),
      scan_topic_.c_str());
  }

  ~PioneerAriaRos2SlamBridge() override
  {
    robot_.lock();
    robot_.setVel(0.0);
    robot_.setRotVel(0.0);
    robot_.disableMotors();
    robot_.unlock();

    robot_.stopRunning();
    robot_.disconnect();
  }

private:
  void declareParameters()
  {
    declare_parameter<std::string>("host_prefix", "192.168.0.");
    declare_parameter<int>("host_last_octet", 21);
    declare_parameter<std::string>("remote_host", "");
    declare_parameter<int>("remote_port", 8101);

    declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    declare_parameter<std::string>("odom_topic", "/odom");
    declare_parameter<std::string>("scan_topic", "/scan");
    declare_parameter<std::string>("odom_frame_id", "odom");
    declare_parameter<std::string>("base_frame_id", "base_link");
    declare_parameter<std::string>("scan_frame_id", "base_link");

    declare_parameter<double>("publish_rate_hz", 20.0);
    declare_parameter<double>("cmd_vel_timeout_s", 0.5);
    declare_parameter<double>("max_linear_mps", 0.30);
    declare_parameter<double>("max_angular_radps", 1.05);
    declare_parameter<bool>("publish_tf", true);
    declare_parameter<bool>("reset_odom_on_start", true);
    declare_parameter<bool>("stabilize_stationary_heading", true);

    // On the -sh controllers the reported heading is fused with an internal gyro.
    // A gyro whose bias is not calibrated turns that heading into a steady false
    // rotation: Brasilia_3841 was measured drifting 8.66 deg/s with the robot
    // standing still, 13.53 deg/s before a power cycle, while the reported
    // angular velocity stayed at exactly zero and the position did not move.
    // Disabling the gyro makes the heading come from the wheel encoders alone.
    // The setting is not stored in the robot: a power cycle brings the gyro back.
    declare_parameter<bool>("disable_gyro", false);

    // Ratio of the distance the robot really travels to the distance it reports.
    // The ARCOS firmware converts encoder counts to millimetres with the wheel
    // diameter of the original P3-AT, 224 mm, and ARIA passes that through
    // unchanged: both ArRobotP3ATSH and params/p3at-sh.p set DistConvFactor to
    // 1.0, so the assumption lives in the robot, where it cannot be edited.
    //
    // Brasilia_3841 runs 190.4 mm wheels. Measured over three 10 m runs it
    // reported 10.002 m while travelling 8.500 m, a factor of 0.84986, and
    // 190.4 / 224.0 = 0.84993. The wheels explain the error entirely.
    //
    // Applied to the reported pose and velocities, and inverted on the commands,
    // so that asking for 0.2 m/s produces 0.2 m/s on the floor.
    //
    // Measure it per robot with scripts/straight_line_test.py.
    //
    // This one covers translation only. Rotation has its own factor because it
    // depends on the effective track width as well as on the wheels, and mixing
    // the two would make neither measurable: see rotation_scale.
    declare_parameter<double>("odometry_scale", 1.0);

    // The same correction expressed as what it physically is, for anyone who
    // would rather state the wheel than a ratio. Give wheel_diameter_m and the
    // scale is computed from it; leave it at zero and odometry_scale is used as
    // given. The two are the same number: scale = wheel / firmware_wheel.
    //
    // firmware_wheel_diameter_m is what ARCOS believes it is driving, 0.224 m
    // for a P3-AT, which is the figure the conversion inside the robot was built
    // around and which nothing outside the robot can change.
    //
    // Use the EFFECTIVE diameter, the one measured by driving, not the one
    // measured on the tyre with a tape. LEIA's tyre measures 0.193 m and rolls
    // like 0.1893 m: the 2 % is the tyre flattening under the robot, and the
    // ground covered per turn is what odometry is made of.
    declare_parameter<double>("wheel_diameter_m", 0.0);
    declare_parameter<double>("firmware_wheel_diameter_m", 0.224);

    // Same idea for turning: the ratio of the angle the robot really turns to
    // the angle it reports. It absorbs both the wheel diameter and the effective
    // track width, which is why it is measured on its own with
    // scripts/rotation_test.py rather than derived from odometry_scale.
    //
    // Only meaningful while the gyro is disabled. With the gyro on, the reported
    // angle does not come from the wheels and must not be scaled.
    declare_parameter<double>("rotation_scale", 1.0);

    // A robot whose two sides do not match turns better one way than the other,
    // and one factor cannot describe that. LABROVIS reads 1.03472 clockwise and
    // 0.95877 counter-clockwise: 0.99674 in common, which rotation_scale takes
    // care of, and +-3.81 % that it cannot, 68 degrees over five turns.
    //
    // Give both of these and each direction is corrected with its own figure.
    // Leave them at zero and rotation_scale is used for both, as before.
    //
    // The correction has to work on increments, not on the absolute heading: a
    // robot that turns one way and then back must be given one factor and then
    // the other, which a single multiplication of the total angle cannot do.
    declare_parameter<double>("rotation_scale_cw", 0.0);
    declare_parameter<double>("rotation_scale_ccw", 0.0);

    // Which direction the robot is turning is read from the angular velocity it
    // reports, not from the sign of the heading increment. The increment is the
    // difference of two noisy angles, so it changes sign constantly while the
    // robot is still, and giving those halves different factors manufactures a
    // drift: simulated at 20 Hz with 0.1 deg of measurement noise, a stationary
    // robot wandered 36.7 degrees in twenty minutes. The velocity reads exactly
    // 0.000000 when nothing is moving, which was measured on both robots, so it
    // gates cleanly. The same simulation drifts 0.127 degrees this way.
    //
    // Below this speed neither factor applies and the average is used.
    declare_parameter<double>("rotation_gate_radps", 0.02);
    declare_parameter<double>("stationary_linear_epsilon_mps", 0.01);
    declare_parameter<double>("stationary_angular_epsilon_radps", 0.02);
    declare_parameter<double>("stationary_position_epsilon_m", 0.003);

    declare_parameter<bool>("connect_laser", true);
    declare_parameter<bool>("force_laser_connect", true);
    declare_parameter<double>("laser_range_min_m", 0.05);
    declare_parameter<double>("laser_range_max_m", 30.0);

    declare_parameter<bool>("publish_sonar", true);
    declare_parameter<double>("sonar_field_of_view_rad", 0.52);
    declare_parameter<double>("sonar_min_range_m", 0.02);
    declare_parameter<double>("sonar_max_range_m", 5.0);
    // Prefixed onto every sonar frame, so three rings do not share frame names.
    declare_parameter<std::string>("sonar_frame_prefix", "");
  }

  void readParameters()
  {
    const auto host_prefix = get_parameter("host_prefix").as_string();
    const auto host_last_octet = get_parameter("host_last_octet").as_int();
    const auto explicit_remote_host = get_parameter("remote_host").as_string();

    if (!explicit_remote_host.empty()) {
      remote_host_ = explicit_remote_host;
    } else {
      remote_host_ = host_prefix + std::to_string(host_last_octet);
    }

    remote_port_ = static_cast<int>(get_parameter("remote_port").as_int());
    cmd_vel_topic_ = get_parameter("cmd_vel_topic").as_string();
    odom_topic_ = get_parameter("odom_topic").as_string();
    scan_topic_ = get_parameter("scan_topic").as_string();
    odom_frame_id_ = get_parameter("odom_frame_id").as_string();
    base_frame_id_ = get_parameter("base_frame_id").as_string();
    scan_frame_id_ = get_parameter("scan_frame_id").as_string();

    publish_rate_hz_ = get_parameter("publish_rate_hz").as_double();
    cmd_vel_timeout_s_ = get_parameter("cmd_vel_timeout_s").as_double();
    max_linear_mps_ = get_parameter("max_linear_mps").as_double();
    max_angular_radps_ = get_parameter("max_angular_radps").as_double();
    publish_tf_ = get_parameter("publish_tf").as_bool();
    reset_odom_on_start_ = get_parameter("reset_odom_on_start").as_bool();
    stabilize_stationary_heading_ = get_parameter("stabilize_stationary_heading").as_bool();
    disable_gyro_ = get_parameter("disable_gyro").as_bool();
    odometry_scale_ = get_parameter("odometry_scale").as_double();

    const auto wheel_m = get_parameter("wheel_diameter_m").as_double();
    const auto wheel_firmware_m = get_parameter("firmware_wheel_diameter_m").as_double();

    if (wheel_m > 0.0) {
      if (wheel_firmware_m <= 0.0) {
        throw std::runtime_error("firmware_wheel_diameter_m must be positive");
      }

      odometry_scale_ = wheel_m / wheel_firmware_m;

      RCLCPP_INFO(
        get_logger(),
        "Wheel %.4f m against the %.4f m the firmware assumes: odometry_scale %.5f.",
        wheel_m, wheel_firmware_m, odometry_scale_);
    }
    rotation_scale_ = get_parameter("rotation_scale").as_double();
    rotation_scale_cw_ = get_parameter("rotation_scale_cw").as_double();
    rotation_scale_ccw_ = get_parameter("rotation_scale_ccw").as_double();
    rotation_gate_radps_ = get_parameter("rotation_gate_radps").as_double();

    rotation_asymmetric_ = (rotation_scale_cw_ > 0.0 && rotation_scale_ccw_ > 0.0);

    if (rotation_asymmetric_) {
      RCLCPP_INFO(
        get_logger(),
        "Rotation corrected per direction: %.5f clockwise, %.5f counter-clockwise.",
        rotation_scale_cw_, rotation_scale_ccw_);
    }

    if (odometry_scale_ <= 0.0 || rotation_scale_ <= 0.0) {
      throw std::runtime_error("odometry_scale and rotation_scale must be positive");
    }
    stationary_linear_epsilon_mps_ = get_parameter("stationary_linear_epsilon_mps").as_double();
    stationary_angular_epsilon_radps_ = get_parameter("stationary_angular_epsilon_radps").as_double();
    stationary_position_epsilon_m_ = get_parameter("stationary_position_epsilon_m").as_double();

    connect_laser_ = get_parameter("connect_laser").as_bool();
    force_laser_connect_ = get_parameter("force_laser_connect").as_bool();
    laser_range_min_m_ = get_parameter("laser_range_min_m").as_double();
    laser_range_max_m_ = get_parameter("laser_range_max_m").as_double();

    publish_sonar_ = get_parameter("publish_sonar").as_bool();
    sonar_field_of_view_rad_ = get_parameter("sonar_field_of_view_rad").as_double();
    sonar_min_range_m_ = get_parameter("sonar_min_range_m").as_double();
    sonar_max_range_m_ = get_parameter("sonar_max_range_m").as_double();
    sonar_frame_prefix_ = get_parameter("sonar_frame_prefix").as_string();

    if (host_last_octet < 1 || host_last_octet > 254) {
      throw std::runtime_error("host_last_octet must be between 1 and 254");
    }
    if (publish_rate_hz_ <= 0.0) {
      throw std::runtime_error("publish_rate_hz must be positive");
    }
  }

  void connectRobot()
  {
    Aria::init();

    aria_args_storage_.clear();
    aria_args_storage_.push_back("pioneer_aria_ros2_slam_bridge");
    aria_args_storage_.push_back("-remoteHost");
    aria_args_storage_.push_back(remote_host_);
    aria_args_storage_.push_back("-remotePort");
    aria_args_storage_.push_back(std::to_string(remote_port_));

    if (connect_laser_ && force_laser_connect_) {
      aria_args_storage_.push_back("-connectLaser");
    }

    aria_argv_.clear();
    for (auto & arg : aria_args_storage_) {
      aria_argv_.push_back(arg.data());
    }
    aria_argc_ = static_cast<int>(aria_argv_.size());

    parser_ = std::make_unique<ArArgumentParser>(&aria_argc_, aria_argv_.data());
    parser_->loadDefaultArguments();

    robot_connector_ = std::make_unique<ArRobotConnector>(parser_.get(), &robot_);
    laser_connector_ = std::make_unique<ArLaserConnector>(parser_.get(), &robot_, robot_connector_.get());

    if (!robot_connector_->connectRobot()) {
      std::ostringstream msg;
      msg << "Could not connect to Pioneer at " << remote_host_ << ":" << remote_port_;
      throw std::runtime_error(msg.str());
    }

    if (!Aria::parseArgs() || !parser_->checkHelpAndWarnUnparsed()) {
      throw std::runtime_error("Invalid ARIA arguments");
    }

    robot_.runAsync(true);

    // Sent before anything reads the heading, so no packet arrives with the gyro
    // still mixed in.
    if (disable_gyro_) {
      robot_.lock();
      robot_.comInt(ArCommands::GYRO, 0);
      robot_.unlock();
      RCLCPP_WARN(
        get_logger(),
        "Gyro DISABLED by request. Heading now comes from the wheel encoders only, "
        "which on a skid-steer platform is less accurate while turning. A power "
        "cycle of the base restores it.");
    }

    if (std::abs(odometry_scale_ - 1.0) > 1e-9 || std::abs(rotation_scale_ - 1.0) > 1e-9) {
      RCLCPP_INFO(
        get_logger(), "Odometry scaled: translation %.5f, rotation %.5f.",
        odometry_scale_, rotation_scale_);

      // Only when rotation_scale would actually change the heading. The outer
      // condition also fires for a translation-only scale, which every robot
      // has from its wheel diameter, and that warned CIC about a correction it
      // does not carry while making LABROVIS's real warning look like noise.

      if (!disable_gyro_ && std::abs(rotation_scale_ - 1.0) > 1e-9) {
        RCLCPP_WARN(
          get_logger(),
          "rotation_scale assumes the heading comes from the wheels. The gyro is "
          "enabled, so it does not. Set disable_gyro to true or the heading will "
          "be scaled wrongly.");
      }
    }

    robot_.enableMotors();
    robot_.clearDirectMotion();
    robot_.setAbsoluteMaxTransVel(max_linear_mps_ * 1000.0);
    robot_.setAbsoluteMaxRotVel(radToDeg(max_angular_radps_));

    if (connect_laser_) {
      if (laser_connector_->connectLasers()) {
        RCLCPP_INFO(get_logger(), "ARIA laser connection succeeded.");
      } else {
        RCLCPP_WARN(
          get_logger(),
          "ARIA could not connect to the configured laser. /scan will stay empty unless a laser appears.");
      }
    }
  }

  void cmdVelCallback(geometry_msgs::msg::Twist::ConstSharedPtr msg)
  {
    const double linear_mps = clamp(msg->linear.x, -max_linear_mps_, max_linear_mps_);
    const double angular_radps = clamp(msg->angular.z, -max_angular_radps_, max_angular_radps_);

    // Inverse of the scale: the robot is asked for the figure that, once its own
    // wheel assumption is applied, comes out as the velocity that was requested.
    robot_.lock();
    robot_.setVel(linear_mps * 1000.0 / odometry_scale_);
    robot_.setRotVel(radToDeg(angular_radps) / scaleForRotation(angular_radps));
    robot_.unlock();

    last_commanded_linear_mps_ = linear_mps;
    last_commanded_angular_radps_ = angular_radps;
    last_cmd_vel_time_ = now();
  }

  double scaleForRotation(double angular_radps) const
  {
    if (!rotation_asymmetric_) {
      return rotation_scale_;
    }

    if (std::abs(angular_radps) < rotation_gate_radps_) {
      return 0.5 * (rotation_scale_cw_ + rotation_scale_ccw_);
    }

    return (angular_radps >= 0.0) ? rotation_scale_ccw_ : rotation_scale_cw_;
  }

  double correctedYaw(double raw_yaw_rad, double raw_angular_radps)
  {
    if (!rotation_asymmetric_) {
      return raw_yaw_rad * rotation_scale_;
    }

    // Integrated rather than multiplied, because the factor depends on which way
    // the robot is turning at this instant and the total angle has no direction.

    if (!have_previous_raw_yaw_) {
      have_previous_raw_yaw_ = true;
      previous_raw_yaw_rad_ = raw_yaw_rad;
      integrated_yaw_rad_ = raw_yaw_rad * scaleForRotation(raw_angular_radps);
      return integrated_yaw_rad_;
    }

    const double delta = normalizeAngle(raw_yaw_rad - previous_raw_yaw_rad_);
    previous_raw_yaw_rad_ = raw_yaw_rad;

    integrated_yaw_rad_ += delta * scaleForRotation(raw_angular_radps);

    return integrated_yaw_rad_;
  }

  void watchdog()
  {
    if ((now() - last_cmd_vel_time_).seconds() <= cmd_vel_timeout_s_) {
      return;
    }

    robot_.lock();
    robot_.setVel(0.0);
    robot_.setRotVel(0.0);
    robot_.unlock();

    last_commanded_linear_mps_ = 0.0;
    last_commanded_angular_radps_ = 0.0;
  }

  void publishRobotState()
  {
    const auto stamp = now();

    robot_.lock();
    const double raw_x_m = robot_.getX() / 1000.0 * odometry_scale_;
    const double raw_y_m = robot_.getY() / 1000.0 * odometry_scale_;
    const double raw_angular_radps = degToRad(robot_.getRotVel());
    const double raw_yaw_rad = correctedYaw(degToRad(robot_.getTh()), raw_angular_radps);
    const double linear_mps = robot_.getVel() / 1000.0 * odometry_scale_;
    const double angular_radps = raw_angular_radps * scaleForRotation(raw_angular_radps);
    const int sonar_count = robot_.getNumSonar();
    robot_.unlock();

    const auto odom_pose = computeStableOdometry(raw_x_m, raw_y_m, raw_yaw_rad, linear_mps, angular_radps);
    const double x_m = odom_pose.x_m;
    const double y_m = odom_pose.y_m;
    const double yaw_rad = odom_pose.yaw_rad;

    publishOdometry(stamp, x_m, y_m, yaw_rad, linear_mps, angular_radps);

    if (publish_tf_) {
      publishOdomTransform(stamp, x_m, y_m, yaw_rad);
    }

    if (connect_laser_) {
      publishLaserScan(stamp);
    }

    if (publish_sonar_) {
      publishSonar(stamp, sonar_count);
    }
  }

  struct OdomPose
  {
    double x_m;
    double y_m;
    double yaw_rad;
  };

  OdomPose computeStableOdometry(
    double raw_x_m,
    double raw_y_m,
    double raw_yaw_rad,
    double linear_mps,
    double angular_radps)
  {
    if (!odom_origin_initialized_) {
      origin_x_m_ = reset_odom_on_start_ ? raw_x_m : 0.0;
      origin_y_m_ = reset_odom_on_start_ ? raw_y_m : 0.0;
      origin_yaw_rad_ = reset_odom_on_start_ ? raw_yaw_rad : 0.0;
      last_raw_x_m_ = raw_x_m;
      last_raw_y_m_ = raw_y_m;
      last_odom_x_m_ = raw_x_m - origin_x_m_;
      last_odom_y_m_ = raw_y_m - origin_y_m_;
      last_odom_yaw_rad_ = normalizeAngle(raw_yaw_rad - origin_yaw_rad_);
      odom_origin_initialized_ = true;

      RCLCPP_INFO(
        get_logger(),
        "Odometry origin initialized at x=%.3f m, y=%.3f m, yaw=%.3f rad.",
        origin_x_m_,
        origin_y_m_,
        origin_yaw_rad_);
    }

    const double dx = raw_x_m - origin_x_m_;
    const double dy = raw_y_m - origin_y_m_;
    const double origin_cos = std::cos(origin_yaw_rad_);
    const double origin_sin = std::sin(origin_yaw_rad_);

    OdomPose pose;
    pose.x_m = origin_cos * dx + origin_sin * dy;
    pose.y_m = -origin_sin * dx + origin_cos * dy;
    pose.yaw_rad = normalizeAngle(raw_yaw_rad - origin_yaw_rad_);

    const bool command_is_stopped =
      std::abs(last_commanded_linear_mps_) <= stationary_linear_epsilon_mps_ &&
      std::abs(last_commanded_angular_radps_) <= stationary_angular_epsilon_radps_;
    const bool reported_is_stopped =
      std::abs(linear_mps) <= stationary_linear_epsilon_mps_ &&
      std::abs(angular_radps) <= stationary_angular_epsilon_radps_;
    const bool raw_position_is_stable =
      std::hypot(raw_x_m - last_raw_x_m_, raw_y_m - last_raw_y_m_) <= stationary_position_epsilon_m_;

    if (
      stabilize_stationary_heading_ &&
      command_is_stopped &&
      reported_is_stopped &&
      raw_position_is_stable)
    {
      pose.yaw_rad = last_odom_yaw_rad_;
    }

    last_raw_x_m_ = raw_x_m;
    last_raw_y_m_ = raw_y_m;
    last_odom_x_m_ = pose.x_m;
    last_odom_y_m_ = pose.y_m;
    last_odom_yaw_rad_ = pose.yaw_rad;

    return pose;
  }

  void publishOdometry(
    const rclcpp::Time & stamp,
    double x_m,
    double y_m,
    double yaw_rad,
    double linear_mps,
    double angular_radps)
  {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = odom_frame_id_;
    odom.child_frame_id = base_frame_id_;

    odom.pose.pose.position.x = x_m;
    odom.pose.pose.position.y = y_m;
    odom.pose.pose.position.z = 0.0;
    odom.pose.pose.orientation = yawToQuaternion(yaw_rad);

    odom.twist.twist.linear.x = linear_mps;
    odom.twist.twist.angular.z = angular_radps;

    odom_pub_->publish(odom);
  }

  void publishOdomTransform(
    const rclcpp::Time & stamp,
    double x_m,
    double y_m,
    double yaw_rad)
  {
    geometry_msgs::msg::TransformStamped transform;
    transform.header.stamp = stamp;
    transform.header.frame_id = odom_frame_id_;
    transform.child_frame_id = base_frame_id_;
    transform.transform.translation.x = x_m;
    transform.transform.translation.y = y_m;
    transform.transform.translation.z = 0.0;
    transform.transform.rotation = yawToQuaternion(yaw_rad);
    tf_broadcaster_->sendTransform(transform);
  }

  void publishLaserScan(const rclcpp::Time & stamp)
  {
    if (!scan_pub_) {
      return;
    }

    ArLaser * laser = nullptr;

    robot_.lock();
    std::map<int, ArLaser *> * lasers = robot_.getLaserMap();
    for (const auto & entry : *lasers) {
      if (entry.second != nullptr && entry.second->isConnected()) {
        laser = entry.second;
        break;
      }
    }
    robot_.unlock();

    if (laser == nullptr) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        5000,
        "No connected ARIA laser found. /scan is not being published. Check ARIA laser params or run with connect_laser:=false if using another ROS2 LiDAR driver.");
      return;
    }

    laser->lockDevice();
    const auto * raw_readings = laser->getRawReadings();
    if (raw_readings == nullptr || raw_readings->empty()) {
      laser->unlockDevice();
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        5000,
        "ARIA laser is connected but has no raw readings yet. Waiting for LiDAR data before publishing /scan.");
      return;
    }

    double min_angle = std::numeric_limits<double>::infinity();
    double max_angle = -std::numeric_limits<double>::infinity();
    double max_range_m = std::min(laser_range_max_m_, laser->getMaxRange() / 1000.0);

    for (const auto * reading : *raw_readings) {
      if (reading == nullptr || reading->getIgnoreThisReading()) {
        continue;
      }
      const double angle = degToRad(reading->getSensorTh());
      min_angle = std::min(min_angle, angle);
      max_angle = std::max(max_angle, angle);
    }

    if (!std::isfinite(min_angle) || !std::isfinite(max_angle) || min_angle >= max_angle) {
      laser->unlockDevice();
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        5000,
        "ARIA laser readings have invalid angles. /scan was not published.");
      return;
    }

    const std::size_t sample_count = raw_readings->size();
    const double angle_increment =
      sample_count > 1 ? (max_angle - min_angle) / static_cast<double>(sample_count - 1) : 0.0;

    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = stamp;
    scan.header.frame_id = scan_frame_id_;
    scan.angle_min = min_angle;
    scan.angle_max = max_angle;
    scan.angle_increment = angle_increment;
    scan.time_increment = 0.0;
    scan.scan_time = 1.0 / publish_rate_hz_;
    scan.range_min = laser_range_min_m_;
    scan.range_max = max_range_m;
    scan.ranges.assign(sample_count, std::numeric_limits<float>::infinity());
    scan.intensities.assign(sample_count, 0.0f);

    std::size_t valid_ranges = 0;
    for (const auto * reading : *raw_readings) {
      if (reading == nullptr || reading->getIgnoreThisReading()) {
        continue;
      }

      const double angle = degToRad(reading->getSensorTh());
      const int index = static_cast<int>(std::llround((angle - min_angle) / angle_increment));
      if (index < 0 || index >= static_cast<int>(scan.ranges.size())) {
        continue;
      }

      const double range_m = reading->getRange() / 1000.0;
      if (range_m >= scan.range_min && range_m <= scan.range_max) {
        scan.ranges[static_cast<std::size_t>(index)] = static_cast<float>(range_m);
        scan.intensities[static_cast<std::size_t>(index)] = static_cast<float>(reading->getExtraInt());
        ++valid_ranges;
      }
    }

    laser->unlockDevice();

    if (valid_ranges == 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        5000,
        "Published /scan would contain zero valid ranges. Check LiDAR range limits and ARIA laser data.");
    } else {
      RCLCPP_INFO_ONCE(
        get_logger(),
        "Publishing /scan from ARIA laser '%s' with %zu beams (%zu valid ranges).",
        laser->getName(),
        sample_count,
        valid_ranges);
    }

    scan_pub_->publish(scan);
  }

  void publishSonar(const rclcpp::Time & stamp, int sonar_count)
  {
    if (sonar_count <= 0) {
      return;
    }

    ensureSonarPublishers(sonar_count);

    robot_.lock();
    for (int i = 0; i < sonar_count; ++i) {
      const int range_mm = robot_.getSonarRange(i);

      sensor_msgs::msg::Range range;
      range.header.stamp = stamp;
      range.header.frame_id = sonar_frame_prefix_ + "sonar_" + std::to_string(i);
      range.radiation_type = sensor_msgs::msg::Range::ULTRASOUND;
      range.field_of_view = static_cast<float>(sonar_field_of_view_rad_);
      range.min_range = static_cast<float>(sonar_min_range_m_);
      range.max_range = static_cast<float>(sonar_max_range_m_);
      range.range = static_cast<float>(range_mm / 1000.0);

      sonar_pubs_[static_cast<std::size_t>(i)]->publish(range);
    }
    robot_.unlock();
  }

  void ensureSonarPublishers(int sonar_count)
  {
    while (sonar_pubs_.size() < static_cast<std::size_t>(sonar_count)) {
      const auto index = sonar_pubs_.size();
      // Relative, so the node's namespace applies. Written absolute, all
      // three robots published their rings onto the same /sonar_i and the
      // readings of one arrived as the readings of another.
      const std::string topic = "sonar_" + std::to_string(index);
      sonar_pubs_.push_back(create_publisher<sensor_msgs::msg::Range>(topic, 10));
    }
  }

  std::string remote_host_;
  int remote_port_{8101};
  std::string cmd_vel_topic_;
  std::string odom_topic_;
  std::string scan_topic_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  std::string scan_frame_id_;

  double publish_rate_hz_{20.0};
  double cmd_vel_timeout_s_{0.5};
  double max_linear_mps_{0.30};
  double max_angular_radps_{1.05};
  bool publish_tf_{true};
  bool reset_odom_on_start_{true};
  bool stabilize_stationary_heading_{true};
  bool disable_gyro_{false};
  double odometry_scale_{1.0};
  double rotation_scale_{1.0};
  double rotation_scale_cw_{0.0};
  double rotation_scale_ccw_{0.0};
  double rotation_gate_radps_{0.02};
  bool rotation_asymmetric_{false};
  bool have_previous_raw_yaw_{false};
  double previous_raw_yaw_rad_{0.0};
  double integrated_yaw_rad_{0.0};
  double stationary_linear_epsilon_mps_{0.01};
  double stationary_angular_epsilon_radps_{0.02};
  double stationary_position_epsilon_m_{0.003};
  bool connect_laser_{true};
  bool force_laser_connect_{true};
  double laser_range_min_m_{0.05};
  double laser_range_max_m_{30.0};
  bool publish_sonar_{true};
  double sonar_field_of_view_rad_{0.52};
  double sonar_min_range_m_{0.02};
  double sonar_max_range_m_{5.0};
  std::string sonar_frame_prefix_;

  ArRobot robot_;
  std::vector<std::string> aria_args_storage_;
  std::vector<char *> aria_argv_;
  int aria_argc_{0};
  std::unique_ptr<ArArgumentParser> parser_;
  std::unique_ptr<ArRobotConnector> robot_connector_;
  std::unique_ptr<ArLaserConnector> laser_connector_;

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;
  std::vector<rclcpp::Publisher<sensor_msgs::msg::Range>::SharedPtr> sonar_pubs_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_sub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr publish_timer_;
  rclcpp::TimerBase::SharedPtr watchdog_timer_;
  rclcpp::Time last_cmd_vel_time_;

  bool odom_origin_initialized_{false};
  double origin_x_m_{0.0};
  double origin_y_m_{0.0};
  double origin_yaw_rad_{0.0};
  double last_raw_x_m_{0.0};
  double last_raw_y_m_{0.0};
  double last_odom_x_m_{0.0};
  double last_odom_y_m_{0.0};
  double last_odom_yaw_rad_{0.0};
  double last_commanded_linear_mps_{0.0};
  double last_commanded_angular_radps_{0.0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<PioneerAriaRos2SlamBridge>();
    rclcpp::spin(node);
  } catch (const std::exception & ex) {
    RCLCPP_FATAL(rclcpp::get_logger("pioneer_aria_ros2_slam_bridge"), "%s", ex.what());
  }

  rclcpp::shutdown();
  Aria::exit(0);
  return 0;
}
