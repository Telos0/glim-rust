// Derived from glim_ros2 (glim_rosnode.cpp, glim_ros.cpp, rviz_viewer.cpp, ros_qos.cpp), MIT License.
// Copyright (c) 2024 koide3

// The ROS2 node of glim-rust. It makes a map, or finds and follows the robot in a finished one. It passes the messages to
// the library behind glim.h and publishes the results. All work but the preprocessing of a scan is done in the threads
// of the library.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rmw/qos_string_conversions.h>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "glim.h"
#include "ros_compatibility.hpp"

using namespace std::chrono_literals;

static tf2::Transform to_tf2(const GlimPose& pose) {
  const double* q = pose.orientation;
  const double* p = pose.position;
  return tf2::Transform(tf2::Quaternion(q[0], q[1], q[2], q[3]), tf2::Vector3(p[0], p[1], p[2]));
}

static GlimPose to_glim(const tf2::Transform& pose) {
  const tf2::Vector3 p = pose.getOrigin();
  const tf2::Quaternion q = pose.getRotation();
  return {{p.x(), p.y(), p.z()}, {q.x(), q.y(), q.z(), q.w()}};
}

static geometry_msgs::msg::Transform to_transform(const tf2::Transform& pose) {
  geometry_msgs::msg::Transform out;
  out.translation.x = pose.getOrigin().x();
  out.translation.y = pose.getOrigin().y();
  out.translation.z = pose.getOrigin().z();
  const tf2::Quaternion rotation = pose.getRotation();
  out.rotation.x = rotation.x();
  out.rotation.y = rotation.y();
  out.rotation.z = rotation.z();
  out.rotation.w = rotation.w();
  return out;
}

static geometry_msgs::msg::Pose to_pose(const tf2::Transform& pose) {
  const auto transform = to_transform(pose);
  geometry_msgs::msg::Pose out;
  out.position.x = transform.translation.x;
  out.position.y = transform.translation.y;
  out.position.z = transform.translation.z;
  out.orientation = transform.rotation;
  return out;
}

static rclcpp::Time to_time(double seconds) {
  return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)), RCL_ROS_TIME);
}

class GlimNode : public rclcpp::Node {
public:
  // The name is that of the original, so that the topics have the same names.
  GlimNode() : Node("glim_ros") {
    const auto config_path = declare_parameter<std::string>("config_path", "");
    dump_path_ = declare_parameter<std::string>("dump_path", "/tmp/dump");
    map_path_ = declare_parameter<std::string>("map_path", "");
    if (config_path.empty()) {
      throw std::runtime_error("the parameter config_path is needed: a directory with the config.json of GLIM");
    }
    GlimHandle* glim = nullptr;
    if (!is_localization()) {
      if (glim_create(config_path.c_str(), &glim) != GLIM_OK) {
        throw std::runtime_error(glim_last_error());
      }
      t_map_odom_ = tf2::Transform::getIdentity();
    } else {
      const bool is_automatic = declare_parameter<bool>("auto_global_localization", false);
      GlimAutomaticStart start;
      start.interval = declare_parameter<double>("global_localization_retry_interval", 10.0);
      start.max_attempts = std::max<int64_t>(declare_parameter<int64_t>("global_localization_max_attempts", 5), 0);
      if (glim_create_localization(config_path.c_str(), map_path_.c_str(), is_automatic ? &start : nullptr, &glim) != GLIM_OK) {
        throw std::runtime_error(glim_last_error());
      }
    }
    glim_.reset(glim);

    imu_frame_ = parameter("imu_frame_id").value_or("");
    lidar_frame_ = parameter("lidar_frame_id").value_or("");
    base_frame_ = parameter("base_frame_id").value_or("");
    odom_frame_ = parameter("odom_frame_id").value_or("odom");
    map_frame_ = parameter("map_frame_id").value_or("map");
    publish_imu2lidar_ = parameter("publish_imu2lidar").value_or("true") == "true";
    tf_time_offset_ = std::stod(parameter("tf_time_offset").value_or("1e-6"));

    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    if (!base_frame_.empty()) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    }
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("~/odom", 10);
    pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("~/pose", 10);
    points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/points", 10);
    map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/map", rclcpp::QoS(1).reliable().transient_local());

    const auto imu_topic = parameter("imu_topic").value_or("/imu");
    const auto points_topic = parameter("points_topic").value_or("/points");
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, qos("imu_qos", 1000), [this](sensor_msgs::msg::Imu::ConstSharedPtr msg) { insert_imu(*msg); });
    points_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      points_topic, qos("points_qos", std::nullopt), [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { insert_points(*msg); });
    timer_ = create_wall_timer(5ms, [this] { publish_results(); });
    if (is_localization()) {
      open_localization();
    }
    RCLCPP_INFO(get_logger(), "IMU: %s, points: %s, map: %s", imu_topic.c_str(), points_topic.c_str(),
      (is_localization() ? map_path_ : dump_path_).c_str());
  }

  // Saves the map, if one was made. Also works after an error, with the map made so far. Returns false if anything went wrong.
  bool finish() {
    RCLCPP_INFO(get_logger(), "finishing%s, %lu scans were dropped, %lu gaps in the IMU data", is_localization() ? "" : " the map",
      static_cast<unsigned long>(glim_num_dropped_scans(glim_.get())), num_imu_gaps_);
    if (is_localization()) {
      return !has_failed_;
    }
    const int code = glim_save(glim_.get(), dump_path_.c_str());
    if (code != GLIM_OK) {
      RCLCPP_ERROR(get_logger(), "%s", glim_last_error());
    }
    const bool is_saved = code == GLIM_OK || code == GLIM_ERROR_STOPPED;
    if (is_saved) {
      RCLCPP_INFO(get_logger(), "saved the map to %s", dump_path_.c_str());
    }
    return code == GLIM_OK && !has_failed_;
  }

private:
  using DiagnosticStatus = diagnostic_msgs::msg::DiagnosticStatus;

  bool is_localization() const { return !map_path_.empty(); }

  void open_localization() {
    score_pub_ = create_publisher<std_msgs::msg::Float32>("~/loc_score", 10);
    result_pub_ = create_publisher<std_msgs::msg::Float32>("~/reloc_result", 10);
    state_pub_ = create_publisher<DiagnosticStatus>("~/loc_state", rclcpp::QoS(1).reliable().transient_local());
    publish_state(GLIM_STATE_NOT_LOCATED, 0.0, 0.0);

    initial_pose_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/initialpose", 10, [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr msg) { on_initial_pose(*msg); });
    // Only a position. The heading is that of the last /initialpose.
    relocalize_point_sub_ = create_subscription<geometry_msgs::msg::Point>("~/relocalize_point", 10, [this](geometry_msgs::msg::Point::ConstSharedPtr msg) {
      relocalize(tf2::Transform(clicked_rotation_, tf2::Vector3(msg->x, msg->y, msg->z)), std::nullopt);
    });
    clicked_point_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      "/clicked_point", 10, [this](geometry_msgs::msg::PointStamped::ConstSharedPtr msg) { on_clicked_point(*msg); });
    // The map was read before this service exists, so it only tells those who wait for the map.
    load_map_srv_ = create_service<std_srvs::srv::Trigger>(
      "~/load_map", [this](std_srvs::srv::Trigger::Request::ConstSharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
        response->success = true;
        response->message = "the map is loaded: " + map_path_;
      });
  }

  void on_initial_pose(const geometry_msgs::msg::PoseWithCovarianceStamped& msg) {
    if (msg.header.frame_id != map_frame_) {
      refuse_click("/initialpose is in the frame '" + msg.header.frame_id + "', not in '" + map_frame_ + "'");
      return;
    }
    const auto& p = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    clicked_rotation_ = tf2::Quaternion(q.x, q.y, q.z, q.w);
    // RViz always sends z = 0, and a variance of 0 for it. Whoever knows the height of the floor sets a variance.
    const bool has_height = msg.pose.covariance[14] > 0.0;
    relocalize(tf2::Transform(clicked_rotation_, tf2::Vector3(p.x, p.y, p.z)), has_height ? std::optional<double>(p.z) : std::nullopt);
  }

  // RViz can not give a height with /initialpose, but a point of the map, on the floor.
  void on_clicked_point(const geometry_msgs::msg::PointStamped& msg) {
    if (msg.header.frame_id != map_frame_) {
      RCLCPP_WARN(get_logger(), "ignore /clicked_point in the frame '%s', not in '%s'", msg.header.frame_id.c_str(), map_frame_.c_str());
      return;
    }
    clicked_floor_ = msg.point.z;
    RCLCPP_INFO(get_logger(), "the next click is on a floor at the height %.2f m", msg.point.z);
  }

  // `floor` is the height of the floor in the map. If it is not given, the one of the last /clicked_point counts, once.
  void relocalize(tf2::Transform t_map_base, std::optional<double> floor) {
    const auto clicked_floor = std::exchange(clicked_floor_, std::nullopt);
    floor = floor ? floor : clicked_floor;
    if (floor) {
      t_map_base.getOrigin().setZ(*floor);
    }
    if (!t_imu_lidar_) {
      refuse_click("the odometry has no pose yet, or there is no data");
      return;
    }
    tf2::Transform t_map_lidar = t_map_base;
    // Without a base frame, the click is the pose of the LiDAR.
    if (!base_frame_.empty()) {
      const auto t_imu_base = find_t_imu_base(rclcpp::Time(0, 0, RCL_ROS_TIME));
      if (!t_imu_base) {
        refuse_click("the transform from " + imu_frame_ + " to " + base_frame_ + " is not known");
        return;
      }
      t_map_lidar = t_map_base * t_imu_base->inverse() * *t_imu_lidar_;
    }
    const GlimPose guess = to_glim(t_map_lidar);
    const int code = glim_relocalize(glim_.get(), &guess, floor ? &*floor : nullptr);
    if (code == GLIM_ERROR_ARGUMENT) {
      refuse_click(glim_last_error());
    } else if (check(code) == GLIM_OK) {
      const tf2::Vector3& p = t_map_base.getOrigin();
      RCLCPP_INFO(get_logger(), "searching around the click at (%.2f, %.2f)", p.x(), p.y());
    }
  }

  // Somebody may wait for the answer.
  void refuse_click(const std::string& reason) {
    RCLCPP_WARN(get_logger(), "click: refused, %s", reason.c_str());
    publish_number(*result_pub_, -1.0);
  }

  static void publish_number(rclcpp::Publisher<std_msgs::msg::Float32>& publisher, double number) {
    std_msgs::msg::Float32 msg;
    msg.data = number;
    publisher.publish(msg);
  }

  void publish_report(const GlimReport& report) {
    char text[256];
    check(glim_report_text(glim_.get(), text, sizeof(text)));
    const bool is_accepted = report.decision == GLIM_DECISION_ACCEPTED;
    if (is_accepted || report.decision == GLIM_DECISION_NOT_LOCATED) {
      RCLCPP_INFO(get_logger(), "%s", text);
    } else {
      RCLCPP_WARN(get_logger(), "%s", text);
    }

    const bool is_submap = report.subject == GLIM_REPORT_SUBMAP;
    if (!std::isnan(report.overlap) && (is_submap || is_accepted)) {
      publish_number(*score_pub_, report.overlap);
    }
    // A click that was replaced gets no answer, because the message can not say which click it is about.
    if (!is_submap && report.decision != GLIM_DECISION_REPLACED) {
      publish_number(*result_pub_, is_accepted ? report.overlap : -1.0);
    }
    publish_state(report.state, report.distance, report.time);
  }

  // `distance` and `time` since the last submap that was found in the map
  void publish_state(int state, double distance, double time) {
    DiagnosticStatus msg;
    msg.name = "localization";
    if (state == GLIM_STATE_NOT_LOCATED) {
      msg.level = DiagnosticStatus::STALE;
      msg.message = "not located";
    } else if (state == GLIM_STATE_TRACKING) {
      msg.level = DiagnosticStatus::OK;
      msg.message = "tracking";
    } else {
      msg.level = state == GLIM_STATE_LOST ? DiagnosticStatus::ERROR : DiagnosticStatus::WARN;
      msg.message = state == GLIM_STATE_LOST ? "lost" : "dead reckoning";
      msg.values.resize(2);
      msg.values[0].key = "distance";
      msg.values[0].value = std::to_string(distance);
      msg.values[1].key = "time";
      msg.values[1].value = std::to_string(time);
    }
    state_pub_->publish(msg);
  }

  // A parameter in the module glim_ros of config_ros.json.
  std::optional<std::string> parameter(const std::string& name) const {
    char text[1024];
    const std::string path = "config_ros/glim_ros/" + name;
    const int code = glim_parameter(glim_.get(), path.c_str(), text, sizeof(text));
    if (code < 0) {
      throw std::runtime_error(path + ": " + glim_last_error());
    }
    return code == GLIM_OK ? std::optional<std::string>(text) : std::nullopt;
  }

  // `default_depth` counts only if there is no option for the topic at all, as in the original.
  rclcpp::QoS qos(const std::string& name, std::optional<size_t> default_depth) const {
    const auto profile_name = parameter(name + "/profile");
    const auto depth = parameter(name + "/depth");
    const auto durability = parameter(name + "/durability");
    const auto reliability = parameter(name + "/reliability");
    const auto history = parameter(name + "/history");

    rmw_qos_profile_t profile = rmw_qos_profile_sensor_data;
    if (!profile_name || *profile_name == "sensor_data") {
      // as above
    } else if (*profile_name == "default") {
      profile = rmw_qos_profile_default;
    } else if (*profile_name == "system_default") {
      profile = rmw_qos_profile_system_default;
    } else if (*profile_name == "services_default") {
      profile = rmw_qos_profile_services_default;
    } else if (*profile_name == "parameters") {
      profile = rmw_qos_profile_parameters;
    } else if (*profile_name == "parameter_events") {
      profile = rmw_qos_profile_parameter_events;
    } else {
      throw std::runtime_error(name + ": unknown profile " + *profile_name);
    }
    if (depth) {
      profile.depth = std::stoul(*depth);
    } else if (default_depth && !profile_name && !durability && !reliability && !history) {
      profile.depth = *default_depth;
    }
    if (durability) {
      profile.durability = rmw_qos_durability_policy_from_str(durability->c_str());
    }
    if (reliability) {
      profile.reliability = rmw_qos_reliability_policy_from_str(reliability->c_str());
    }
    if (history) {
      profile.history = rmw_qos_history_policy_from_str(history->c_str());
    }
    if (
      profile.durability == RMW_QOS_POLICY_DURABILITY_UNKNOWN ||    //
      profile.reliability == RMW_QOS_POLICY_RELIABILITY_UNKNOWN ||  //
      profile.history == RMW_QOS_POLICY_HISTORY_UNKNOWN) {
      throw std::runtime_error(name + ": unknown durability, reliability or history");
    }
    return rclcpp::QoS(rclcpp::QoSInitialization::from_rmw(profile), profile);
  }

  void insert_imu(const sensor_msgs::msg::Imu& msg) {
    if (imu_frame_.empty()) {
      imu_frame_ = msg.header.frame_id;
    }
    const auto& a = msg.linear_acceleration;
    const auto& w = msg.angular_velocity;
    const double acceleration[3] = {a.x, a.y, a.z};
    const double angular_velocity[3] = {w.x, w.y, w.z};
    const double stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9;
    if (check(glim_insert_imu(glim_.get(), stamp, acceleration, angular_velocity)) == GLIM_DROPPED) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "skip an IMU sample that is older than the last one (stamp=%.6f)", stamp);
    } else {
      check_imu_gap(stamp);
    }
  }

  // Lost samples are not an error for the odometry, but it gets less accurate. With best effort QoS nobody else notices.
  void check_imu_gap(double stamp) {
    const double interval = stamp - last_imu_stamp_.value_or(stamp);
    const bool is_first = !last_imu_stamp_;
    last_imu_stamp_ = stamp;
    if (is_first) {
      return;
    }
    // Stamps that the driver takes when a sample arrives can be some milliseconds off, hence at least 20 ms.
    if (num_imu_intervals_ == 100 && interval > std::max(2.5 * imu_period_, 0.02)) {
      num_imu_gaps_++;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
        "no IMU samples for %.0f ms before stamp=%.6f, normally there is one every %.1f ms (gaps so far: %lu). If the driver "
        "publishes reliably, set \"reliability\": \"reliable\" in imu_qos",
        interval * 1e3, stamp, imu_period_ * 1e3, num_imu_gaps_);
      return;
    }
    // The average of the last 100, roughly
    num_imu_intervals_ = std::min(num_imu_intervals_ + 1, 100);
    imu_period_ += (interval - imu_period_) / num_imu_intervals_;
  }

  void insert_points(const sensor_msgs::msg::PointCloud2& msg) {
    if (lidar_frame_.empty()) {
      lidar_frame_ = msg.header.frame_id;
    }
    std::vector<GlimPointField> fields;
    for (const auto& field : msg.fields) {
      fields.push_back({field.name.c_str(), field.offset, field.datatype, field.count});
    }
    GlimPointCloudView view;
    view.stamp_sec = msg.header.stamp.sec;
    view.stamp_nanosec = msg.header.stamp.nanosec;
    view.height = msg.height;
    view.width = msg.width;
    view.fields = fields.data();
    view.num_fields = fields.size();
    view.is_bigendian = msg.is_bigendian;
    view.point_step = msg.point_step;
    view.row_step = msg.row_step;
    view.data = msg.data.data();
    view.data_size = msg.data.size();

    const auto num_dropped = glim_num_dropped_scans(glim_.get());
    if (check(glim_insert_points(glim_.get(), &view)) == GLIM_DROPPED) {
      if (glim_num_dropped_scans(glim_.get()) > num_dropped) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
          "the odometry is behind or has no IMU data, %lu scans were dropped so far", static_cast<unsigned long>(num_dropped + 1));
      } else {
        RCLCPP_WARN(get_logger(), "skip a scan that is older than the last one");
      }
    }
  }

  // After an error that ends the processing, the node ends too. If it makes a map, it saves it in main.
  int check(int code) {
    if (code == GLIM_ERROR_MESSAGE) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "skip a scan: %s", glim_last_error());
    } else if (code < 0 && !has_failed_) {
      has_failed_ = true;
      RCLCPP_FATAL(get_logger(), "%s", glim_last_error());
      get_node_base_interface()->get_context()->shutdown("glim-rust has failed");
    }
    return code;
  }

  void publish_results() {
    GlimMap map;
    if (check(glim_poll_map(glim_.get(), &map)) == GLIM_OK) {
      // The one of a localization comes once.
      if (!is_localization()) {
        t_map_odom_ = to_tf2(map.t_map_odom);
      }
      new_map_points_ = map.num_points;
    }
    GlimReport report;
    while (is_localization() && check(glim_poll_report(glim_.get(), &report)) == GLIM_OK) {
      publish_report(report);
    }
    GlimOdometry odometry;
    while (check(glim_poll_odometry(glim_.get(), &odometry)) == GLIM_OK) {
      GlimPose t_map_odom;
      if (is_localization() && check(glim_t_map_odom(glim_.get(), &t_map_odom)) == GLIM_OK) {
        t_map_odom_ = to_tf2(t_map_odom);
      }
      publish_odometry(odometry);
    }
    GlimScan scan;
    if (points_pub_->get_subscription_count() && check(glim_poll_scan(glim_.get(), &scan)) == GLIM_OK) {
      if (auto msg = to_message(imu_frame_, to_time(scan.stamp), scan.num_points, glim_scan_points)) {
        points_pub_->publish(std::move(msg));
      }
    }
    // Not more often than every 10 seconds, as in the original. Sending 3 million points takes 0.4 seconds, in which
    // scans would have to wait, so another thread does it.
    const auto now = std::chrono::steady_clock::now();
    const bool is_sending = map_sending_.valid() && map_sending_.wait_for(0s) != std::future_status::ready;
    if (new_map_points_ && !is_sending && map_pub_->get_subscription_count() && (!last_map_time_ || now - *last_map_time_ > 10s)) {
      if (auto msg = to_message(map_frame_, this->now(), *new_map_points_, glim_map_points)) {
        map_sending_ = std::async(std::launch::async, [this, msg = std::move(msg)]() mutable { map_pub_->publish(std::move(msg)); });
      }
      new_map_points_.reset();
      last_map_time_ = now;
    }
  }

  void publish_odometry(const GlimOdometry& odometry) {
    // Without IMU messages (config_odometry_ct.json) the poses and the points are those of the LiDAR.
    if (imu_frame_.empty()) {
      imu_frame_ = lidar_frame_;
    }
    const tf2::Transform t_odom_imu = to_tf2(odometry.t_odom_imu);
    t_imu_lidar_ = to_tf2(odometry.t_imu_lidar);
    const auto stamp = to_time(odometry.stamp);
    publish_tf(odometry, t_odom_imu);

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = odom_frame_;
    odom.child_frame_id = imu_frame_;
    odom.pose.pose = to_pose(t_odom_imu);
    // The message wants the velocity in the child frame, and nav2 reads it like that. The original publishes it in the
    // odometry frame.
    const double* v = odometry.v_odom_imu;
    const tf2::Vector3 v_imu = t_odom_imu.getBasis().transpose() * tf2::Vector3(v[0], v[1], v[2]);
    odom.twist.twist.linear.x = v_imu.x();
    odom.twist.twist.linear.y = v_imu.y();
    odom.twist.twist.linear.z = v_imu.z();
    odom.twist.twist.angular.x = odometry.angular_velocity[0];
    odom.twist.twist.angular.y = odometry.angular_velocity[1];
    odom.twist.twist.angular.z = odometry.angular_velocity[2];
    odom_pub_->publish(odom);

    if (t_map_odom_) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header.stamp = stamp;
      pose.header.frame_id = map_frame_;
      pose.pose = to_pose(*t_map_odom_ * t_odom_imu);
      pose_pub_->publish(pose);
    }
  }

  // The pose of the base in the IMU frame. Only after the first pose of the odometry.
  std::optional<tf2::Transform> find_t_imu_base(const rclcpp::Time& stamp) {
    if (base_frame_.empty() || base_frame_ == imu_frame_) {
      return tf2::Transform::getIdentity();
    }
    // From the configuration, so that nobody else has to publish it.
    if (base_frame_ == lidar_frame_) {
      return t_imu_lidar_;
    }
    try {
      const auto found = tf_buffer_->lookupTransform(imu_frame_, base_frame_, stamp).transform;
      const auto& r = found.rotation;
      const auto& t = found.translation;
      return tf2::Transform(tf2::Quaternion(r.x, r.y, r.z, r.w), tf2::Vector3(t.x, t.y, t.z));
    } catch (const tf2::TransformException& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "no transform from %s to %s: %s", imu_frame_.c_str(), base_frame_.c_str(), e.what());
      return std::nullopt;
    }
  }

  // map -> odom -> base, and IMU -> LiDAR
  void publish_tf(const GlimOdometry& odometry, const tf2::Transform& t_odom_imu) {
    std::vector<geometry_msgs::msg::TransformStamped> transforms;
    const auto add = [&](const std::string& parent, const std::string& child, const tf2::Transform& pose) {
      geometry_msgs::msg::TransformStamped transform;
      transform.header.stamp = to_time(odometry.stamp + tf_time_offset_);
      transform.header.frame_id = parent;
      transform.child_frame_id = child;
      transform.transform = to_transform(pose);
      transforms.push_back(transform);
    };

    if (const auto t_imu_base = find_t_imu_base(to_time(odometry.stamp))) {
      add(odom_frame_, base_frame_.empty() ? imu_frame_ : base_frame_, t_odom_imu * *t_imu_base);
    }
    if (t_map_odom_) {
      add(map_frame_, odom_frame_, *t_map_odom_);
    }
    // The original publishes the inverse here (rviz_viewer.cpp:281), which contradicts its own LiDAR poses.
    // Some drivers use one frame for both sensors.
    if (publish_imu2lidar_ && imu_frame_ != lidar_frame_) {
      // A frame can not have two parents.
      if (base_frame_ == lidar_frame_) {
        add(lidar_frame_, imu_frame_, t_imu_lidar_->inverse());
      } else {
        add(imu_frame_, lidar_frame_, *t_imu_lidar_);
      }
    }
    tf_broadcaster_->sendTransform(transforms);
  }

  // Null if there is an error.
  std::unique_ptr<sensor_msgs::msg::PointCloud2> to_message(
    const std::string& frame, const rclcpp::Time& stamp, size_t num_points, int32_t (*copy_points)(const GlimHandle*, float*, size_t)) {
    auto out = std::make_unique<sensor_msgs::msg::PointCloud2>();
    auto& msg = *out;
    msg.header.stamp = stamp;
    msg.header.frame_id = frame;
    msg.height = 1;
    msg.width = num_points;
    msg.point_step = 3 * sizeof(float);
    msg.row_step = msg.point_step * msg.width;
    msg.is_dense = true;
    for (const char* name : {"x", "y", "z"}) {
      sensor_msgs::msg::PointField field;
      field.name = name;
      field.offset = msg.fields.size() * sizeof(float);
      field.datatype = sensor_msgs::msg::PointField::FLOAT32;
      field.count = 1;
      msg.fields.push_back(field);
    }
    msg.data.resize(msg.row_step);
    const int code = check(copy_points(glim_.get(), reinterpret_cast<float*>(msg.data.data()), 3 * num_points));
    return code == GLIM_OK ? std::move(out) : nullptr;
  }

  struct Destroy {
    void operator()(GlimHandle* glim) const { glim_destroy(glim); }
  };
  std::unique_ptr<GlimHandle, Destroy> glim_;
  bool has_failed_ = false;
  std::string dump_path_;
  // Empty if a map is made
  std::string map_path_;

  // The first three are taken from the messages if the configuration does not have them.
  std::string imu_frame_, lidar_frame_, base_frame_, odom_frame_, map_frame_;
  bool publish_imu2lidar_;
  double tf_time_offset_;

  std::optional<double> last_imu_stamp_;
  double imu_period_ = 0.0;
  int num_imu_intervals_ = 0;
  unsigned long num_imu_gaps_ = 0;

  // Not set as long as a localization has not found the robot
  std::optional<tf2::Transform> t_map_odom_;
  // From the configuration. Known with the first pose of the odometry
  std::optional<tf2::Transform> t_imu_lidar_;
  // Number of points of a map that was not published yet
  std::optional<size_t> new_map_points_;
  std::optional<std::chrono::steady_clock::time_point> last_map_time_;

  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub_, map_pub_;
  std::future<void> map_sending_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr points_sub_;
  rclcpp::TimerBase::SharedPtr timer_;

  // Only for a localization
  tf2::Quaternion clicked_rotation_ = tf2::Quaternion::getIdentity();
  // The height of the last /clicked_point, until the next click
  std::optional<double> clicked_floor_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr score_pub_, result_pub_;
  rclcpp::Publisher<DiagnosticStatus>::SharedPtr state_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initial_pose_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr relocalize_point_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr clicked_point_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr load_map_srv_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    const auto node = std::make_shared<GlimNode>();
    rclcpp::spin(node);
    // Only rclcpp::shutdown removes the signal handlers, and without them another Ctrl-C would end the program before
    // the map is saved. With `ros2 launch` there are always two: from the terminal and from launch.
    const bool is_ok = node->finish();
    rclcpp::shutdown();
    return is_ok ? 0 : 1;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("glim_ros"), "%s", e.what());
    return 1;
  }
}
