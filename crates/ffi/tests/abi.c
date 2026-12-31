/* Uses the whole C interface. Run by tests/abi.rs: abi <config> <directory with a wrong type> <map> */
#define _POSIX_C_SOURCE 200809L

#include "glim.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(condition)                                                                  \
  do {                                                                                    \
    if (!(condition)) {                                                                   \
      printf("line %d: %s\nThe last error: %s\n", __LINE__, #condition, glim_last_error());   \
      exit(1);                                                                            \
    }                                                                                     \
  } while (0)

#define NUM_POINTS 2000

static const double GRAVITY[3] = {0.0, 0.0, 1.0}; /* in g, to be detected */
static const double ZERO[3] = {0.0, 0.0, 0.0};
static const GlimPointField FIELDS[3] = {{"x", 0, 7, 1}, {"y", 4, 7, 1}, {"z", 8, 7, 1}};

static const float ROOM[3] = {5.0f, 4.0f, 2.0f}; /* Half of its size in m */

/* Points on the walls, the floor and the ceiling */
static int32_t insert_scan(GlimHandle *glim, double stamp) {
  static float data[NUM_POINTS][3];
  for (int i = 0; i < NUM_POINTS; i++) {
    const int axis = i % 3;
    const float u = 2.0f * fmodf(0.618034f * i, 1.0f) - 1.0f;
    const float v = 2.0f * fmodf(0.754878f * i, 1.0f) - 1.0f;
    data[i][axis] = i % 2 ? ROOM[axis] : -ROOM[axis];
    data[i][(axis + 1) % 3] = u * ROOM[(axis + 1) % 3];
    data[i][(axis + 2) % 3] = v * ROOM[(axis + 2) % 3];
  }
  GlimPointCloudView points = {0};
  points.stamp_sec = (int32_t)stamp;
  points.stamp_nanosec = (uint32_t)((stamp - floor(stamp)) * 1e9);
  points.height = 1;
  points.width = NUM_POINTS;
  points.fields = FIELDS;
  points.num_fields = 3;
  points.point_step = 12;
  points.row_step = 12 * NUM_POINTS;
  points.data = (const uint8_t *)data;
  points.data_size = sizeof(data);
  return glim_insert_points(glim, &points);
}

static void check_points(const float *xyz, size_t num_points) {
  for (size_t i = 0; i < num_points; i++) {
    float distance = 1.0f;
    for (int axis = 0; axis < 3; axis++) {
      distance = fminf(distance, fabsf(fabsf(xyz[3 * i + axis]) - ROOM[axis]));
    }
    CHECK(distance < 0.1f);
  }
}

static void check_errors_of_create(const char *config, const char *wrong_type) {
  GlimHandle *glim = (GlimHandle *)1;
  CHECK(glim_create("/does/not/exist", &glim) == GLIM_ERROR_CONFIG);
  CHECK(glim == NULL);
  CHECK(strstr(glim_last_error(), "/does/not/exist") != NULL);
  CHECK(glim_create(NULL, &glim) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_create("\xff", &glim) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_create(config, NULL) == GLIM_ERROR_ARGUMENT);
  /* A Rust panic */
  CHECK(glim_create(wrong_type, &glim) == GLIM_ERROR_PANIC);
  CHECK(strstr(glim_last_error(), "acc_scale") != NULL);
  glim_destroy(NULL);
}

static void check_parameters(const GlimHandle *glim) {
  char text[32];
#define GET(path, size) glim_parameter(glim, path, text, size)
  CHECK(GET("config_odometry/odometry_estimation/so_name", 32) == GLIM_OK);
  CHECK(strcmp(text, "libodometry_estimation_cpu.so") == 0);
  CHECK(GET("config_odometry/odometry_estimation/so_name", 29) == GLIM_ERROR_ARGUMENT);
  CHECK(GET("config_ros/glim_ros/imu_qos/depth", 32) == GLIM_OK);
  CHECK(strcmp(text, "1000") == 0);
  CHECK(GET("config_ros/glim_ros/keep_raw_points", 32) == GLIM_OK);
  CHECK(strcmp(text, "false") == 0);
  CHECK(GET("config_ros/glim_ros/imu_qos/no_such_name", 32) == GLIM_NOTHING);
  CHECK(GET("config_ros/glim_ros/no_such_name", 32) == GLIM_NOTHING);
  CHECK(GET("config_ros/glim_ros", 32) == GLIM_ERROR_ARGUMENT);
  CHECK(GET("no_such_file/module/name", 32) == GLIM_ERROR_CONFIG);
}

/* Without IMU data every scan has to wait. */
static void check_dropping(const char *config) {
  GlimHandle *glim;
  CHECK(glim_create(config, &glim) == GLIM_OK);
  for (int i = 0; i < 10; i++) {
    CHECK(insert_scan(glim, 100.0 + 0.1 * i) == (i < 5 ? GLIM_OK : GLIM_DROPPED));
  }
  CHECK(glim_num_dropped_scans(glim) == 5);
  /* Older than the last one, which is not counted */
  CHECK(insert_scan(glim, 50.0) == GLIM_DROPPED);
  CHECK(glim_num_dropped_scans(glim) == 5);
  glim_destroy(glim);
}

/* 10 s of a sensor that does not move. With an error at the end if `fail` is set. */
static void check_run(const char *config, const char *map_dir, int fail) {
  GlimHandle *glim;
  CHECK(glim_create(config, &glim) == GLIM_OK);
  check_parameters(glim);

  GlimMap map;
  CHECK(glim_poll_map(glim, &map) == GLIM_NOTHING);
  int num_poses = 0;
  GlimOdometry odometry;
  for (int i = 0; i < 1000; i++) {
    const double stamp = 100.0 + 0.01 * i;
    CHECK(glim_insert_imu(glim, stamp, GRAVITY, ZERO) == GLIM_OK);
    CHECK(glim_insert_imu(glim, stamp - 1.0, GRAVITY, ZERO) == GLIM_DROPPED);
    if (i % 10 == 0) {
      /* Until the odometry has time for it, so that the result does not depend on the speed */
      while (insert_scan(glim, stamp) == GLIM_DROPPED) {
        const struct timespec pause = {0, 5000000};
        nanosleep(&pause, NULL);
      }
    }
    while (glim_poll_odometry(glim, &odometry) == GLIM_OK) {
      num_poses++;
      const double *q = odometry.t_odom_imu.orientation;
      CHECK(fabs(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1.0) < 1e-9);
      for (int axis = 0; axis < 3; axis++) {
        CHECK(fabs(odometry.t_odom_imu.position[axis]) < 0.05);
        /* The first match, at 103 s, moves the pose by up to some cm, which looks like a high velocity. */
        CHECK(odometry.stamp < 105.0 || fabs(odometry.v_odom_imu[axis]) < 0.1);
        CHECK(fabs(odometry.angular_velocity[axis]) < 0.01);
      }
      CHECK(odometry.stamp >= 100.0 && odometry.stamp <= stamp);
      CHECK(fabs(odometry.t_imu_lidar.position[0] - 0.006) < 1e-12);
    }
  }
  /* A scan that can not be read does no harm. */
  GlimPointCloudView empty = {0};
  empty.width = 1;
  empty.height = 1;
  CHECK(glim_insert_points(glim, &empty) == GLIM_ERROR_MESSAGE);
  CHECK(strstr(glim_last_error(), "without a field x") != NULL);
  CHECK(glim_insert_imu(glim, 110.0, GRAVITY, ZERO) == GLIM_OK);
  CHECK(glim_insert_imu(NULL, 110.0, GRAVITY, ZERO) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_insert_imu(glim, 110.0, NULL, ZERO) == GLIM_ERROR_ARGUMENT);

  static float scan_xyz[3 * NUM_POINTS];
  GlimScan scan;
  CHECK(glim_scan_points(glim, scan_xyz, 3 * NUM_POINTS) == GLIM_NOTHING);
  CHECK(glim_poll_scan(glim, &scan) == GLIM_OK);
  CHECK(glim_poll_scan(glim, &scan) == GLIM_NOTHING);
  CHECK(scan.stamp > 105.0 && scan.num_points > 500);
  CHECK(glim_scan_points(glim, scan_xyz, 3 * scan.num_points - 1) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_scan_points(glim, scan_xyz, 3 * scan.num_points) == GLIM_OK);
  check_points(scan_xyz, scan.num_points);

  if (fail) {
    const double broken[3] = {NAN, NAN, NAN};
    int32_t code = GLIM_OK;
    for (int i = 0; i < 100000 && code >= 0; i++) {
      const double stamp = 110.0 + 0.01 * i;
      code = glim_insert_imu(glim, stamp, broken, broken);
      if (i % 10 == 0 && code >= 0) {
        code = insert_scan(glim, stamp);
      }
    }
    CHECK(code == GLIM_ERROR_STOPPED);
    printf("the error: %s\n", glim_last_error());
    CHECK(glim_insert_imu(glim, 1e6, GRAVITY, ZERO) == GLIM_ERROR_STOPPED);
  }
  const int has_map = glim_poll_map(glim, &map) == GLIM_OK;
  printf("%d submaps while running\n", has_map ? (int)map.num_submaps : 0);
  if (has_map) {
    CHECK(map.num_submaps > 0 && map.num_points > 0);
    GlimPose *poses = malloc(map.num_submaps * sizeof(GlimPose));
    float *xyz = malloc(3 * map.num_points * sizeof(float));
    CHECK(glim_submap_poses(glim, poses, map.num_submaps) == GLIM_OK);
    CHECK(glim_submap_poses(glim, poses, map.num_submaps - 1) == GLIM_ERROR_ARGUMENT);
    CHECK(glim_map_points(glim, xyz, 3 * map.num_points) == GLIM_OK);
    CHECK(glim_map_points(glim, xyz, 3 * map.num_points - 1) == GLIM_ERROR_ARGUMENT);
    check_points(xyz, map.num_points);
    free(poses);
    free(xyz);
  }

  const int32_t saved = fail ? GLIM_ERROR_STOPPED : GLIM_OK;
  CHECK(glim_save(glim, "/proc/not/writable") == GLIM_ERROR_SAVE);
  CHECK(glim_save(glim, map_dir) == saved);
  CHECK(glim_save(glim, map_dir) == saved);
  CHECK(insert_scan(glim, 1e6) == GLIM_ERROR_STOPPED);
  CHECK(glim_poll_odometry(glim, &odometry) == GLIM_NOTHING);
  printf("%d poses, %d scans dropped\n", num_poses, (int)glim_num_dropped_scans(glim));
  CHECK(num_poses > 50);
  glim_destroy(glim);
}

static void check_empty(const char *config, const char *map_dir) {
  GlimHandle *glim;
  CHECK(glim_create(config, &glim) == GLIM_OK);
  CHECK(glim_save(glim, map_dir) == GLIM_ERROR_SAVE);
  CHECK(strstr(glim_last_error(), "there is no map") != NULL);
  glim_destroy(glim);
}

static void pause_ms(long ms) {
  const struct timespec pause = {ms / 1000, ms % 1000 * 1000000};
  nanosleep(&pause, NULL);
}

/* Waits at most 60 s. */
static GlimReport next_report(GlimHandle *glim) {
  GlimReport report;
  int32_t code = glim_poll_report(glim, &report);
  for (int i = 0; i < 12000 && code == GLIM_NOTHING; i++) {
    pause_ms(5);
    code = glim_poll_report(glim, &report);
  }
  CHECK(code == GLIM_OK);
  char text[256];
  CHECK(glim_report_text(glim, text, sizeof(text)) == GLIM_OK);
  CHECK(glim_report_text(glim, text, 5) == GLIM_ERROR_ARGUMENT);
  printf("report: %s\n", text);
  return report;
}

/* What becomes of the next click. The reports about submaps before it are skipped. */
static GlimReport next_click(GlimHandle *glim) {
  GlimReport report;
  do {
    report = next_report(glim);
  } while (report.subject != GLIM_REPORT_CLICK);
  return report;
}

/* In the map of `check_run`, which was made at the same place. With an error at the end if `fail` is set. */
static void check_localization(const char *config, const char *map_dir, int fail) {
  GlimHandle *glim = (GlimHandle *)1;
  CHECK(glim_create_localization(config, "/does/not/exist", NULL, &glim) == GLIM_ERROR_CONFIG);
  CHECK(glim == NULL);
  CHECK(strstr(glim_last_error(), "/does/not/exist") != NULL);
  glim = (GlimHandle *)1;
  CHECK(glim_create_localization(config, NULL, NULL, &glim) == GLIM_ERROR_ARGUMENT);
  CHECK(glim == NULL);
  const GlimAutomaticStart too_often = {0.5, 5};
  CHECK(glim_create_localization(config, map_dir, &too_often, &glim) == GLIM_ERROR_CONFIG);
  CHECK(glim_create_localization(config, map_dir, NULL, &glim) == GLIM_OK);

  /* The map comes once. */
  GlimMap map;
  CHECK(glim_poll_map(glim, &map) == GLIM_OK);
  CHECK(map.num_submaps > 0 && map.num_points > 0);
  float *xyz = malloc(3 * map.num_points * sizeof(float));
  CHECK(glim_map_points(glim, xyz, 3 * map.num_points) == GLIM_OK);
  check_points(xyz, map.num_points);
  free(xyz);
  CHECK(glim_poll_map(glim, &map) == GLIM_NOTHING);

  GlimReport report;
  GlimPose pose;
  char text[256];
  CHECK(glim_poll_report(glim, &report) == GLIM_NOTHING);
  CHECK(glim_report_text(glim, text, sizeof(text)) == GLIM_NOTHING);
  CHECK(glim_t_map_odom(glim, &pose) == GLIM_NOTHING);

  /* These are not clicks. */
  const GlimPose here = {{0.5, -0.3, 0.0}, {0.0, 0.0, 0.17, 0.98}};
  const GlimPose nowhere = {{NAN, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};
  const GlimPose no_rotation = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
  const double no_height = NAN;
  CHECK(glim_relocalize(glim, NULL, NULL) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_relocalize(glim, &nowhere, NULL) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_relocalize(glim, &no_rotation, NULL) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_relocalize(glim, &here, &no_height) == GLIM_ERROR_ARGUMENT);

  /* Before the first scan */
  CHECK(glim_relocalize(glim, &here, NULL) == GLIM_OK);
  report = next_report(glim);
  CHECK(report.subject == GLIM_REPORT_CLICK && report.decision == GLIM_DECISION_NO_ODOMETRY);
  CHECK(report.state == GLIM_STATE_NOT_LOCATED && report.target == -1);
  CHECK(isnan(report.stamp) && isnan(report.overlap) && isnan(report.pull) && isnan(report.distance));
  CHECK(!report.has_t_map_odom && report.t_map_odom.orientation[3] == 1.0);

  GlimOdometry odometry;
  int num_poses = 0;
  for (int i = 0; i < 1000; i++) {
    const double stamp = 200.0 + 0.01 * i;
    CHECK(glim_insert_imu(glim, stamp, GRAVITY, ZERO) == GLIM_OK);
    while (i % 10 == 0 && insert_scan(glim, stamp) == GLIM_DROPPED) {
      pause_ms(5);
    }
    while (glim_poll_odometry(glim, &odometry) == GLIM_OK) {
      num_poses++;
    }
  }
  CHECK(num_poses > 50);

  const GlimPose far = {{1000.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}};
  CHECK(glim_relocalize(glim, &far, NULL) == GLIM_OK);
  report = next_click(glim);
  CHECK(report.decision == GLIM_DECISION_OUTSIDE_MAP && report.state == GLIM_STATE_NOT_LOCATED);
  CHECK(glim_t_map_odom(glim, &pose) == GLIM_NOTHING);

  /* The refused click has used up the frames, so there have to be new ones. */
  for (int i = 1000; i < 1200; i++) {
    const double stamp = 200.0 + 0.01 * i;
    CHECK(glim_insert_imu(glim, stamp, GRAVITY, ZERO) == GLIM_OK);
    while (i % 10 == 0 && insert_scan(glim, stamp) == GLIM_DROPPED) {
      pause_ms(5);
    }
  }
  const double floor = -ROOM[2];
  CHECK(glim_relocalize(glim, &here, &floor) == GLIM_OK);
  report = next_click(glim);
  CHECK(report.decision == GLIM_DECISION_ACCEPTED && report.state == GLIM_STATE_TRACKING);
  CHECK(report.target >= 0 && report.overlap > 0.8 && report.overlap <= 1.0 && report.pull < 1.0);
  CHECK(report.stamp > 205.0 && report.duration > 0.0 && report.has_t_map_odom);
  CHECK(glim_t_map_odom(glim, &pose) == GLIM_OK);
  for (int axis = 0; axis < 3; axis++) {
    CHECK(fabs(pose.position[axis]) < 0.1 && fabs(pose.orientation[axis]) < 0.02);
    CHECK(pose.position[axis] == report.t_map_odom.position[axis]);
  }

  if (fail) {
    const double broken[3] = {NAN, NAN, NAN};
    int32_t code = GLIM_OK;
    for (int i = 0; i < 100000 && code >= 0; i++) {
      const double stamp = 212.0 + 0.01 * i;
      code = glim_insert_imu(glim, stamp, broken, broken);
      if (i % 10 == 0 && code >= 0) {
        code = insert_scan(glim, stamp);
      }
    }
    CHECK(code == GLIM_ERROR_STOPPED);
    CHECK(glim_relocalize(glim, &here, NULL) == GLIM_ERROR_STOPPED);
    do {
      code = glim_poll_report(glim, &report);
    } while (code == GLIM_OK);
    CHECK(code == GLIM_ERROR_STOPPED);
  } else {
    /* There is nothing to save. */
    CHECK(glim_save(glim, "/does/not/matter") == GLIM_ERROR_SAVE);
    CHECK(glim_poll_report(glim, &report) == GLIM_NOTHING);
    CHECK(glim_t_map_odom(glim, &pose) == GLIM_NOTHING);
    CHECK(glim_relocalize(glim, &here, NULL) == GLIM_ERROR_STOPPED);
  }
  glim_destroy(glim);

  /* A SLAM has no localization. */
  CHECK(glim_create(config, &glim) == GLIM_OK);
  CHECK(glim_relocalize(glim, &here, NULL) == GLIM_ERROR_ARGUMENT);
  CHECK(glim_t_map_odom(glim, &pose) == GLIM_NOTHING);
  CHECK(glim_poll_report(glim, &report) == GLIM_NOTHING);
  glim_destroy(glim);
}

int main(int argc, char **argv) {
  CHECK(argc == 6);
  check_errors_of_create(argv[1], argv[2]);
  check_dropping(argv[1]);
  check_empty(argv[1], argv[3]);
  check_run(argv[1], argv[4], 0);
  check_run(argv[1], argv[5], 1);
  check_localization(argv[1], argv[4], 0);
  check_localization(argv[1], argv[4], 1);
  return 0;
}
