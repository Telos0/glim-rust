/* The C interface of glim-rust. Generated from crates/ffi/src/lib.rs, do not edit.
 *
 * - Functions that return int32_t return GLIM_OK or another code of the list below. Negative ones are errors, and
 *   glim_last_error() has a message for them.
 * - Pointers must be valid for the call. Null is an error, unless it says otherwise.
 * - Calls with the same handle must not overlap. The work is done in threads of the library, which never call back.
 */

#ifndef GLIM_H
#define GLIM_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define GLIM_OK 0

/*
 The IMU sample or scan was not used: it is older than the one before, or the odometry is behind.
 */
#define GLIM_DROPPED 1

/*
 There is no new result, or no such parameter.
 */
#define GLIM_NOTHING 2

/*
 A null pointer, text that is not UTF-8, or a buffer that is too small.
 */
#define GLIM_ERROR_ARGUMENT -1

/*
 The configuration can not be read, or selects something that is not available.
 */
#define GLIM_ERROR_CONFIG -2

/*
 The point cloud can not be read. The next one may be better.
 */
#define GLIM_ERROR_MESSAGE -3

/*
 The processing has ended because of an error. `glim_save` still saves the map made so far.
 */
#define GLIM_ERROR_STOPPED -4

/*
 There is no map, or it can not be written.
 */
#define GLIM_ERROR_SAVE -5

/*
 A bug in glim-rust, or a configuration parameter of a wrong type. `glim_save` can still work.
 */
#define GLIM_ERROR_PANIC -6

/*
 `GlimReport::subject`: a part of the way, some seconds long. It is compared with the map, to correct the drift.
 */
#define GLIM_REPORT_SUBMAP 0

/*
 `GlimReport::subject`: a call of `glim_relocalize`
 */
#define GLIM_REPORT_CLICK 1

/*
 `GlimReport::subject`: an attempt of the automatic start
 */
#define GLIM_REPORT_START 2

/*
 `GlimReport::decision`: there is a new pose in the map. All other decisions change nothing.
 */
#define GLIM_DECISION_ACCEPTED 0

/*
 Submap: nobody knows yet where to look for it.
 */
#define GLIM_DECISION_NOT_LOCATED 1

/*
 Nothing in the map fits, or for a click, nothing around it.
 */
#define GLIM_DECISION_NO_CANDIDATE 2

/*
 The best place does not fit well enough.
 */
#define GLIM_DECISION_LOW_OVERLAP 3

/*
 Submap: it fits, but too far from where the robot has to be.
 */
#define GLIM_DECISION_PULL_TOO_FAR 4

/*
 Submap: it is older than the last one.
 */
#define GLIM_DECISION_OLD 5

/*
 Click: the odometry has no pose yet. It may still initialize, or there is no data.
 */
#define GLIM_DECISION_NO_ODOMETRY 6

/*
 Click: there was another one before the search began. That one gets a report, too.
 */
#define GLIM_DECISION_REPLACED 7

/*
 Click or start: there are too few points, or no floor in them.
 */
#define GLIM_DECISION_NO_POINTS 8

/*
 Click: the mapping did not come near it, or not on the given floor.
 */
#define GLIM_DECISION_OUTSIDE_MAP 9

/*
 Start: not possible in this map, because its floor is not flat, for example.
 */
#define GLIM_DECISION_UNSUITABLE_MAP 10

/*
 Click: it fits almost equally well at different heights, so the height of the floor has to be given. Start: another
 place fits almost as well.
 */
#define GLIM_DECISION_AMBIGUOUS 11

/*
 Start: the search took too long, or there was a click.
 */
#define GLIM_DECISION_STOPPED 12

/*
 `GlimReport::state`: there is no pose in the map yet.
 */
#define GLIM_STATE_NOT_LOCATED 0

/*
 The last submap was found in the map.
 */
#define GLIM_STATE_TRACKING 1

/*
 The last submap was not found. The pose comes from the odometry since then, which is good for a while.
 */
#define GLIM_STATE_DEAD_RECKONING 2

/*
 The same for a long way. The pose is probably wrong, or the robot is outside of the map. It needs a click.
 */
#define GLIM_STATE_LOST 3

/*
 A running SLAM, or a localization in a finished map.
 */
typedef struct GlimHandle GlimHandle;

/*
 When to search the robot in the whole map. That is only possible if the map has a single, flat floor.
 */
typedef struct GlimAutomaticStart {
  /*
   From one attempt to the next, in seconds of the scans. At least 1
   */
  double interval;
  /*
   At least 1
   */
  uint32_t max_attempts;
} GlimAutomaticStart;

/*
 Describes one value of each point, for example `x`.
 */
typedef struct GlimPointField {
  const char *name;
  /*
   In bytes, from the start of the point
   */
  uint32_t offset;
  /*
   2: uint8, 4: uint16, 6: uint32, 7: float32, 8: float64
   */
  uint8_t datatype;
  /*
   Number of values
   */
  uint32_t count;
} GlimPointField;

/*
 A point cloud that belongs to the caller: `height * width` points of `point_step` bytes each, without gaps. The
 library needs the fields x, y and z. It also looks for the time of the points (t, time, time_stamp or timestamp)
 and for the intensity (`intensity_field` in `config_sensors.json`).
 */
typedef struct GlimPointCloudView {
  int32_t stamp_sec;
  uint32_t stamp_nanosec;
  uint32_t height;
  uint32_t width;
  const struct GlimPointField *fields;
  size_t num_fields;
  bool is_bigendian;
  uint32_t point_step;
  uint32_t row_step;
  const uint8_t *data;
  /*
   In bytes
   */
  size_t data_size;
} GlimPointCloudView;

/*
 Transforms points of the child frame into the parent frame.
 */
typedef struct GlimPose {
  double position[3];
  /*
   Quaternion x, y, z, w
   */
  double orientation[4];
} GlimPose;

/*
 Where the odometry sees the robot, at the beginning of a scan.
 */
typedef struct GlimOdometry {
  /*
   In seconds
   */
  double stamp;
  /*
   The pose of the IMU in the odometry frame. It is continuous, but drifts.
   */
  struct GlimPose t_odom_imu;
  /*
   The velocity of the IMU, in the odometry frame
   */
  double v_odom_imu[3];
  /*
   The angular velocity of the IMU in its own frame, without the bias, in rad/s
   */
  double angular_velocity[3];
  /*
   The pose of the LiDAR in the IMU frame, from the configuration. It never changes.
   */
  struct GlimPose t_imu_lidar;
} GlimOdometry;

/*
 The points of a scan, after the preprocessing and without the motion of the sensor.
 */
typedef struct GlimScan {
  /*
   In seconds, the same as in the `GlimOdometry` of the scan
   */
  double stamp;
  size_t num_points;
} GlimScan;

/*
 The state of the map.
 */
typedef struct GlimMap {
  /*
   Corrects the drift of the odometry. The identity until there is a map. Always the identity in a localization,
   see `glim_t_map_odom`.
   */
  struct GlimPose t_map_odom;
  size_t num_submaps;
  /*
   In all submaps together
   */
  size_t num_points;
} GlimMap;

/*
 What a localization has made of a submap, a click or an attempt of the automatic start.
 */
typedef struct GlimReport {
  /*
   The latest scan of the odometry, in seconds. NaN if there was none
   */
  double stamp;
  /*
   `GLIM_REPORT_...`
   */
  int32_t subject;
  /*
   `GLIM_DECISION_...`
   */
  int32_t decision;
  /*
   `GLIM_STATE_...`, after the decision
   */
  int32_t state;
  /*
   The submap of the map that it was compared with, -1 if there is none
   */
  int32_t target;
  /*
   The fraction of the points that fit to the map, 0 to 1. NaN if nothing was compared
   */
  double overlap;
  /*
   How far the pose has moved, from the prediction or from the click, in m. NaN if nothing was compared.
   The height counts, too, which is often 0 in a click
   */
  double pull;
  /*
   Way and time since the last submap that was found, in m and s. NaN except in the states dead reckoning and lost
   */
  double distance;
  double time;
  /*
   Whether `t_map_odom` is known
   */
  bool has_t_map_odom;
  /*
   The identity if it is not known
   */
  struct GlimPose t_map_odom;
  /*
   How long it took, in seconds
   */
  double duration;
} GlimReport;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

/*
 Starts the SLAM with a directory of GLIM configuration files. Writes a handle for the other functions to
 `handle`, or null if there is an error.
 */
int32_t glim_create(const char *config_dir,
                    struct GlimHandle **handle);

/*
 Like `glim_create`, but finds and follows the robot in a finished map instead of making one. `map_dir` is the directory
 of a map, from `glim_save` or from GLIM. The robot is found with `glim_relocalize`, or with the automatic start if
 `automatic_start` is not null.

 All other functions work as in a SLAM, with these differences:
 - `glim_poll_odometry` has the poses in the odometry frame. The pose in the map is `glim_t_map_odom` times `t_odom_imu`.
 - `glim_poll_map` gives the map once, to draw it.
 - There is nothing to save, so `glim_save` returns `GLIM_ERROR_SAVE`.
 */
int32_t glim_create_localization(const char *config_dir,
                                 const char *map_dir,
                                 const struct GlimAutomaticStart *automatic_start,
                                 struct GlimHandle **handle);

/*
 Frees the handle, which may be null. Without `glim_save` before it the map is lost. Waits until the messages
 that were already inserted are processed.
 */
void glim_destroy(struct GlimHandle *handle);

/*
 Writes a parameter of the configuration to `buffer`, as text with a zero at the end. `path` is the file, the module
 and the name, for example `config_odometry/odometry_estimation/so_name`. The names of nested groups follow the
 same way. `GLIM_NOTHING` if the parameter does not exist.
 */
int32_t glim_parameter(const struct GlimHandle *handle,
                       const char *path,
                       char *buffer,
                       size_t buffer_size);

/*
 Inserts an IMU sample. `stamp` is in seconds, `acceleration` in m/s² or g, `angular_velocity` in rad/s. The
 last two have 3 elements. Never waits for the processing.
 */
int32_t glim_insert_imu(struct GlimHandle *handle,
                        double stamp,
                        const double *acceleration,
                        const double *angular_velocity);

/*
 Inserts a scan. Preprocesses it, but never waits for the processing after that. If the odometry is behind, the
 scan is dropped and counted, see `glim_num_dropped_scans`. The data is only read during the call.
 */
int32_t glim_insert_points(struct GlimHandle *handle,
                           const struct GlimPointCloudView *points);

/*
 How many scans were dropped, because the odometry was behind. 0 if the handle is null.
 */
uint64_t glim_num_dropped_scans(const struct GlimHandle *handle);

/*
 Takes the oldest pose of the odometry that was not taken yet. There is one for each scan after the
 initialization. `GLIM_NOTHING` if there is none, or after `glim_save`.
 */
int32_t glim_poll_odometry(struct GlimHandle *handle, struct GlimOdometry *odometry);

/*
 Tells if there is a newer scan than at the last call. Scans in between are lost. `GLIM_NOTHING` if there is none, or
 after `glim_save`.
 */
int32_t glim_poll_scan(struct GlimHandle *handle,
                       struct GlimScan *scan);

/*
 Writes x, y, z of the points in the IMU frame at the stamp of the scan, as of the last `glim_poll_scan`. `xyz`
 needs space for 3 * `num_points` floats, which `capacity` has to confirm.
 */
int32_t glim_scan_points(const struct GlimHandle *handle,
                         float *xyz,
                         size_t capacity);

/*
 Tells if the global mapping has changed the map since the last call, by a new submap or an optimization.
 `GLIM_NOTHING` if it has not, or after `glim_save`.
 */
int32_t glim_poll_map(struct GlimHandle *handle,
                      struct GlimMap *map);

/*
 Writes the poses of the submap origins in the map frame, as of the last `glim_poll_map`. `poses` needs space
 for `num_submaps`, which `capacity` has to confirm.
 */
int32_t glim_submap_poses(const struct GlimHandle *handle,
                          struct GlimPose *poses,
                          size_t capacity);

/*
 Writes x, y, z of all points in the map frame, as of the last `glim_poll_map`. `xyz` needs space for
 3 * `num_points` floats, which `capacity` has to confirm.
 */
int32_t glim_map_points(const struct GlimHandle *handle,
                        float *xyz,
                        size_t capacity);

/*
 Only for a localization. Searches the robot around a guess, such as a click of the user. The result comes later, as a
 report. There is one for every click.

 `t_map_lidar` is the pose of the LiDAR in the map. It may be off by 2 m and 45 degrees. Roll, pitch and the height do
 not matter. `floor_height` is the height of the floor in the map there, in m. It is only needed if several storeys look
 the same (`GLIM_DECISION_AMBIGUOUS`), and may be null.

 `GLIM_ERROR_ARGUMENT` if a number is not finite, or the quaternion is zero.
 */
int32_t glim_relocalize(struct GlimHandle *handle,
                        const struct GlimPose *t_map_lidar,
                        const double *floor_height);

/*
 Only for a localization: its newest correction. `t_map_odom` times the newest `t_odom_imu` is where the robot is.
 `GLIM_NOTHING` as long as it was not found, or after `glim_save`.
 */
int32_t glim_t_map_odom(const struct GlimHandle *handle,
                        struct GlimPose *t_map_odom);

/*
 Only for a localization. Takes the oldest report that was not taken yet. `GLIM_NOTHING` if there is none, or after
 `glim_save`. `GLIM_ERROR_STOPPED` if the processing has ended because of an error, also if no more data comes in.
 */
int32_t glim_poll_report(struct GlimHandle *handle,
                         struct GlimReport *report);

/*
 Writes the last report of `glim_poll_report` in words to `buffer`, one line with a zero at the end. 256 bytes are enough.
 */
int32_t glim_report_text(const struct GlimHandle *handle,
                         char *buffer,
                         size_t buffer_size);

/*
 Processes what was inserted so far, improves the map a last time and writes it to a directory. This can take
 long. Afterwards no more data can be inserted, but the function can be called again, for example with another
 directory.

 `GLIM_ERROR_STOPPED` means that the processing has failed at some point. The map up to there is written in this
 case too.
 */
int32_t glim_save(struct GlimHandle *handle,
                  const char *map_dir);

/*
 The message for the last negative return value in this thread. Valid until the next one.
 */
const char *glim_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* GLIM_H */
