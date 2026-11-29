#ifndef CONVEYOR_TRACKER_H
#define CONVEYOR_TRACKER_H

/**
 * conveyor_tracker.h — Optional Conveyor Belt 3D Kalman Tracker & Dynamic Intercept Planner
 *                      for STM32N6570-DK Cortex-M55 (zero malloc, < 2 KB SRAM, < 15 us/frame).
 *
 * Enable at compile time via:
 *   make APP_MODE=rtdetr ENABLE_CONVEYOR=1 ...
 * or include and call `conveyor_tracker_init()` at runtime.
 */

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CONVEYOR_MAX_TRACKS 8

typedef enum {
    CONVEYOR_STATE_NONE = 0,
    CONVEYOR_STATE_PRE_PICK_WAIT = 1, /* Object still upstream of reachable window */
    CONVEYOR_STATE_INTERCEPT = 2,     /* Arm moving toward future intercept point p* */
    CONVEYOR_STATE_SYNC_GRASP = 3,    /* v_ee == v_belt synchronized descent & close */
    CONVEYOR_STATE_MISSED = 4         /* Object passed downstream limit */
} ConveyorState_t;

typedef struct {
    float belt_origin[3];        /* Belt reference point in robot base frame (m) */
    float belt_dir[3];           /* Unit vector along belt motion in robot base frame */
    float nominal_speed_m_s;     /* Prior / fallback belt speed (m/s) */
    float encoder_speed_m_s;     /* Used when use_encoder == true */
    bool  use_encoder;
    float pick_window_s_min;     /* Upstream reachable abscissa along belt (m) */
    float pick_window_s_max;     /* Downstream reachable abscissa along belt (m) */
    float pipeline_latency_s;    /* Camera capture + NPU + bus latency (s) */
    float arm_vmax_m_s;          /* Max end-effector Cartesian speed (m/s) */
    float arm_amax_m_s2;         /* Max end-effector Cartesian acceleration (m/s^2) */
    float grasp_margin_s;        /* Final descent + gripper closure time (s) */
    float approach_z_offset_m;   /* Hover height above object during intercept (m) */
    uint8_t max_missed_frames;
} ConveyorConfig_t;

typedef struct {
    int   class_id;
    float score;
    float xyz_base_m[3];
    float grasp_angle_deg;
    float grip_width_m;
} ConveyorObs_t;

typedef struct {
    bool     active;
    uint16_t track_id;
    int      class_id;
    float    score;
    float    pos_base_m[3];
    float    belt_speed_m_s;
    float    pos_var;
    float    speed_var;
    float    grasp_angle_deg;
    float    grip_width_m;
    float    last_cap_time_s;
    uint16_t hits;
    uint8_t  missed;
} ConveyorTrack_t;

typedef struct {
    bool            valid;
    uint16_t        track_id;
    int             class_id;
    ConveyorState_t state;
    float           p_now_m[3];
    float           p_intercept_m[3];
    float           p_approach_m[3];
    float           v_belt_vec_m_s[3];
    float           belt_speed_m_s;
    float           t_intercept_s;
    float           belt_abscissa_m;
    float           grasp_angle_deg;
    float           grip_width_m;
} ConveyorPlan_t;

typedef struct {
    ConveyorConfig_t cfg;
    ConveyorTrack_t  tracks[CONVEYOR_MAX_TRACKS];
    uint16_t         next_track_id;
} ConveyorTracker_t;

void conveyor_config_default(ConveyorConfig_t *cfg);
void conveyor_tracker_init(ConveyorTracker_t *tr, const ConveyorConfig_t *cfg);
void conveyor_tracker_set_encoder_speed(ConveyorTracker_t *tr, float speed_m_s, bool enable);

/* Feed new robot-frame detections captured at timestamp `t_capture_s` (seconds). */
void conveyor_tracker_update(
    ConveyorTracker_t *tr,
    const ConveyorObs_t *obs,
    int num_obs,
    float t_capture_s
);

/* Compute the optimal future intercept point p* and time t* for current end-effector position. */
bool conveyor_tracker_plan_intercept(
    const ConveyorTracker_t *tr,
    const float arm_ee_pos_m[3],
    float t_now_s,
    ConveyorPlan_t *out_plan
);

#ifdef __cplusplus
}
#endif

#endif /* CONVEYOR_TRACKER_H */
