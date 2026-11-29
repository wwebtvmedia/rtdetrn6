#include "conveyor_tracker.h"
#include <math.h>
#include <string.h>

static float clampf_c(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static float vec3_dist(const float a[3], const float b[3]) {
    float dx = a[0] - b[0];
    float dy = a[1] - b[1];
    float dz = a[2] - b[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

static float belt_abscissa(const ConveyorConfig_t *cfg, const float p[3]) {
    return (p[0] - cfg->belt_origin[0]) * cfg->belt_dir[0]
         + (p[1] - cfg->belt_origin[1]) * cfg->belt_dir[1]
         + (p[2] - cfg->belt_origin[2]) * cfg->belt_dir[2];
}

static float trapezoidal_time(float dist_m, float vmax, float amax) {
    if (dist_m <= 0.0f) return 0.0f;
    if (vmax < 1e-3f) vmax = 1e-3f;
    if (amax < 1e-3f) amax = 1e-3f;
    float d_ramp = (vmax * vmax) / amax;
    if (dist_m <= d_ramp) {
        return 2.0f * sqrtf(dist_m / amax);
    }
    return (dist_m / vmax) + (vmax / amax);
}

static float smooth_angle_180f(float prev_deg, float cur_deg, float alpha) {
    const float d2r = 0.0174532925f;
    float a1 = prev_deg * 2.0f * d2r;
    float a2 = cur_deg * 2.0f * d2r;
    float sx = (1.0f - alpha) * cosf(a1) + alpha * cosf(a2);
    float sy = (1.0f - alpha) * sinf(a1) + alpha * sinf(a2);
    return 0.5f * atan2f(sy, sx) / d2r;
}

void conveyor_config_default(ConveyorConfig_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->belt_origin[0]      = 0.45f;
    cfg->belt_origin[1]      = -0.35f;
    cfg->belt_origin[2]      = 0.04f;
    cfg->belt_dir[0]         = 0.0f;
    cfg->belt_dir[1]         = 1.0f;
    cfg->belt_dir[2]         = 0.0f;
    cfg->nominal_speed_m_s   = 0.14f;
    cfg->encoder_speed_m_s   = 0.0f;
    cfg->use_encoder         = false;
    cfg->pick_window_s_min   = 0.10f;
    cfg->pick_window_s_max   = 0.65f;
    cfg->pipeline_latency_s  = 0.035f;
    cfg->arm_vmax_m_s        = 0.65f;
    cfg->arm_amax_m_s2       = 1.80f;
    cfg->grasp_margin_s      = 0.14f;
    cfg->approach_z_offset_m = 0.08f;
    cfg->max_missed_frames   = 4;
}

void conveyor_tracker_init(ConveyorTracker_t *tr, const ConveyorConfig_t *cfg) {
    memset(tr, 0, sizeof(*tr));
    if (cfg) {
        tr->cfg = *cfg;
    } else {
        conveyor_config_default(&tr->cfg);
    }
    /* Normalize belt_dir */
    float n = sqrtf(tr->cfg.belt_dir[0] * tr->cfg.belt_dir[0]
                  + tr->cfg.belt_dir[1] * tr->cfg.belt_dir[1]
                  + tr->cfg.belt_dir[2] * tr->cfg.belt_dir[2]);
    if (n > 1e-6f) {
        tr->cfg.belt_dir[0] /= n;
        tr->cfg.belt_dir[1] /= n;
        tr->cfg.belt_dir[2] /= n;
    } else {
        tr->cfg.belt_dir[0] = 0.0f;
        tr->cfg.belt_dir[1] = 1.0f;
        tr->cfg.belt_dir[2] = 0.0f;
    }
    tr->next_track_id = 1;
}

void conveyor_tracker_set_encoder_speed(ConveyorTracker_t *tr, float speed_m_s, bool enable) {
    tr->cfg.encoder_speed_m_s = speed_m_s;
    tr->cfg.use_encoder = enable;
}

void conveyor_tracker_update(
    ConveyorTracker_t *tr,
    const ConveyorObs_t *obs,
    int num_obs,
    float t_capture_s
) {
    const ConveyorConfig_t *cfg = &tr->cfg;
    bool obs_used[32];
    if (num_obs > 32) num_obs = 32;
    memset(obs_used, 0, sizeof(obs_used));

    /* 1. Predict all active tracks to t_capture_s */
    for (int i = 0; i < CONVEYOR_MAX_TRACKS; ++i) {
        ConveyorTrack_t *tk = &tr->tracks[i];
        if (!tk->active) continue;
        float dt = t_capture_s - tk->last_cap_time_s;
        if (dt < 0.0f) dt = 0.0f;
        float v = cfg->use_encoder ? cfg->encoder_speed_m_s : tk->belt_speed_m_s;
        tk->pos_base_m[0] += cfg->belt_dir[0] * v * dt;
        tk->pos_base_m[1] += cfg->belt_dir[1] * v * dt;
        tk->pos_base_m[2] += cfg->belt_dir[2] * v * dt;
        tk->pos_var = clampf_c(tk->pos_var + (0.04f * dt) * (0.04f * dt) + 1e-4f, 5e-4f, 0.25f);
        tk->speed_var = clampf_c(tk->speed_var + (0.02f * dt) * (0.02f * dt), 5e-4f, 0.25f);
        tk->missed++;
    }

    /* 2. Greedy nearest-neighbor 3D gated Kalman update */
    for (int i = 0; i < CONVEYOR_MAX_TRACKS; ++i) {
        ConveyorTrack_t *tk = &tr->tracks[i];
        if (!tk->active) continue;
        int best_j = -1;
        float best_d = 0.18f;
        for (int j = 0; j < num_obs; ++j) {
            if (obs_used[j] || obs[j].class_id != tk->class_id) continue;
            float d = vec3_dist(obs[j].xyz_base_m, tk->pos_base_m);
            if (d < best_d) {
                best_d = d;
                best_j = j;
            }
        }
        if (best_j < 0) continue;

        obs_used[best_j] = true;
        const ConveyorObs_t *ob = &obs[best_j];
        float dt = t_capture_s - tk->last_cap_time_s;
        if (dt < 1e-3f) dt = 1e-3f;

        float innov[3] = {
            ob->xyz_base_m[0] - tk->pos_base_m[0],
            ob->xyz_base_m[1] - tk->pos_base_m[1],
            ob->xyz_base_m[2] - tk->pos_base_m[2]
        };
        const float r_meas = 0.004f;
        float k_pos = tk->pos_var / (tk->pos_var + r_meas);
        tk->pos_base_m[0] += k_pos * innov[0];
        tk->pos_base_m[1] += k_pos * innov[1];
        tk->pos_base_m[2] += k_pos * innov[2];
        tk->pos_var = clampf_c((1.0f - k_pos) * tk->pos_var, 5e-4f, 0.25f);

        if (cfg->use_encoder) {
            tk->belt_speed_m_s = cfg->encoder_speed_m_s;
            tk->speed_var = 1e-4f;
        } else if (dt >= 0.015f) {
            float along = innov[0] * cfg->belt_dir[0]
                        + innov[1] * cfg->belt_dir[1]
                        + innov[2] * cfg->belt_dir[2];
            float v_innov = along / dt;
            float k_vel = tk->speed_var / (tk->speed_var + (r_meas / (dt * dt)));
            k_vel = clampf_c(k_vel, 0.05f, 0.45f);
            tk->belt_speed_m_s = clampf_c(tk->belt_speed_m_s + k_vel * v_innov, 0.0f, 1.5f);
            tk->speed_var = clampf_c((1.0f - k_vel) * tk->speed_var, 5e-4f, 0.25f);
        }

        tk->score = 0.55f * tk->score + 0.45f * ob->score;
        tk->grasp_angle_deg = smooth_angle_180f(tk->grasp_angle_deg, ob->grasp_angle_deg, 0.35f);
        tk->grip_width_m = 0.65f * tk->grip_width_m + 0.35f * ob->grip_width_m;
        tk->last_cap_time_s = t_capture_s;
        tk->hits++;
        tk->missed = 0;
    }

    /* 3. Spawn new tracks for unmatched observations */
    for (int j = 0; j < num_obs; ++j) {
        if (obs_used[j]) continue;
        for (int i = 0; i < CONVEYOR_MAX_TRACKS; ++i) {
            if (tr->tracks[i].active) continue;
            ConveyorTrack_t *tk = &tr->tracks[i];
            memset(tk, 0, sizeof(*tk));
            tk->active          = true;
            tk->track_id        = tr->next_track_id++;
            tk->class_id        = obs[j].class_id;
            tk->score           = obs[j].score;
            tk->pos_base_m[0]   = obs[j].xyz_base_m[0];
            tk->pos_base_m[1]   = obs[j].xyz_base_m[1];
            tk->pos_base_m[2]   = obs[j].xyz_base_m[2];
            tk->belt_speed_m_s  = cfg->use_encoder ? cfg->encoder_speed_m_s : cfg->nominal_speed_m_s;
            tk->pos_var         = 0.01f;
            tk->speed_var       = 0.04f;
            tk->grasp_angle_deg = obs[j].grasp_angle_deg;
            tk->grip_width_m    = obs[j].grip_width_m;
            tk->last_cap_time_s = t_capture_s;
            tk->hits            = 1;
            tk->missed          = 0;
            break;
        }
    }

    /* 4. Prune lost or downstream-exited tracks */
    for (int i = 0; i < CONVEYOR_MAX_TRACKS; ++i) {
        ConveyorTrack_t *tk = &tr->tracks[i];
        if (!tk->active) continue;
        if (tk->missed > cfg->max_missed_frames ||
            belt_abscissa(cfg, tk->pos_base_m) > cfg->pick_window_s_max + 0.25f) {
            tk->active = false;
        }
    }
}

bool conveyor_tracker_plan_intercept(
    const ConveyorTracker_t *tr,
    const float arm_ee_pos_m[3],
    float t_now_s,
    ConveyorPlan_t *out_plan
) {
    memset(out_plan, 0, sizeof(*out_plan));
    const ConveyorConfig_t *cfg = &tr->cfg;

    /* Pick most downstream reachable track (FIFO picking order) */
    int best_idx = -1;
    float best_s = -1e9f;
    ConveyorPlan_t best_plan;
    memset(&best_plan, 0, sizeof(best_plan));

    for (int i = 0; i < CONVEYOR_MAX_TRACKS; ++i) {
        const ConveyorTrack_t *tk = &tr->tracks[i];
        if (!tk->active) continue;

        float v_belt = cfg->use_encoder ? cfg->encoder_speed_m_s : tk->belt_speed_m_s;
        float v_vec[3] = {
            cfg->belt_dir[0] * v_belt,
            cfg->belt_dir[1] * v_belt,
            cfg->belt_dir[2] * v_belt
        };

        float dt_lat = (t_now_s - tk->last_cap_time_s);
        if (dt_lat < 0.0f) dt_lat = 0.0f;
        dt_lat += cfg->pipeline_latency_s;

        float p_now[3] = {
            tk->pos_base_m[0] + v_vec[0] * dt_lat,
            tk->pos_base_m[1] + v_vec[1] * dt_lat,
            tk->pos_base_m[2] + v_vec[2] * dt_lat
        };

        /* 8-iteration fixed-point dynamic intercept solver */
        float t_star = trapezoidal_time(vec3_dist(p_now, arm_ee_pos_m), cfg->arm_vmax_m_s, cfg->arm_amax_m_s2)
                     + cfg->grasp_margin_s;
        float p_pred[3] = { p_now[0], p_now[1], p_now[2] };
        for (int it = 0; it < 8; ++it) {
            p_pred[0] = p_now[0] + v_vec[0] * t_star;
            p_pred[1] = p_now[1] + v_vec[1] * t_star;
            p_pred[2] = p_now[2] + v_vec[2] * t_star;
            float t_arm = trapezoidal_time(vec3_dist(p_pred, arm_ee_pos_m), cfg->arm_vmax_m_s, cfg->arm_amax_m_s2);
            t_star = 0.5f * t_star + 0.5f * (t_arm + cfg->grasp_margin_s);
        }

        float s_pred = belt_abscissa(cfg, p_pred);
        ConveyorState_t st;
        if (s_pred > cfg->pick_window_s_max) {
            st = CONVEYOR_STATE_MISSED;
        } else if (s_pred < cfg->pick_window_s_min) {
            st = CONVEYOR_STATE_PRE_PICK_WAIT;
            float shift = cfg->pick_window_s_min - s_pred;
            p_pred[0] += cfg->belt_dir[0] * shift;
            p_pred[1] += cfg->belt_dir[1] * shift;
            p_pred[2] += cfg->belt_dir[2] * shift;
            s_pred = cfg->pick_window_s_min;
        } else {
            float dxn = p_now[0] - arm_ee_pos_m[0];
            float dyn = p_now[1] - arm_ee_pos_m[1];
            float dxp = p_pred[0] - arm_ee_pos_m[0];
            float dyp = p_pred[1] - arm_ee_pos_m[1];
            float xy_now = sqrtf(dxn * dxn + dyn * dyn);
            float xy_pred = sqrtf(dxp * dxp + dyp * dyp);
            if ((xy_now < 0.055f || xy_pred < 0.035f) &&
                arm_ee_pos_m[2] <= (p_now[2] + cfg->approach_z_offset_m + 0.04f)) {
                st = CONVEYOR_STATE_SYNC_GRASP;
            } else {
                st = CONVEYOR_STATE_INTERCEPT;
            }
        }

        if (st == CONVEYOR_STATE_MISSED) continue;
        if (s_pred > best_s) {
            best_s = s_pred;
            best_idx = i;
            best_plan.valid           = true;
            best_plan.track_id        = tk->track_id;
            best_plan.class_id        = tk->class_id;
            best_plan.state           = st;
            best_plan.belt_speed_m_s  = v_belt;
            best_plan.t_intercept_s   = t_star;
            best_plan.belt_abscissa_m = s_pred;
            best_plan.grasp_angle_deg = tk->grasp_angle_deg;
            best_plan.grip_width_m    = tk->grip_width_m;
            for (int k = 0; k < 3; ++k) {
                best_plan.p_now_m[k]        = p_now[k];
                best_plan.p_intercept_m[k]  = p_pred[k];
                best_plan.p_approach_m[k]   = p_pred[k] + ((k == 2) ? cfg->approach_z_offset_m : 0.0f);
                best_plan.v_belt_vec_m_s[k] = v_vec[k];
            }
        }
    }

    if (best_idx >= 0) {
        *out_plan = best_plan;
        return true;
    }
    return false;
}
