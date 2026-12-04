#ifndef APP_RTDETR_CAMERA_H
#define APP_RTDETR_CAMERA_H

#include <stdint.h>

#define RTDETR_DISP_W       800
#define RTDETR_DISP_H       480
#define RTDETR_CAM_W        256
#define RTDETR_CAM_H        256
#define RTDETR_NET_SIZE     256
#define RTDETR_MAX_DETS     8

typedef struct {
    int   class_id;
    float score;
    float cx_n;
    float cy_n;
    float w_n;
    float h_n;
    float centroid_x;
    float centroid_y;
    float grasp_angle_deg;
    float grip_width_m;
    float depth_m;
    float depth_sigma_m;
    float x_base_m;
    float y_base_m;
    float z_base_m;
} rtdetr_det3d_t;

void App_RTDETR_Camera_Init(void);
void App_RTDETR_Camera_Run(void);

#endif /* APP_RTDETR_CAMERA_H */
