package com.rtdetrn6.depthcam

import android.graphics.Color

/**
 * Exact 20 robot-graspable COCO classes matching `training/rtdetr_n6/dataset.py`
 * (`ROBOT_ARM_COCO_CAT_IDS`) and `stm32n6_app/App/robot_calib.h`.
 */
object RobotClassLabels {
    val NAMES: Array<String> = arrayOf(
        "bottle",
        "wine glass",
        "cup",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "orange",
        "sports ball",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "book",
        "clock",
        "vase",
        "scissors",
        "toothbrush"
    )

    val COLORS: IntArray = intArrayOf(
        Color.rgb(0, 229, 255),   // bottle
        Color.rgb(255, 64, 129),  // wine glass
        Color.rgb(0, 230, 118),   // cup
        Color.rgb(255, 215, 64),  // fork
        Color.rgb(255, 110, 64),  // knife
        Color.rgb(179, 136, 255), // spoon
        Color.rgb(105, 240, 174), // bowl
        Color.rgb(255, 238, 88),  // banana
        Color.rgb(255, 82, 82),   // apple
        Color.rgb(255, 171, 64),  // orange
        Color.rgb(128, 216, 255), // chair
        Color.rgb(118, 255, 3),   // potted plant
        Color.rgb(64, 196, 255),  // laptop
        Color.rgb(234, 128, 252), // mouse
        Color.rgb(255, 128, 171), // remote
        Color.rgb(130, 177, 255), // keyboard
        Color.rgb(24, 255, 255),  // cell phone
        Color.rgb(255, 209, 128), // book
        Color.rgb(167, 255, 235), // clock
        Color.rgb(255, 158, 128)  // scissors
    )

    fun nameOf(classId: Int): String =
        if (classId in NAMES.indices) NAMES[classId] else "obj_$classId"

    fun colorOf(classId: Int): Int =
        COLORS[classId.mod(COLORS.size)]
}

/** Single-frame raw neural prediction from RTDETRN6Depth INT8 QDQ ONNX. */
data class RawDetection(
    val classId: Int,
    val className: String,
    val score: Float,
    val cx: Float,          // normalized [0, 1]
    val cy: Float,
    val w: Float,
    val h: Float,
    val queryDepthM: Float, // per-query neural depth (m)
    val querySigmaM: Float, // predicted depth uncertainty (m)
    val maskDepthM: Float,  // dense depth median inside shape mask (m)
    val depthM: Float,      // combined single-frame metric depth (m)
    val xCamM: Float,
    val yCamM: Float,
    val zCamM: Float,
    val graspAngleDeg: Float,
    val gripWidthM: Float,
    val mask64: ByteArray?, // 64x64 binary mask (0 or 1)
    val maskW: Int = 64,
    val maskH: Int = 64
)

/** Temporally fused detection produced by multi-frame video fusion. */
data class FusedDetection(
    val trackId: Int,
    val classId: Int,
    val className: String,
    val score: Float,
    val cx: Float,
    val cy: Float,
    val w: Float,
    val h: Float,
    val depthM: Float,
    val rawDepthM: Float,
    val depthSigmaM: Float,
    val xCamM: Float,
    val yCamM: Float,
    val zCamM: Float,
    val graspAngleDeg: Float,
    val gripWidthM: Float,
    val fusedFrames: Int,
    val mask64: ByteArray?,
    val maskW: Int = 64,
    val maskH: Int = 64
)

data class FusionHudStats(
    val fps: Float = 0f,
    val inferMs: Float = 0f,
    val fusionEnabled: Boolean = true,
    val motionPct: Float = 0f,
    val avgDepthFusedFrames: Float = 1f,
    val activeTracks: Int = 0,
    val sourceLabel: String = "LIVE CAM",
    val modelName: String = "rtdetr_n6_depth_int8.onnx"
)
