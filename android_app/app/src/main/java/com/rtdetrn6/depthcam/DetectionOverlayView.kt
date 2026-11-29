package com.rtdetrn6.depthcam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * DetectionOverlayView — Real-time HUD rendering:
 *   - Color-coded bounding boxes
 *   - Label name + confidence + temporally fused metric depth Z (m)
 *   - 3D camera coordinates (X, Y, Z) & PCA grasp angle / grip width
 *   - Translucent instance shape mask & red principal grasp axis
 *   - Corner Picture-in-Picture (PiP) Fused Metric Depth Heatmap
 */
class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var detections: List<FusedDetection> = emptyList()
    private var hudStats: FusionHudStats = FusionHudStats()
    private var depthPipBitmap: Bitmap? = null
    private val maskBitmap: Bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
    private val maskPixels = IntArray(64 * 64)

    var showDepthPip: Boolean = true
        set(value) { field = value; postInvalidate() }
    var showMasks: Boolean = true
        set(value) { field = value; postInvalidate() }

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = 36f
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
    }
    private val graspPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 64, 64)
        strokeWidth = 5f
        style = Paint.Style.STROKE
    }
    private val hudBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 13, 17, 23)
        style = Paint.Style.FILL
    }
    private val hudTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 229, 255)
        textSize = 30f
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val pipBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 229, 255)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    private val tmpRectF = RectF()
    private val tmpSrcRect = Rect(0, 0, 64, 64)
    private val tmpDstRect = Rect()

    fun updateResults(
        newDetections: List<FusedDetection>,
        fusedDepthM: FloatArray,
        depthW: Int,
        depthH: Int,
        maxDepthM: Float,
        stats: FusionHudStats
    ) {
        detections = newDetections
        hudStats = stats
        if (showDepthPip) {
            depthPipBitmap = buildDepthHeatmap(fusedDepthM, depthW, depthH, maxDepthM)
        }
        postInvalidate()
    }

    private fun buildDepthHeatmap(depthM: FloatArray, w: Int, h: Int, maxDepthM: Float): Bitmap {
        val bmp = depthPipBitmap?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val px = IntArray(w * h)
        for (i in 0 until w * h) {
            val norm = (depthM[i] / maxDepthM).coerceIn(0f, 1f)
            // Near = warm red/yellow, Far = deep blue
            val r = ((1f - norm * 1.35f).coerceIn(0f, 1f) * 255f).toInt()
            val g = ((1f - abs(norm - 0.5f) * 2f).coerceIn(0f, 1f) * 255f).toInt()
            val b = (norm * 255f).toInt()
            px[i] = Color.argb(235, r, g, b)
        }
        bmp.setPixels(px, 0, w, 0, 0, w, h)
        return bmp
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 1f || vh <= 1f) return

        // 1. Draw instance shape masks (if enabled)
        if (showMasks) {
            for (d in detections) {
                val m = d.mask64 ?: continue
                if (m.size != 64 * 64) continue
                val baseColor = RobotClassLabels.colorOf(d.classId)
                val fill = Color.argb(95, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor))
                for (i in m.indices) {
                    maskPixels[i] = if (m[i].toInt() != 0) fill else Color.TRANSPARENT
                }
                maskBitmap.setPixels(maskPixels, 0, 64, 0, 0, 64, 64)
                tmpDstRect.set(0, 0, width, height)
                canvas.drawBitmap(maskBitmap, tmpSrcRect, tmpDstRect, null)
            }
        }

        // 2. Draw bounding boxes, labels, metric depth & PCA grasp axis
        for (d in detections) {
            val color = RobotClassLabels.colorOf(d.classId)
            val x1 = ((d.cx - 0.5f * d.w) * vw).coerceIn(4f, vw - 4f)
            val y1 = ((d.cy - 0.5f * d.h) * vh).coerceIn(4f, vh - 4f)
            val x2 = ((d.cx + 0.5f * d.w) * vw).coerceIn(x1 + 8f, vw - 4f)
            val y2 = ((d.cy + 0.5f * d.h) * vh).coerceIn(y1 + 8f, vh - 4f)

            boxPaint.color = color
            tmpRectF.set(x1, y1, x2, y2)
            canvas.drawRoundRect(tmpRectF, 12f, 12f, boxPaint)

            // Red principal grasp axis through object center
            if (showMasks) {
                val cxPx = d.cx * vw
                val cyPx = d.cy * vh
                val rad = Math.toRadians(d.graspAngleDeg.toDouble())
                val len = min(x2 - x1, y2 - y1) * 0.35f
                val dx = (cos(rad) * len).toFloat()
                val dy = (sin(rad) * len).toFloat()
                canvas.drawLine(cxPx - dx, cyPx - dy, cxPx + dx, cyPx + dy, graspPaint)
                canvas.drawCircle(cxPx, cyPx, 6f, graspPaint)
            }

            // Primary banner: Label + Confidence + Fused Depth (m)
            val fusedTag = if (hudStats.fusionEnabled && d.fusedFrames > 1) " [F${d.fusedFrames}]" else ""
            val mainLabel = "#${d.trackId} ${d.className} ${(d.score * 100).toInt()}% | Z=${"%.2f".format(d.depthM)}m$fusedTag"
            val subLabel = "XYZ=(${"%+.2f".format(d.xCamM)},${"%+.2f".format(d.yCamM)},${"%.2f".format(d.zCamM)})m  θ=${"%+.0f".format(d.graspAngleDeg)}°  G=${"%.1f".format(d.gripWidthM * 100f)}cm"

            val tw = max(labelTextPaint.measureText(mainLabel), subTextPaint.measureText(subLabel)) + 20f
            val bh = 74f
            val bx = min(x1, vw - tw - 6f).coerceAtLeast(4f)
            val by = if (y1 - bh - 4f > 130f) y1 - bh - 4f else y1 + 4f

            // Top colored header strip
            labelBgPaint.color = color
            tmpRectF.set(bx, by, bx + tw, by + 42f)
            canvas.drawRoundRect(tmpRectF, 8f, 8f, labelBgPaint)
            canvas.drawText(mainLabel, bx + 10f, by + 32f, labelTextPaint)

            // Bottom dark strip with 3D XYZ + grasp info
            canvas.drawRect(bx, by + 40f, bx + tw, by + bh, hudBgPaint)
            canvas.drawText(subLabel, bx + 10f, by + 65f, subTextPaint)
        }

        // 3. Top telemetry HUD
        canvas.drawRect(0f, 0f, vw, 124f, hudBgPaint)
        val fusionStr = if (hudStats.fusionEnabled) {
            "VIDEO FUSION ON (${"%.1f".format(hudStats.avgDepthFusedFrames)}f | mot=${"%.0f".format(hudStats.motionPct)}%)"
        } else {
            "VIDEO FUSION OFF (single-frame)"
        }
        canvas.drawText(
            "${hudStats.sourceLabel} | ${"%.1f".format(hudStats.fps)} FPS (${"%.0f".format(hudStats.inferMs)}ms) | Dets: ${hudStats.activeTracks}",
            20f, 54f, hudTextPaint
        )
        canvas.drawText(fusionStr, 20f, 100f, subTextPaint)

        // 4. Corner Fused Metric Depth Map PiP
        val pip = depthPipBitmap
        if (showDepthPip && pip != null) {
            val pipSize = (vw * 0.30f).toInt().coerceIn(180, 340)
            val left = width - pipSize - 16
            val top = 140
            tmpDstRect.set(left, top, left + pipSize, top + pipSize)
            canvas.drawBitmap(pip, null, tmpDstRect, null)
            canvas.drawRect(tmpDstRect, pipBorderPaint)
            canvas.drawRect(left.toFloat(), (top + pipSize - 30).toFloat(), (left + pipSize).toFloat(), (top + pipSize).toFloat(), hudBgPaint)
            val pipLabel = if (hudStats.fusionEnabled) "Fused Depth 0.2-5m" else "Raw Depth 0.2-5m"
            canvas.drawText(pipLabel, left + 8f, top + pipSize - 7f, subTextPaint)
        }
    }
}
