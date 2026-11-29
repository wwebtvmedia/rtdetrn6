package com.rtdetrn6.depthcam

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * TemporalVideoFusion — Multi-Frame Video Depth & Object Detection Fusion Engine.
 *
 * Uses the continuous video stream (consecutive RGB frames + per-frame neural predictions) to:
 *   1. Motion-Adaptive Dense Depth Video Fusion (`fuseDepthMap`):
 *      - Computes frame-to-frame luminance change |L_t - L_{t-1}| at 64x64.
 *      - Static / slow-moving pixels fuse deeply across video frames (alpha ~ 0.22),
 *        cancelling single-frame monocular jitter and building stable metric depth.
 *      - Fast-moving pixels / camera pans adapt immediately (alpha ~ 0.85) with zero ghosting.
 *   2. Multi-Frame Object Track & 3-Source Kalman Depth Fusion (`fuseDetections`):
 *      - Constant-velocity 2D box + depth Kalman prediction across video frames.
 *      - Matches tracks by IoU + class consistency.
 *      - Fuses 3 depth measurements weighted by inverse variance:
 *          (a) Temporal track depth prior z_{t|t-1}
 *          (b) Current neural query depth (z_q, sigma_q)
 *          (c) Temporally fused video dense depth inside the object shape mask z_mask_fused
 *      - Smooths bounding boxes, circular grasp angles, and keeps occluded objects alive
 *        for up to `maxMissedFrames` frames so the live video overlay never flickers.
 */
class TemporalVideoFusion(
    private val dW: Int = 64,
    private val dH: Int = 64,
    private val imgSize: Int = 256,
    private val fx: Float = 220f,
    private val fy: Float = 220f,
    private val maxDepthM: Float = 5.0f,
    private val maxMissedFrames: Int = 3
) {
    private val plane = dW * dH
    private var prevLuma: FloatArray? = null
    private var fusedDepth: FloatArray? = null
    private var depthFrameCount = FloatArray(plane) { 0f }
    private val lumaPixels = IntArray(plane)

    private var nextTrackId = 1
    private val tracks = ArrayList<TrackState>()

    var lastMotionPct: Float = 0f
        private set
    var lastAvgDepthFrames: Float = 1f
        private set

    private data class TrackState(
        val id: Int,
        val classId: Int,
        val className: String,
        var score: Float,
        var cx: Float,
        var cy: Float,
        var w: Float,
        var h: Float,
        var vx: Float = 0f,
        var vy: Float = 0f,
        var depthM: Float,
        var rawDepthM: Float,
        var depthVar: Float,
        var vDepth: Float = 0f,
        var graspAngleDeg: Float,
        var gripWidthM: Float,
        var fusedFrames: Int = 1,
        var missedFrames: Int = 0,
        var lastMask: ByteArray? = null
    )

    fun reset() {
        prevLuma = null
        fusedDepth = null
        depthFrameCount.fill(0f)
        tracks.clear()
        nextTrackId = 1
        lastMotionPct = 0f
        lastAvgDepthFrames = 1f
    }

    /**
     * Fuse current single-frame dense depth map with temporal video history using
     * frame-to-frame luminance optical change as a motion-adaptive gate.
     */
    fun fuseDepthMap(frameBitmap: Bitmap, rawDepthM: FloatArray, enabled: Boolean): FloatArray {
        val small = Bitmap.createScaledBitmap(frameBitmap, dW, dH, true)
        small.getPixels(lumaPixels, 0, dW, 0, 0, dW, dH)
        if (small !== frameBitmap) small.recycle()

        val curLuma = FloatArray(plane) { i ->
            val px = lumaPixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }

        if (!enabled || fusedDepth == null || prevLuma == null) {
            prevLuma = curLuma
            fusedDepth = rawDepthM.copyOf()
            depthFrameCount.fill(1f)
            lastMotionPct = 0f
            lastAvgDepthFrames = 1f
            return fusedDepth!!
        }

        val prevL = prevLuma!!
        val fDepth = fusedDepth!!
        var movingCount = 0
        var sumFrames = 0f

        for (i in 0 until plane) {
            val lumaDiff = abs(curLuma[i] - prevL[i])
            val depthDiff = abs(rawDepthM[i] - fDepth[i])
            // Combine visual motion + depth discontinuity to prevent trailing ghost artifacts
            val motionScore = max(lumaDiff * 5.0f, depthDiff * 0.8f).coerceIn(0f, 1f)
            if (motionScore > 0.25f) movingCount++

            // Static pixel -> alpha=0.22 (deep multi-frame fusion); Moving pixel -> alpha=0.88 (instant response)
            val alpha = (0.22f + 0.66f * motionScore).coerceIn(0.22f, 0.88f)
            fDepth[i] = (1f - alpha) * fDepth[i] + alpha * rawDepthM[i]

            val effectiveN = if (motionScore > 0.45f) {
                1f
            } else {
                min(15f, depthFrameCount[i] * (1f - 0.15f * motionScore) + 1f)
            }
            depthFrameCount[i] = effectiveN
            sumFrames += effectiveN
        }

        prevLuma = curLuma
        lastMotionPct = (movingCount * 100f) / plane
        lastAvgDepthFrames = sumFrames / plane
        return fDepth
    }

    /**
     * Fuse current detections across video frames using constant-velocity tracking
     * and 3-source precision-weighted metric depth fusion.
     */
    fun fuseDetections(
        rawDets: List<RawDetection>,
        fusedDepthMap: FloatArray,
        dtSec: Float,
        enabled: Boolean
    ): List<FusedDetection> {
        if (!enabled) {
            tracks.clear()
            return rawDets.mapIndexed { idx, d ->
                FusedDetection(
                    trackId = idx + 1,
                    classId = d.classId,
                    className = d.className,
                    score = d.score,
                    cx = d.cx, cy = d.cy, w = d.w, h = d.h,
                    depthM = d.depthM,
                    rawDepthM = d.depthM,
                    depthSigmaM = d.querySigmaM,
                    xCamM = d.xCamM, yCamM = d.yCamM, zCamM = d.zCamM,
                    graspAngleDeg = d.graspAngleDeg,
                    gripWidthM = d.gripWidthM,
                    fusedFrames = 1,
                    mask64 = d.mask64,
                    maskW = d.maskW, maskH = d.maskH
                )
            }
        }

        val dt = dtSec.coerceIn(0.01f, 0.5f)
        // 1. Predict track positions & propagate depth uncertainty forward in time
        for (t in tracks) {
            t.cx = (t.cx + t.vx * dt).coerceIn(0f, 1f)
            t.cy = (t.cy + t.vy * dt).coerceIn(0f, 1f)
            t.depthM = (t.depthM + t.vDepth * dt).coerceIn(0.08f, maxDepthM)
            t.depthVar = min(1.5f, t.depthVar + 0.04f * dt) // process noise
            t.missedFrames += 1
        }

        // 2. Greedy IoU + class association
        val detUsed = BooleanArray(rawDets.size)
        val trackMatched = BooleanArray(tracks.size)

        // Score all compatible pairs
        data class PairMatch(val tIdx: Int, val dIdx: Int, val iou: Float)
        val pairs = ArrayList<PairMatch>()
        for (ti in tracks.indices) {
            val tr = tracks[ti]
            for (di in rawDets.indices) {
                val det = rawDets[di]
                if (tr.classId != det.classId) continue
                val iou = RtdetrOnnxEngine.computeIoU(tr.cx, tr.cy, tr.w, tr.h, det.cx, det.cy, det.w, det.h)
                if (iou >= 0.22f) {
                    pairs.add(PairMatch(ti, di, iou))
                }
            }
        }
        pairs.sortByDescending { it.iou }

        for (p in pairs) {
            if (trackMatched[p.tIdx] || detUsed[p.dIdx]) continue
            trackMatched[p.tIdx] = true
            detUsed[p.dIdx] = true

            val tr = tracks[p.tIdx]
            val det = rawDets[p.dIdx]

            // Sample temporally fused dense depth inside this object's mask/box
            val zVideoMaskM = sampleFusedMaskDepth(fusedDepthMap, det)

            // 3-Source Precision-Weighted Kalman Depth Update:
            //   prior (video track) + query depth (sigma_q) + video-fused dense mask depth
            val pPrior = 1f / max(0.0025f, tr.depthVar)
            val pQuery = 1f / max(0.01f, det.querySigmaM * det.querySigmaM)
            val pVideoMask = 1f / (0.18f * 0.18f)
            val pSum = pPrior + pQuery + pVideoMask

            val newDepth = ((pPrior * tr.depthM + pQuery * det.queryDepthM + pVideoMask * zVideoMaskM) / pSum)
                .coerceIn(0.08f, maxDepthM)
            val newVar = (1f / pSum).coerceIn(0.002f, 1.0f)

            val alphaBox = 0.42f
            val newCx = (1f - alphaBox) * tr.cx + alphaBox * det.cx
            val newCy = (1f - alphaBox) * tr.cy + alphaBox * det.cy
            val newW = (1f - alphaBox) * tr.w + alphaBox * det.w
            val newH = (1f - alphaBox) * tr.h + alphaBox * det.h

            tr.vx = 0.6f * tr.vx + 0.4f * ((newCx - tr.cx) / dt).coerceIn(-1.5f, 1.5f)
            tr.vy = 0.6f * tr.vy + 0.4f * ((newCy - tr.cy) / dt).coerceIn(-1.5f, 1.5f)
            tr.vDepth = 0.7f * tr.vDepth + 0.3f * ((newDepth - tr.depthM) / dt).coerceIn(-2.0f, 2.0f)

            tr.cx = newCx; tr.cy = newCy; tr.w = newW; tr.h = newH
            tr.depthM = newDepth
            tr.rawDepthM = det.depthM
            tr.depthVar = newVar
            tr.score = 0.55f * tr.score + 0.45f * det.score
            tr.graspAngleDeg = smoothAngleDeg(tr.graspAngleDeg, det.graspAngleDeg, 0.35f)
            tr.gripWidthM = 0.65f * tr.gripWidthM + 0.35f * det.gripWidthM
            tr.fusedFrames = min(999, tr.fusedFrames + 1)
            tr.missedFrames = 0
            tr.lastMask = det.mask64
        }

        // 3. Create new tracks for unmatched detections
        for (di in rawDets.indices) {
            if (detUsed[di]) continue
            val det = rawDets[di]
            val zVideoMaskM = sampleFusedMaskDepth(fusedDepthMap, det)
            val initDepth = 0.5f * det.depthM + 0.5f * zVideoMaskM
            tracks.add(
                TrackState(
                    id = nextTrackId++,
                    classId = det.classId,
                    className = det.className,
                    score = det.score,
                    cx = det.cx, cy = det.cy, w = det.w, h = det.h,
                    depthM = initDepth,
                    rawDepthM = det.depthM,
                    depthVar = max(0.02f, det.querySigmaM * det.querySigmaM),
                    graspAngleDeg = det.graspAngleDeg,
                    gripWidthM = det.gripWidthM,
                    fusedFrames = 1,
                    missedFrames = 0,
                    lastMask = det.mask64
                )
            )
        }

        // 4. Prune stale tracks & emit fused 3D detections
        tracks.removeAll { it.missedFrames > maxMissedFrames }

        val cx0 = imgSize * 0.5f
        val cy0 = imgSize * 0.5f
        return tracks
            .sortedByDescending { it.score }
            .map { tr ->
                val xCam = (tr.cx * imgSize - cx0) * tr.depthM / fx
                val yCam = (tr.cy * imgSize - cy0) * tr.depthM / fy
                FusedDetection(
                    trackId = tr.id,
                    classId = tr.classId,
                    className = tr.className,
                    score = tr.score,
                    cx = tr.cx, cy = tr.cy, w = tr.w, h = tr.h,
                    depthM = tr.depthM,
                    rawDepthM = tr.rawDepthM,
                    depthSigmaM = sqrt(tr.depthVar),
                    xCamM = xCam, yCamM = yCam, zCamM = tr.depthM,
                    graspAngleDeg = tr.graspAngleDeg,
                    gripWidthM = tr.gripWidthM,
                    fusedFrames = tr.fusedFrames,
                    mask64 = tr.lastMask,
                    maskW = dW, maskH = dH
                )
            }
    }

    private fun sampleFusedMaskDepth(fusedDepthMap: FloatArray, det: RawDetection): Float {
        val x1 = ((det.cx - 0.5f * det.w) * dW).toInt().coerceIn(0, dW - 1)
        val y1 = ((det.cy - 0.5f * det.h) * dH).toInt().coerceIn(0, dH - 1)
        val x2 = ((det.cx + 0.5f * det.w) * dW).toInt().coerceIn(x1 + 1, dW)
        val y2 = ((det.cy + 0.5f * det.h) * dH).toInt().coerceIn(y1 + 1, dH)

        val buf = FloatArray((x2 - x1) * (y2 - y1))
        var n = 0
        val mask = det.mask64
        if (mask != null && mask.size == plane) {
            for (yy in y1 until y2) {
                val off = yy * dW
                for (xx in x1 until x2) {
                    if (mask[off + xx].toInt() != 0) {
                        buf[n++] = fusedDepthMap[off + xx]
                    }
                }
            }
        }
        if (n == 0) {
            for (yy in y1 until y2) {
                val off = yy * dW
                for (xx in x1 until x2) {
                    buf[n++] = fusedDepthMap[off + xx]
                }
            }
        }
        if (n == 0) return det.depthM
        buf.sort(0, n)
        return buf[n / 2]
    }

    /** Circular angle smoothing for 180-degree symmetric grasp axes. */
    private fun smoothAngleDeg(prevDeg: Float, curDeg: Float, alpha: Float): Float {
        val a1 = Math.toRadians((prevDeg * 2f).toDouble())
        val a2 = Math.toRadians((curDeg * 2f).toDouble())
        val sx = (1.0 - alpha) * cos(a1) + alpha * cos(a2)
        val sy = (1.0 - alpha) * sin(a1) + alpha * sin(a2)
        return (Math.toDegrees(atan2(sy, sx)) * 0.5).toFloat()
    }
}
