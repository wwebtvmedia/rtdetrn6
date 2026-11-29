package com.rtdetrn6.depthcam

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * RtdetrOnnxEngine — Runs the EXACT SAME Static INT8 QDQ ONNX model
 * (`rtdetr_n6_depth_int8.onnx`) deployed to PC and STM32N6 Neural-ART NPU.
 *
 * Input:
 *   images: [1, 3, 256, 256] float32 in [0, 1] RGB NCHW
 *
 * Outputs (6 tensors, 4D NPU-native layout):
 *   0. cls_logits  [1, C, 8, 8]    (64 queries)
 *   1. boxes       [1, 4, 8, 8]    (cx, cy, w, h in [0, 1])
 *   2. obj_depth   [1, 2, 8, 8]    (z_norm in [0, 1], log_sigma)
 *   3. depth_map   [1, 1, 64, 64]  (dense depth_norm in [0, 1])
 *   4. mask_coeffs [1, 16, 8, 8]
 *   5. mask_protos [1, 16, 64, 64]
 */
class RtdetrOnnxEngine(
    context: Context,
    assetName: String = "rtdetr_n6_depth_int8.onnx",
    val imgSize: Int = 256,
    val maxDepthM: Float = 5.0f,
    val fx: Float = 220f,
    val fy: Float = 220f
) : AutoCloseable {

    data class FrameOutput(
        val detections: List<RawDetection>,
        val denseDepthM: FloatArray, // 64x64 metric depth in meters
        val depthW: Int,
        val depthH: Int,
        val inferMs: Float
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val pixelBuf = IntArray(imgSize * imgSize)
    private val nchwBuf = FloatArray(3 * imgSize * imgSize)

    init {
        val modelFile = extractAssetIfNeeded(context, assetName)
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelFile.absolutePath, opts)
        inputName = session.inputNames.first()
    }

    private fun extractAssetIfNeeded(context: Context, assetName: String): File {
        val outFile = File(context.filesDir, assetName)
        if (outFile.exists() && outFile.length() > 1024) return outFile
        context.assets.open(assetName).use { input ->
            FileOutputStream(outFile).use { output ->
                input.copyTo(output)
            }
        }
        return outFile
    }

    fun infer(frameBitmap: Bitmap, scoreThresh: Float = 0.25f, maxDets: Int = 12): FrameOutput {
        val t0 = System.nanoTime()
        val resized = if (frameBitmap.width == imgSize && frameBitmap.height == imgSize) {
            frameBitmap
        } else {
            Bitmap.createScaledBitmap(frameBitmap, imgSize, imgSize, true)
        }
        resized.getPixels(pixelBuf, 0, imgSize, 0, 0, imgSize, imgSize)
        if (resized !== frameBitmap) resized.recycle()

        val plane = imgSize * imgSize
        val inv255 = 1f / 255f
        for (i in 0 until plane) {
            val px = pixelBuf[i]
            nchwBuf[i] = ((px ushr 16) and 0xFF) * inv255
            nchwBuf[plane + i] = ((px ushr 8) and 0xFF) * inv255
            nchwBuf[2 * plane + i] = (px and 0xFF) * inv255
        }

        val shape = longArrayOf(1L, 3L, imgSize.toLong(), imgSize.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(nchwBuf), shape).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                val clsTensor = result[0] as OnnxTensor
                val boxTensor = result[1] as OnnxTensor
                val depTensor = result[2] as OnnxTensor
                val dmapTensor = result[3] as OnnxTensor
                val hasMasks = result.size() >= 6
                val coeffTensor = if (hasMasks) result[4] as OnnxTensor else null
                val protoTensor = if (hasMasks) result[5] as OnnxTensor else null

                val clsShape = clsTensor.info.shape // [1, C, 8, 8]
                val numClasses = clsShape[1].toInt()
                val qH = clsShape[2].toInt()
                val qW = clsShape[3].toInt()
                val numQ = qH * qW

                val dShape = dmapTensor.info.shape // [1, 1, 64, 64]
                val dH = dShape[2].toInt()
                val dW = dShape[3].toInt()
                val dPlane = dH * dW

                val clsFlat = FloatArray(numClasses * numQ).also { clsTensor.floatBuffer.get(it) }
                val boxFlat = FloatArray(4 * numQ).also { boxTensor.floatBuffer.get(it) }
                val depFlat = FloatArray(2 * numQ).also { depTensor.floatBuffer.get(it) }
                val dmapNorm = FloatArray(dPlane).also { dmapTensor.floatBuffer.get(it) }

                val denseDepthM = FloatArray(dPlane) { i ->
                    dmapNorm[i].coerceIn(0.02f, 1.0f) * maxDepthM
                }

                var numProtos = 0
                var coeffFlat: FloatArray? = null
                var protoFlat: FloatArray? = null
                if (coeffTensor != null && protoTensor != null) {
                    numProtos = coeffTensor.info.shape[1].toInt()
                    coeffFlat = FloatArray(numProtos * numQ).also { coeffTensor.floatBuffer.get(it) }
                    protoFlat = FloatArray(numProtos * dPlane).also { protoTensor.floatBuffer.get(it) }
                }

                val dets = decodeDetections(
                    clsFlat, boxFlat, depFlat, denseDepthM,
                    coeffFlat, protoFlat,
                    numClasses, numQ, numProtos, dW, dH,
                    scoreThresh, maxDets
                )

                val inferMs = (System.nanoTime() - t0) / 1_000_000f
                return FrameOutput(dets, denseDepthM, dW, dH, inferMs)
            }
        }
    }

    private fun sigmoid(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

    private fun decodeDetections(
        clsFlat: FloatArray,
        boxFlat: FloatArray,
        depFlat: FloatArray,
        denseDepthM: FloatArray,
        coeffFlat: FloatArray?,
        protoFlat: FloatArray?,
        numClasses: Int,
        numQ: Int,
        numProtos: Int,
        dW: Int,
        dH: Int,
        scoreThresh: Float,
        maxDets: Int
    ): List<RawDetection> {
        val candidates = ArrayList<RawDetection>(maxDets)
        val cx0 = imgSize * 0.5f
        val cy0 = imgSize * 0.5f

        for (q in 0 until numQ) {
            var bestCls = 0
            var bestLogit = -1e9f
            for (c in 0 until numClasses) {
                val v = clsFlat[c * numQ + q]
                if (v > bestLogit) {
                    bestLogit = v
                    bestCls = c
                }
            }
            val score = sigmoid(bestLogit)
            if (score < scoreThresh) continue

            val cx = boxFlat[0 * numQ + q].coerceIn(0f, 1f)
            val cy = boxFlat[1 * numQ + q].coerceIn(0f, 1f)
            val bw = boxFlat[2 * numQ + q].coerceIn(0.01f, 1f)
            val bh = boxFlat[3 * numQ + q].coerceIn(0.01f, 1f)

            val zQueryM = (depFlat[0 * numQ + q].coerceIn(0.02f, 1f)) * maxDepthM
            val logSig = depFlat[1 * numQ + q].coerceIn(-3f, 2f)
            val sigmaQueryM = (exp(logSig.toDouble()).toFloat() * maxDepthM).coerceIn(0.03f, 2.0f)

            // Assemble prototype shape mask inside bbox & compute PCA grasp + masked depth median
            var maskBytes: ByteArray? = null
            var zMaskM = zQueryM
            var graspAngleDeg = 0f
            var gripWidthM = (min(bw, bh) * imgSize * zQueryM / fx).coerceIn(0.01f, 0.40f)

            val x1 = ((cx - 0.5f * bw) * dW).toInt().coerceIn(0, dW - 1)
            val y1 = ((cy - 0.5f * bh) * dH).toInt().coerceIn(0, dH - 1)
            val x2 = ((cx + 0.5f * bw) * dW).toInt().coerceIn(x1 + 1, dW)
            val y2 = ((cy + 0.5f * bh) * dH).toInt().coerceIn(y1 + 1, dH)

            val depthSamples = FloatArray((x2 - x1) * (y2 - y1))
            var nSamples = 0

            if (coeffFlat != null && protoFlat != null && numProtos > 0) {
                val mask = ByteArray(dW * dH)
                val dPlane = dW * dH
                var sumX = 0f
                var sumY = 0f
                var sumXX = 0f
                var sumYY = 0f
                var sumXY = 0f
                var count = 0

                for (yy in y1 until y2) {
                    val rowOff = yy * dW
                    for (xx in x1 until x2) {
                        val pIdx = rowOff + xx
                        var acc = 0f
                        for (p in 0 until numProtos) {
                            acc += coeffFlat[p * numQ + q] * protoFlat[p * dPlane + pIdx]
                        }
                        if (acc > 0f) { // sigmoid(acc) > 0.5
                            mask[pIdx] = 1
                            depthSamples[nSamples++] = denseDepthM[pIdx]
                            val fxP = xx.toFloat()
                            val fyP = yy.toFloat()
                            sumX += fxP
                            sumY += fyP
                            sumXX += fxP * fxP
                            sumYY += fyP * fyP
                            sumXY += fxP * fyP
                            count++
                        }
                    }
                }
                if (count >= 4) {
                    maskBytes = mask
                    val mx = sumX / count
                    val my = sumY / count
                    val cxx = sumXX / count - mx * mx
                    val cyy = sumYY / count - my * my
                    val cxy = sumXY / count - mx * my
                    val theta = 0.5 * atan2(2.0 * cxy, (cxx - cyy).toDouble())
                    graspAngleDeg = Math.toDegrees(theta).toFloat()
                    // Minor axis std -> grip width estimate
                    val disc = sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy))
                    val minorVar = max(0.25, (cxx + cyy) * 0.5 - disc)
                    val minorPx = (sqrt(minorVar) * 3.0 * (imgSize.toFloat() / dW)).toFloat()
                    gripWidthM = (minorPx * zQueryM / fx).coerceIn(0.01f, 0.35f)
                }
            }

            if (nSamples == 0) {
                for (yy in y1 until y2) {
                    val rowOff = yy * dW
                    for (xx in x1 until x2) {
                        depthSamples[nSamples++] = denseDepthM[rowOff + xx]
                    }
                }
            }
            if (nSamples > 0) {
                depthSamples.sort(0, nSamples)
                zMaskM = depthSamples[nSamples / 2]
            }

            // Fuse query depth and masked dense depth weighted by predicted uncertainty
            val wQuery = 1f / max(0.02f, sigmaQueryM * sigmaQueryM)
            val wMask = 1f / (0.25f * 0.25f)
            val depthM = ((wQuery * zQueryM + wMask * zMaskM) / (wQuery + wMask)).coerceIn(0.08f, maxDepthM)

            // Pinhole back-projection to 3D camera frame (meters)
            val uPx = cx * imgSize
            val vPx = cy * imgSize
            val xCam = (uPx - cx0) * depthM / fx
            val yCam = (vPx - cy0) * depthM / fy

            candidates.add(
                RawDetection(
                    classId = bestCls,
                    className = RobotClassLabels.nameOf(bestCls),
                    score = score,
                    cx = cx, cy = cy, w = bw, h = bh,
                    queryDepthM = zQueryM,
                    querySigmaM = sigmaQueryM,
                    maskDepthM = zMaskM,
                    depthM = depthM,
                    xCamM = xCam, yCamM = yCam, zCamM = depthM,
                    graspAngleDeg = graspAngleDeg,
                    gripWidthM = gripWidthM,
                    mask64 = maskBytes,
                    maskW = dW, maskH = dH
                )
            )
        }

        candidates.sortByDescending { it.score }
        // Lightweight class-aware NMS safety (RT-DETR is mostly NMS-free, removes duplicate tracks)
        val kept = ArrayList<RawDetection>(maxDets)
        for (c in candidates) {
            if (kept.size >= maxDets) break
            var dup = false
            for (k in kept) {
                if (k.classId == c.classId && computeIoU(k.cx, k.cy, k.w, k.h, c.cx, c.cy, c.w, c.h) > 0.65f) {
                    dup = true
                    break
                }
            }
            if (!dup) kept.add(c)
        }
        return kept
    }

    override fun close() {
        session.close()
    }

    companion object {
        fun computeIoU(
            cx1: Float, cy1: Float, w1: Float, h1: Float,
            cx2: Float, cy2: Float, w2: Float, h2: Float
        ): Float {
            val l1 = cx1 - 0.5f * w1; val t1 = cy1 - 0.5f * h1
            val r1 = cx1 + 0.5f * w1; val b1 = cy1 + 0.5f * h1
            val l2 = cx2 - 0.5f * w2; val t2 = cy2 - 0.5f * h2
            val r2 = cx2 + 0.5f * w2; val b2 = cy2 + 0.5f * h2
            val iw = max(0f, min(r1, r2) - max(l1, l2))
            val ih = max(0f, min(b1, b2) - max(t1, t2))
            val inter = iw * ih
            val union = max(1e-6f, w1 * h1 + w2 * h2 - inter)
            return inter / union
        }
    }
}
