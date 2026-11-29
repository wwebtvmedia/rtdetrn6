package com.rtdetrn6.depthcam

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * MainActivity — Real-Time Camera & Video Fusion App for RT-DETR-N6-Depth.
 *
 * Modes:
 *   1. Live real camera (`CameraX` Preview + RGBA_8888 ImageAnalysis) with continuous
 *      multi-frame Temporal Video Fusion (`TemporalVideoFusion`).
 *   2. Recorded video file fusion (`MediaMetadataRetriever` frame stepping) — tap "Video"
 *      to pick any `.mp4` from device storage and run temporal depth + box fusion on it.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var videoFrameView: ImageView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var btnFusion: Button
    private lateinit var btnDepthPip: Button
    private lateinit var btnMasks: Button
    private lateinit var btnThresh: Button
    private lateinit var btnVideo: Button

    private lateinit var cameraExecutor: ExecutorService
    private var engine: RtdetrOnnxEngine? = null
    private val videoFusion = TemporalVideoFusion()

    @Volatile private var fusionEnabled = true
    @Volatile private var scoreThresh = 0.25f
    private val threshLevels = floatArrayOf(0.15f, 0.25f, 0.35f, 0.50f)
    private var threshIdx = 1

    private var lastFrameNs = 0L
    private var emaFps = 0f

    private val videoPlaybackActive = AtomicBoolean(false)
    private var videoThread: Thread? = null

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else {
            Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
        }
    }

    private val pickVideoLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            startVideoFileFusion(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        videoFrameView = findViewById(R.id.videoFrameView)
        overlayView = findViewById(R.id.overlayView)
        btnFusion = findViewById(R.id.btnFusion)
        btnDepthPip = findViewById(R.id.btnDepthPip)
        btnMasks = findViewById(R.id.btnMasks)
        btnThresh = findViewById(R.id.btnThresh)
        btnVideo = findViewById(R.id.btnVideo)

        cameraExecutor = Executors.newSingleThreadExecutor()

        // Initialize Static INT8 QDQ ONNX Runtime Mobile engine in background
        cameraExecutor.execute {
            try {
                engine = RtdetrOnnxEngine(this)
                Log.i(TAG, "Loaded rtdetr_n6_depth_int8.onnx cleanly")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load ONNX model", e)
                runOnUiThread {
                    Toast.makeText(this, "ONNX load error: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }

        setupControls()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun setupControls() {
        btnFusion.setOnClickListener {
            fusionEnabled = !fusionEnabled
            videoFusion.reset()
            btnFusion.text = if (fusionEnabled) "Fusion: ON" else "Fusion: OFF"
            btnFusion.setBackgroundColor(if (fusionEnabled) Color.rgb(0, 191, 165) else Color.rgb(97, 97, 97))
        }

        btnDepthPip.setOnClickListener {
            overlayView.showDepthPip = !overlayView.showDepthPip
            btnDepthPip.text = if (overlayView.showDepthPip) "Depth: ON" else "Depth: OFF"
        }

        btnMasks.setOnClickListener {
            overlayView.showMasks = !overlayView.showMasks
            btnMasks.text = if (overlayView.showMasks) "Mask: ON" else "Mask: OFF"
        }

        btnThresh.setOnClickListener {
            threshIdx = (threshIdx + 1) % threshLevels.size
            scoreThresh = threshLevels[threshIdx]
            btnThresh.text = "Th ${"%.2f".format(scoreThresh)}"
        }

        btnVideo.setOnClickListener {
            if (videoPlaybackActive.get()) {
                stopVideoFileFusion()
            } else {
                pickVideoLauncher.launch(arrayOf("video/*"))
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }

            val analyzer = ImageAnalysis.Builder()
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analyzer.setAnalyzer(cameraExecutor) { imageProxy ->
                if (!videoPlaybackActive.get()) {
                    processCameraFrame(imageProxy)
                } else {
                    imageProxy.close()
                }
            }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analyzer
                )
            } catch (e: Exception) {
                Log.e(TAG, "CameraX bind failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processCameraFrame(imageProxy: ImageProxy) {
        val eng = engine
        if (eng == null) {
            imageProxy.close()
            return
        }
        try {
            val rawBmp = imageProxy.toBitmap()
            val rotDeg = imageProxy.imageInfo.rotationDegrees
            val uprightBmp = if (rotDeg != 0) {
                val m = Matrix().apply { postRotate(rotDeg.toFloat()) }
                Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, true).also {
                    if (it !== rawBmp) rawBmp.recycle()
                }
            } else {
                rawBmp
            }
            runInferenceAndFusion(eng, uprightBmp, sourceLabel = "LIVE CAM")
            uprightBmp.recycle()
        } catch (e: Exception) {
            Log.e(TAG, "Frame processing failed", e)
        } finally {
            imageProxy.close()
        }
    }

    /** Play & run multi-frame temporal video fusion on a user-selected video file. */
    private fun startVideoFileFusion(uri: Uri) {
        stopVideoFileFusion()
        videoFusion.reset()
        videoPlaybackActive.set(true)
        previewView.visibility = View.GONE
        videoFrameView.visibility = View.VISIBLE
        btnVideo.text = "Live Cam"

        videoThread = Thread {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(this, uri)
                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L
                val stepMs = 66L // ~15 FPS temporal fusion stepping
                var posMs = 0L
                while (videoPlaybackActive.get() && posMs <= durationMs) {
                    val frame = retriever.getFrameAtTime(posMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                    val eng = engine
                    if (frame != null && eng != null) {
                        runOnUiThread { videoFrameView.setImageBitmap(frame) }
                        runInferenceAndFusion(eng, frame, sourceLabel = "VIDEO FUSION")
                    }
                    posMs += stepMs
                    if (posMs > durationMs && durationMs > 0) {
                        posMs = 0L // loop smoothly
                        videoFusion.reset()
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Video fusion error", e)
                runOnUiThread {
                    Toast.makeText(this, "Video error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            } finally {
                retriever.release()
            }
        }.also { it.start() }
    }

    private fun stopVideoFileFusion() {
        videoPlaybackActive.set(false)
        videoThread?.interrupt()
        videoThread = null
        videoFusion.reset()
        runOnUiThread {
            videoFrameView.visibility = View.GONE
            previewView.visibility = View.VISIBLE
            btnVideo.text = "Video"
        }
    }

    private fun runInferenceAndFusion(eng: RtdetrOnnxEngine, frameBmp: Bitmap, sourceLabel: String) {
        val nowNs = System.nanoTime()
        val dtSec = if (lastFrameNs > 0L) (nowNs - lastFrameNs) / 1e9f else 0.05f
        lastFrameNs = nowNs
        val instFps = 1f / dtSec.coerceAtLeast(1e-3f)
        emaFps = if (emaFps == 0f) instFps else (0.85f * emaFps + 0.15f * instFps)

        // 1. Single-frame Static INT8 QDQ ONNX inference
        val out = eng.infer(frameBmp, scoreThresh = scoreThresh)

        // 2. Multi-frame Temporal Video Fusion (motion-adaptive dense depth + Kalman 3-source box/depth tracks)
        val fusedDepth = videoFusion.fuseDepthMap(frameBmp, out.denseDepthM, enabled = fusionEnabled)
        val fusedDets = videoFusion.fuseDetections(out.detections, fusedDepth, dtSec, enabled = fusionEnabled)

        val stats = FusionHudStats(
            fps = emaFps,
            inferMs = out.inferMs,
            fusionEnabled = fusionEnabled,
            motionPct = videoFusion.lastMotionPct,
            avgDepthFusedFrames = videoFusion.lastAvgDepthFrames,
            activeTracks = fusedDets.size,
            sourceLabel = sourceLabel
        )

        overlayView.updateResults(
            newDetections = fusedDets,
            fusedDepthM = fusedDepth,
            depthW = out.depthW,
            depthH = out.depthH,
            maxDepthM = eng.maxDepthM,
            stats = stats
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        stopVideoFileFusion()
        cameraExecutor.shutdown()
        engine?.close()
    }

    companion object {
        private const val TAG = "RtdetrN6DepthCam"
    }
}
