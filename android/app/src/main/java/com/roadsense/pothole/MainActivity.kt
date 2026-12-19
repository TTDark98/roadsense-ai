package com.roadsense.pothole

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.roadsense.pothole.databinding.ActivityMainBinding
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var ioExecutor: ExecutorService
    private var detector: PotholeDetector? = null
    private var camera: Camera? = null
    private var toneGenerator: ToneGenerator? = null

    @Volatile
    private var confThreshold: Float = 0.35f

    @Volatile
    private var isPaused: Boolean = false

    @Volatile
    private var beepEnabled: Boolean = false

    @Volatile
    private var torchEnabled: Boolean = false

    @Volatile
    private var pendingSnapshot: Boolean = false

    private var lastBeepTimeMs: Long = 0L
    private var totalSpottedEvents: Int = 0
    private var wasSeeingPothole: Boolean = false
    private var availableRelease: ReleaseInfo? = null
    private var pendingApkToInstall: File? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            binding.permissionPanel.visibility = View.GONE
            startCamera()
        } else {
            binding.permissionPanel.visibility = View.VISIBLE
        }
    }

    private val installPermLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) {
        val file = pendingApkToInstall
        if (file != null && file.exists() && UpdateManager.canInstallPackages(this)) {
            pendingApkToInstall = null
            UpdateManager.launchApkInstaller(this, file)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        applySystemBarInsets()
        binding.versionBadge.text = "v${BuildConfig.VERSION_NAME} • Live Scanner"
        cameraExecutor = Executors.newSingleThreadExecutor()
        ioExecutor = Executors.newSingleThreadExecutor()
        toneGenerator = runCatching {
            ToneGenerator(AudioManager.STREAM_NOTIFICATION, 75)
        }.getOrNull()

        setupControls()
        initDetectorAsync()
        checkUpdatesAsync(manual = false)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun applySystemBarInsets() {
        val density = resources.displayMetrics.density
        val topPad = (12 * density).toInt()
        val bottomPad = (16 * density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            (binding.topBrandBar.layoutParams as? ViewGroup.MarginLayoutParams)?.let { lp ->
                lp.topMargin = bars.top + topPad
                binding.topBrandBar.layoutParams = lp
            }
            (binding.bottomControls.layoutParams as? ViewGroup.MarginLayoutParams)?.let { lp ->
                lp.bottomMargin = bars.bottom + bottomPad
                binding.bottomControls.layoutParams = lp
            }
            insets
        }
    }

    private fun setupControls() {
        binding.btnGrantPermission.setOnClickListener {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }

        binding.confSlider.addOnChangeListener { _, value, _ ->
            confThreshold = value
            binding.confLabel.text = "Sensitivity • ${(value * 100).toInt()}%"
            updatePresetHighlight(value)
        }

        binding.btnSensitive.setOnClickListener { binding.confSlider.value = 0.25f }
        binding.btnBalanced.setOnClickListener { binding.confSlider.value = 0.35f }
        binding.btnStrict.setOnClickListener { binding.confSlider.value = 0.50f }

        binding.btnPause.setOnClickListener {
            isPaused = !isPaused
            binding.btnPause.text = if (isPaused) "Resume Scan" else "Pause Scan"
            if (isPaused) {
                binding.overlayView.setDetections(emptyList(), 1, 1)
                binding.metricsText.text = "Scanner paused"
            }
        }

        binding.btnSnapshot.setOnClickListener {
            pendingSnapshot = true
            Toast.makeText(this, "Capturing annotated snapshot...", Toast.LENGTH_SHORT).show()
        }

        binding.btnBeep.setOnClickListener {
            beepEnabled = !beepEnabled
            binding.btnBeep.setImageResource(
                if (beepEnabled) R.drawable.ic_sound_on else R.drawable.ic_sound_off
            )
            Toast.makeText(
                this,
                if (beepEnabled) "Audio alert enabled" else "Audio alert muted",
                Toast.LENGTH_SHORT
            ).show()
        }

        binding.btnTorch.setOnClickListener {
            val activeCam = camera
            if (activeCam?.cameraInfo?.hasFlashUnit() == true) {
                torchEnabled = !torchEnabled
                activeCam.cameraControl.enableTorch(torchEnabled)
                binding.btnTorch.imageTintList = ColorStateList.valueOf(
                    ContextCompat.getColor(
                        this,
                        if (torchEnabled) R.color.accent_amber else R.color.text_primary
                    )
                )
            } else {
                Toast.makeText(this, "Flashlight unavailable on this camera", Toast.LENGTH_SHORT).show()
            }
        }

        binding.btnUpdate.setOnClickListener {
            val cached = availableRelease
            if (cached != null) {
                showUpdateDialog(cached)
            } else {
                Toast.makeText(this, "Checking GitHub for updates...", Toast.LENGTH_SHORT).show()
                checkUpdatesAsync(manual = true)
            }
        }
    }

    private fun updatePresetHighlight(value: Float) {
        val activeColor = ContextCompat.getColor(this, R.color.accent_amber)
        val dimColor = ContextCompat.getColor(this, R.color.text_secondary)
        binding.btnSensitive.setTextColor(if (value <= 0.27f) activeColor else dimColor)
        binding.btnBalanced.setTextColor(if (value in 0.32f..0.38f) activeColor else dimColor)
        binding.btnStrict.setTextColor(if (value >= 0.48f) activeColor else dimColor)
    }

    private fun initDetectorAsync() {
        cameraExecutor.execute {
            val loaded = runCatching { PotholeDetector(applicationContext) }
            runOnUiThread {
                loaded.onSuccess {
                    detector = it
                    binding.metricsText.text = "Model ready • Point camera at road"
                }.onFailure { err ->
                    binding.metricsText.text = "Model error: ${err.message}"
                }
            }
        }
    }

    private fun checkUpdatesAsync(manual: Boolean) {
        ioExecutor.execute {
            val result = UpdateManager.checkLatestRelease()
            runOnUiThread {
                when (result) {
                    is UpdateCheckResult.UpdateAvailable -> {
                        availableRelease = result.release
                        binding.updateDot.visibility = View.VISIBLE
                        if (manual) {
                            showUpdateDialog(result.release)
                        } else {
                            Toast.makeText(
                                this,
                                "Update ${result.release.tagName} available — tap the top-right sync icon",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }

                    is UpdateCheckResult.UpToDate -> {
                        binding.updateDot.visibility = View.GONE
                        if (manual) {
                            Toast.makeText(
                                this,
                                "You are on the latest version (v${result.currentVersion})",
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }

                    is UpdateCheckResult.Error -> {
                        if (manual) {
                            Toast.makeText(this, "Update check failed: ${result.message}", Toast.LENGTH_SHORT).show()
                        }
                    }
                }
            }
        }
    }

    private fun showUpdateDialog(release: ReleaseInfo) {
        val view = layoutInflater.inflate(R.layout.dialog_update, null)
        val versionText = view.findViewById<TextView>(R.id.updateVersionText)
        val notesText = view.findViewById<TextView>(R.id.updateNotesText)
        val progressBar = view.findViewById<ProgressBar>(R.id.updateProgressBar)
        val progressText = view.findViewById<TextView>(R.id.updateProgressText)

        val sizeMb = if (release.apkSizeBytes > 0) {
            String.format(Locale.US, "%.1f MB", release.apkSizeBytes / 1_048_576.0)
        } else {
            "APK"
        }
        versionText.text = "v${BuildConfig.VERSION_NAME} → ${release.tagName} ($sizeMb)"
        notesText.text = release.releaseNotes

        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle("App Update Available")
            .setView(view)
            .setNegativeButton("Later", null)
            .setPositiveButton("Download & Install", null)
            .create()

        dialog.setOnShowListener {
            val installBtn = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            val cancelBtn = dialog.getButton(AlertDialog.BUTTON_NEGATIVE)
            installBtn.setOnClickListener {
                installBtn.isEnabled = false
                cancelBtn.isEnabled = false
                progressBar.visibility = View.VISIBLE
                progressText.visibility = View.VISIBLE
                progressText.text = "Downloading update... 0%"

                ioExecutor.execute {
                    val downloaded = runCatching {
                        UpdateManager.downloadApk(applicationContext, release) { pct ->
                            runOnUiThread {
                                progressBar.progress = pct
                                progressText.text = "Downloading update... $pct%"
                            }
                        }
                    }
                    runOnUiThread {
                        downloaded.onSuccess { apkFile ->
                            dialog.dismiss()
                            if (UpdateManager.canInstallPackages(this)) {
                                UpdateManager.launchApkInstaller(this, apkFile)
                            } else {
                                pendingApkToInstall = apkFile
                                Toast.makeText(
                                    this,
                                    "Allow 'Install unknown apps' for RoadSense AI to finish updating",
                                    Toast.LENGTH_LONG
                                ).show()
                                installPermLauncher.launch(UpdateManager.buildInstallPermissionIntent(this))
                            }
                        }.onFailure { err ->
                            installBtn.isEnabled = true
                            cancelBtn.isEnabled = true
                            progressText.text = "Download failed: ${err.message}"
                        }
                    }
                }
            }
        }
        dialog.show()
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val previewSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .build()
            val analysisSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        android.util.Size(720, 1280),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(previewSelector)
                .build()
                .also {
                    it.surfaceProvider = binding.previewView.surfaceProvider
                }

            val imageAnalysis = ImageAnalysis.Builder()
                .setResolutionSelector(analysisSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        analyzeFrame(imageProxy)
                    }
                }

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageAnalysis
                )
            } catch (exc: Exception) {
                binding.metricsText.text = "Camera failed: ${exc.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(imageProxy: ImageProxy) {
        try {
            val activeDetector = detector
            if (isPaused || activeDetector == null) return

            val rawBitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rotation != 0) {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(
                    rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
                ).also { rawBitmap.recycle() }
            } else {
                rawBitmap
            }

            val startMs = SystemClock.elapsedRealtime()
            val detections = activeDetector.detect(uprightBitmap, confThreshold)
            val elapsedMs = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(1L)
            val fps = 1000f / elapsedMs

            val srcW = uprightBitmap.width
            val srcH = uprightBitmap.height

            if (pendingSnapshot) {
                pendingSnapshot = false
                saveAnnotatedSnapshot(uprightBitmap, detections)
            }
            uprightBitmap.recycle()

            binding.overlayView.setDetections(detections, srcW, srcH)

            val topConf = detections.maxOfOrNull { it.confidence } ?: 0f
            runOnUiThread {
                updateHud(detections.size, topConf, elapsedMs, fps)
            }
        } finally {
            imageProxy.close()
        }
    }

    private fun saveAnnotatedSnapshot(source: Bitmap, detections: List<Detection>) {
        val copy = source.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(copy)
        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#FF453A")
            style = Paint.Style.STROKE
            strokeWidth = 6f
        }
        val textBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#E6FF453A")
            style = Paint.Style.FILL
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 28f
            isFakeBoldText = true
        }
        for (det in detections) {
            val l = det.x1 * copy.width
            val t = det.y1 * copy.height
            val r = det.x2 * copy.width
            val b = det.y2 * copy.height
            canvas.drawRoundRect(RectF(l, t, r, b), 10f, 10f, boxPaint)
            val lbl = "POTHOLE ${(det.confidence * 100).toInt()}%"
            val tw = textPaint.measureText(lbl)
            val th = textPaint.fontMetrics.let { it.descent - it.ascent }
            val topY = (t - th - 14f).coerceAtLeast(4f)
            canvas.drawRoundRect(RectF(l, topY, l + tw + 20f, topY + th + 12f), 8f, 8f, textBgPaint)
            canvas.drawText(lbl, l + 10f, topY + 6f - textPaint.fontMetrics.ascent, textPaint)
        }

        val name = "RoadSense_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg"
        val saved = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/RoadSense")
                }
                val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: error("MediaStore insert failed")
                contentResolver.openOutputStream(uri)?.use { out ->
                    copy.compress(Bitmap.CompressFormat.JPEG, 92, out)
                }
            } else {
                val dir = File(getExternalFilesDir(Environment.DIRECTORY_PICTURES), "RoadSense").apply { mkdirs() }
                FileOutputStream(File(dir, name)).use { out ->
                    copy.compress(Bitmap.CompressFormat.JPEG, 92, out)
                }
            }
        }
        copy.recycle()

        runOnUiThread {
            saved.onSuccess {
                Toast.makeText(this, "Saved $name to Pictures/RoadSense", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(this, "Save failed: ${err.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun updateHud(count: Int, topConf: Float, elapsedMs: Long, fps: Float) {
        if (isPaused) return

        if (count > 0 && !wasSeeingPothole) {
            totalSpottedEvents += count
        }
        wasSeeingPothole = count > 0

        binding.countBadge.text = "$count active"
        binding.spottedText.text = "Total spotted: $totalSpottedEvents"

        val dotDrawable = binding.statusDot.background as? GradientDrawable
        val bannerBg = binding.statusBanner.background as? GradientDrawable

        if (count > 0) {
            val confPct = (topConf * 100).toInt()
            binding.statusText.text = "POTHOLE AHEAD • $confPct%"
            val red = ContextCompat.getColor(this, R.color.danger_red)
            binding.statusText.setTextColor(red)
            dotDrawable?.setColor(red)
            bannerBg?.setStroke(4, red)
            binding.metricsText.text = String.format(Locale.US, "%.1f FPS • %d ms • Live", fps, elapsedMs)

            val now = SystemClock.elapsedRealtime()
            if (beepEnabled && now - lastBeepTimeMs > 1200L) {
                lastBeepTimeMs = now
                toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 150)
            }
        } else {
            binding.statusText.setText(R.string.road_clear)
            val green = ContextCompat.getColor(this, R.color.safe_green)
            binding.statusText.setTextColor(green)
            dotDrawable?.setColor(green)
            bannerBg?.setStroke(3, green)
            binding.metricsText.text = String.format(Locale.US, "%.1f FPS • %d ms • Scanning", fps, elapsedMs)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        ioExecutor.shutdown()
        detector?.close()
        toneGenerator?.release()
    }
}
