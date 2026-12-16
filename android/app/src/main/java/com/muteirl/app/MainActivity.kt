package com.muteirl.app

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.muteirl.app.audio.NativeAudioBridge
import com.muteirl.app.databinding.ActivityMainBinding
import com.muteirl.app.ml.EcapaGuard
import com.muteirl.app.ml.ModelInstaller
import com.muteirl.app.ml.PhoneBenchmark
import com.muteirl.app.ml.VoxLockEngine
import com.muteirl.app.vision.LipActivityTracker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class MainActivity : AppCompatActivity() {

    private enum class Phase { LOOK, LOCKING, CONFIRM, LISTEN }

    private lateinit var binding: ActivityMainBinding
    private var phase = Phase.LOOK
    private var showingLab = false

    private var installedPaths: ModelInstaller.InstalledPaths? = null
    private var voxLockEngine: VoxLockEngine? = null
    private var ecapaGuard: EcapaGuard? = null
    private val modelsReady = AtomicBoolean(false)

    private var cameraProvider: ProcessCameraProvider? = null
    private var useFrontCamera = false
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private lateinit var faceDetector: FaceDetector
    private val lipTracker = LipActivityTracker()
    private var selectedFaceId: Int? = null
    private val latestGateState = AtomicReference(LipActivityTracker.GateState.NO_TARGET_FACE)
    private var lastTargetTalkingMs = 0L

    private var audioWorkerJob: Job? = null
    private var uiTickerJob: Job? = null
    private var previewPlayerJob: Job? = null
    private var enrollSamples: FloatArray? = null

    private var isBypass = false
    private var guardEnabled = true
    private var monitorEnabled = true
    private var outputGain = 1.2f

    // Live audio ring for ECAPA guard (1.5s = 24,000 samples @ 16k)
    private val guardRing = FloatArray(24_000)
    private var guardRingPos = 0
    private var guardSampleCounter = 0

    // A/B recording buffers (6s = 96,000 samples @ 16k)
    @Volatile private var abRecording = false
    private val abRawBuf = ArrayList<Float>(96_000)
    private val abIsoBuf = ArrayList<Float>(96_000)
    private var abRawClip: FloatArray? = null
    private var abIsoClip: FloatArray? = null

    @Volatile private var latestChunkMs = 0.0

    private val permLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        if (grants.values.all { it }) {
            startCameraIfNeeded()
        } else {
            Toast.makeText(this, "Camera & Microphone permissions are required", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .enableTracking()
            .build()
        faceDetector = FaceDetection.getClient(opts)

        setupUiListeners()
        initModelsInBackground()
        requestPermissionsIfNeeded()
    }

    private fun setupUiListeners() {
        binding.faceOverlay.onFaceSelected = { id ->
            if (phase == Phase.LOOK) {
                selectedFaceId = id
                if (modelsReady.get()) {
                    startLockCapture(useLipGate = true)
                } else {
                    Toast.makeText(this, "Models still unpacking, one moment...", Toast.LENGTH_SHORT).show()
                }
            }
        }

        binding.btnFlipCamera.setOnClickListener {
            useFrontCamera = !useFrontCamera
            selectedFaceId = null
            lipTracker.reset()
            bindCamera()
        }

        binding.btnQuickAudioLock.setOnClickListener {
            if (!modelsReady.get()) {
                Toast.makeText(this, "Models still unpacking...", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            startLockCapture(useLipGate = false)
        }

        binding.btnPlayPreview.setOnClickListener {
            enrollSamples?.let { play16kClip(it) }
        }

        binding.btnRetake.setOnClickListener {
            enrollSamples = null
            selectedFaceId = null
            lipTracker.reset()
            enterPhase(Phase.LOOK)
        }

        binding.btnConfirmLock.setOnClickListener {
            val clip = enrollSamples ?: return@setOnClickListener
            confirmAndStartListen(clip)
        }

        binding.btnFocusBypass.setOnClickListener {
            isBypass = !isBypass
            NativeAudioBridge.nativeSetBypass(isBypass)
            updateFocusBypassButton()
        }

        binding.swMonitorOut.setOnCheckedChangeListener { _, isChecked ->
            monitorEnabled = isChecked
            NativeAudioBridge.nativeSetMonitorEnabled(isChecked)
        }

        binding.sliderGain.addOnChangeListener { _, value, _ ->
            outputGain = value
            NativeAudioBridge.nativeSetOutputGain(value)
            binding.tvGainLabel.text = "Output Gain: %.1fx".format(value)
        }

        binding.swGuard.setOnCheckedChangeListener { _, isChecked ->
            guardEnabled = isChecked
            if (!isChecked) {
                NativeAudioBridge.nativeSetGuardMuted(false)
                binding.tvGuardStatus.text = "Guard: OFF (always passing VoxLock output)"
            }
        }

        binding.btnAbRecord.setOnClickListener {
            if (abRecording) return@setOnClickListener
            synchronized(abRawBuf) {
                abRawBuf.clear()
                abIsoBuf.clear()
            }
            abRecording = true
            binding.btnAbRecord.isEnabled = false
            binding.tvAbStatus.text = "Recording 6s A/B clip..."
        }

        binding.btnPlayRaw.setOnClickListener { abRawClip?.let { play16kClip(it) } }
        binding.btnPlayIso.setOnClickListener { abIsoClip?.let { play16kClip(it) } }

        binding.btnUnlock.setOnClickListener {
            stopAudioSession()
            voxLockEngine?.releaseLock()
            enrollSamples = null
            selectedFaceId = null
            lipTracker.reset()
            enterPhase(Phase.LOOK)
        }

        binding.btnLab.setOnClickListener {
            if (!modelsReady.get()) {
                Toast.makeText(this, "Models still loading...", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            showingLab = !showingLab
            updatePanelVisibility()
        }

        binding.btnCloseLab.setOnClickListener {
            showingLab = false
            updatePanelVisibility()
        }

        binding.btnRunBench.setOnClickListener {
            runBenchmark()
        }

        binding.btnCopyBench.setOnClickListener {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("MuteIRL Phone Benchmark", binding.tvBenchOutput.text))
            Toast.makeText(this, "Benchmark log copied", Toast.LENGTH_SHORT).show()
        }
    }

    private fun initModelsInBackground() {
        lifecycleScope.launch(Dispatchers.IO) {
            val paths = ModelInstaller.ensureInstalled(applicationContext) { msg ->
                launch(Dispatchers.Main) { binding.tvSubtitle.text = msg }
            }
            installedPaths = paths
            val guard = EcapaGuard(paths.ecapaOnnx, paths.fbankBin)
            val vox = VoxLockEngine(paths.enrollOnnx, paths.chunkInt8Onnx, cacheDir)
            ecapaGuard = guard
            voxLockEngine = vox
            modelsReady.set(true)
            withContext(Dispatchers.Main) {
                binding.tvSubtitle.text = "On-device AI ready (VoxLock int8 + ECAPA)"
                refreshRoutingBanner()
            }
        }
    }

    private fun requestPermissionsIfNeeded() {
        val needed = arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            startCameraIfNeeded()
        } else {
            permLauncher.launch(missing.toTypedArray())
        }
    }

    private fun startCameraIfNeeded() {
        if (phase != Phase.LOOK && phase != Phase.LOCKING) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            cameraProvider = future.get()
            bindCamera()
        }, ContextCompat.getMainExecutor(this))
    }

    @OptIn(ExperimentalGetImage::class)
    private fun bindCamera() {
        val provider = cameraProvider ?: return
        if (phase != Phase.LOOK && phase != Phase.LOCKING) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            return
        }

        val selector = if (useFrontCamera) {
            CameraSelector.DEFAULT_FRONT_CAMERA
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }

        val preview = Preview.Builder().build().also {
            it.surfaceProvider = binding.previewView.surfaceProvider
        }

        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        analysis.setAnalyzer(cameraExecutor) { imageProxy ->
            val mediaImage = imageProxy.image
            if (mediaImage == null) {
                imageProxy.close()
                return@setAnalyzer
            }
            val rot = imageProxy.imageInfo.rotationDegrees
            val uprightW = if (rot == 90 || rot == 270) imageProxy.height else imageProxy.width
            val uprightH = if (rot == 90 || rot == 270) imageProxy.width else imageProxy.height
            val inputImage = InputImage.fromMediaImage(mediaImage, rot)

            faceDetector.process(inputImage)
                .addOnSuccessListener { faces ->
                    val report = lipTracker.processFaces(faces, uprightW, uprightH, selectedFaceId)
                    latestGateState.set(report.gateState)
                    if (report.gateState == LipActivityTracker.GateState.TARGET_ALONE) {
                        lastTargetTalkingMs = System.currentTimeMillis()
                    }
                    binding.faceOverlay.update(report, useFrontCamera, selectedFaceId)
                }
                .addOnCompleteListener {
                    imageProxy.close()
                }
        }

        try {
            provider.unbindAll()
            provider.bindToLifecycle(this, selector, preview, analysis)
        } catch (e: Exception) {
            binding.tvCameraPrompt.text = "Camera unavailable: ${e.message} (use Quick 3s Lock)"
        }
    }

    private fun startLockCapture(useLipGate: Boolean) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissionsIfNeeded()
            return
        }
        stopAudioSession()
        enterPhase(Phase.LOCKING)

        val routing = NativeAudioBridge.detectRouting(this)
        if (!NativeAudioBridge.nativeStart(routing.inputDeviceId, routing.outputDeviceId)) {
            Toast.makeText(this, "Failed to start Oboe audio", Toast.LENGTH_LONG).show()
            enterPhase(Phase.LOOK)
            return
        }
        NativeAudioBridge.nativeSetMonitorEnabled(false) // silent during lock

        val targetSamples = 48_000 // 3.0 s @ 16 kHz
        val collected = ArrayList<Float>(targetSamples + 1024)
        val chunkBuf = FloatArray(640) // 40 ms

        audioWorkerJob = lifecycleScope.launch(Dispatchers.IO) {
            while (isActive && collected.size < targetSamples) {
                val got = NativeAudioBridge.nativeReadCaptured16k(chunkBuf, 640)
                if (got <= 0) {
                    delay(8)
                    continue
                }
                val chunk = if (got == 640) chunkBuf else chunkBuf.copyOf(got)
                val rms = EcapaGuard.computeRms(chunk)
                val now = System.currentTimeMillis()

                var accept = false
                var statusMsg = ""
                if (useLipGate) {
                    val gate = latestGateState.get()
                    val recentTalk = (now - lastTargetTalkingMs) < 220L
                    when {
                        gate == LipActivityTracker.GateState.OTHER_TALKING -> {
                            statusMsg = "Other face speaking — pausing lock..."
                        }
                        gate == LipActivityTracker.GateState.NO_TARGET_FACE -> {
                            statusMsg = "Target face lost — keep face in frame..."
                        }
                        (gate == LipActivityTracker.GateState.TARGET_ALONE || recentTalk) && rms >= 0.005f -> {
                            accept = true
                            statusMsg = "Target speaking alone — capturing voice..."
                        }
                        rms < 0.005f -> {
                            statusMsg = "Waiting for them to speak..."
                        }
                        else -> {
                            statusMsg = "Waiting for lip activity..."
                        }
                    }
                } else {
                    if (rms >= 0.005f) {
                        accept = true
                        statusMsg = "Audio-only lock: capturing speech..."
                    } else {
                        statusMsg = "Speak near microphone..."
                    }
                }

                if (accept) {
                    for (s in chunk) collected.add(s)
                }

                val pct = min(100, (collected.size * 100) / targetSamples)
                val sec = collected.size / 16000.0
                withContext(Dispatchers.Main) {
                    binding.tvLockStatus.text = statusMsg
                    binding.progressLock.progress = pct
                    binding.tvLockHint.text = "%.1f / 3.0 s clean sample captured".format(sec)
                }
            }

            withContext(Dispatchers.Main) {
                NativeAudioBridge.nativeStop()
                if (collected.size >= targetSamples) {
                    enrollSamples = collected.subList(0, targetSamples).toFloatArray()
                    enterPhase(Phase.CONFIRM)
                } else {
                    enterPhase(Phase.LOOK)
                }
            }
        }
    }

    private fun confirmAndStartListen(clip: FloatArray) {
        binding.btnConfirmLock.isEnabled = false
        binding.tvSubtitle.text = "Enrolling speaker & building guard voiceprint..."

        lifecycleScope.launch(Dispatchers.IO) {
            val enrollMs = voxLockEngine?.lockSpeaker(clip, numThreads = 2) ?: 0L
            ecapaGuard?.setReferenceFromAudio(clip)
            withContext(Dispatchers.Main) {
                binding.btnConfirmLock.isEnabled = true
                binding.tvSubtitle.text = "Locked in ${enrollMs} ms (sample deleted from disk)"
                enterPhase(Phase.LISTEN)
                startListenPipeline()
            }
        }
    }

    private fun startListenPipeline() {
        // Turn camera OFF during Listen mode
        cameraProvider?.unbindAll()
        binding.faceOverlay.clear()

        stopAudioSession()
        val routing = refreshRoutingBanner()
        if (!NativeAudioBridge.nativeStart(routing.inputDeviceId, routing.outputDeviceId)) {
            Toast.makeText(this, "Failed to start Oboe audio", Toast.LENGTH_LONG).show()
            return
        }

        // Default safety: if no wired earphones, keep monitor muted initially or warn loudly
        monitorEnabled = routing.wiredOutputConnected
        binding.swMonitorOut.isChecked = monitorEnabled
        NativeAudioBridge.nativeSetMonitorEnabled(monitorEnabled)
        NativeAudioBridge.nativeSetBypass(isBypass)
        NativeAudioBridge.nativeSetOutputGain(outputGain)
        NativeAudioBridge.nativeSetGuardMuted(false)
        updateFocusBypassButton()

        guardRingPos = 0
        guardSampleCounter = 0

        val chunkBuf = FloatArray(640) // 40 ms @ 16 kHz
        audioWorkerJob = lifecycleScope.launch(Dispatchers.IO) {
            while (isActive) {
                val avail = NativeAudioBridge.nativeGetAvailable16k()
                if (avail < 640) {
                    delay(4)
                    continue
                }
                val got = NativeAudioBridge.nativeReadCaptured16k(chunkBuf, 640)
                if (got <= 0) continue

                val inChunk = if (got == 640) chunkBuf else chunkBuf.copyOf(got)
                val t0 = System.nanoTime()
                val outChunk = voxLockEngine?.processChunk(inChunk) ?: inChunk
                latestChunkMs = (System.nanoTime() - t0) / 1e6

                NativeAudioBridge.nativeWriteProcessed16k(outChunk, outChunk.size)

                // Feed A/B recorder if active
                if (abRecording) {
                    var done = false
                    synchronized(abRawBuf) {
                        val n = min(inChunk.size, outChunk.size)
                        for (i in 0 until n) {
                            if (abRawBuf.size < 96_000) {
                                abRawBuf.add(inChunk[i])
                                abIsoBuf.add(outChunk[i])
                            }
                        }
                        if (abRawBuf.size >= 96_000) {
                            abRawClip = abRawBuf.toFloatArray()
                            abIsoClip = abIsoBuf.toFloatArray()
                            abRecording = false
                            done = true
                        }
                    }
                    if (done) {
                        withContext(Dispatchers.Main) {
                            binding.btnAbRecord.isEnabled = true
                            binding.btnPlayRaw.isEnabled = true
                            binding.btnPlayIso.isEnabled = true
                            binding.tvAbStatus.text = "6 s A/B clip ready — tap Play Raw vs Play Isolated."
                        }
                    }
                }

                // Feed ECAPA Guard ring (pre-fade extracted output)
                for (s in outChunk) {
                    guardRing[guardRingPos] = s
                    guardRingPos = (guardRingPos + 1) % guardRing.size
                    guardSampleCounter++
                }

                // Evaluate ECAPA every 0.5s (8,000 samples) after at least 1.5s buffered
                if (guardEnabled && guardSampleCounter >= 8_000) {
                    guardSampleCounter = 0
                    val win = FloatArray(guardRing.size)
                    val p = guardRingPos
                    val tailLen = guardRing.size - p
                    System.arraycopy(guardRing, p, win, 0, tailLen)
                    System.arraycopy(guardRing, 0, win, tailLen, p)

                    val upd = ecapaGuard?.evaluateWindow(win)
                    if (upd != null) {
                        NativeAudioBridge.nativeSetGuardMuted(upd.muted)
                        withContext(Dispatchers.Main) {
                            binding.tvGuardStatus.text = when {
                                !upd.speechActive -> "Guard: Silence / pause (cos med=${upd.medianCosine?.let { "%.2f".format(it) } ?: "--"})"
                                upd.muted -> "Guard: MUTED WRONG VOICE (cos=${"%.2f".format(upd.rawCosine)}, med=${"%.2f".format(upd.medianCosine)})"
                                else -> "Guard: LOCKED TARGET (cos=${"%.2f".format(upd.rawCosine)}, med=${"%.2f".format(upd.medianCosine)})"
                            }
                            binding.tvGuardStatus.setTextColor(
                                ContextCompat.getColor(
                                    this@MainActivity,
                                    if (upd.muted) R.color.red_alert else R.color.teal_primary
                                )
                            )
                        }
                    }
                }
            }
        }

        uiTickerJob = lifecycleScope.launch {
            while (isActive) {
                binding.tvTelemetry.text =
                    "${NativeAudioBridge.nativeGetTelemetry()}\nchunk_int8=${"%.1f".format(latestChunkMs)} ms (budget 40.0 ms)"
                delay(500)
            }
        }
    }

    private fun stopAudioSession() {
        audioWorkerJob?.cancel()
        audioWorkerJob = null
        uiTickerJob?.cancel()
        uiTickerJob = null
        NativeAudioBridge.nativeStop()
    }

    private fun enterPhase(newPhase: Phase) {
        phase = newPhase
        updatePanelVisibility()
        when (newPhase) {
            Phase.LOOK -> {
                binding.lockProgressBox.visibility = View.GONE
                binding.cameraControls.visibility = View.VISIBLE
                binding.tvCameraPrompt.text = "1. LOOK: Point at speaker and tap their face"
                refreshRoutingBanner()
                startCameraIfNeeded()
            }
            Phase.LOCKING -> {
                binding.lockProgressBox.visibility = View.VISIBLE
                binding.cameraControls.visibility = View.GONE
                binding.tvCameraPrompt.text = "2. LOCK: Hold steady for 3 s clean voice"
                binding.progressLock.progress = 0
            }
            Phase.CONFIRM -> {
                cameraProvider?.unbindAll()
                binding.tvConfirmDetails.text =
                    "Captured 3.0 s sample (48,000 samples @ 16 kHz). Play to verify it's the right speaker."
            }
            Phase.LISTEN -> {
                // Camera unbound inside startListenPipeline()
            }
        }
    }

    private fun updatePanelVisibility() {
        binding.panelCamera.visibility =
            if (!showingLab && (phase == Phase.LOOK || phase == Phase.LOCKING)) View.VISIBLE else View.GONE
        binding.panelConfirm.visibility =
            if (!showingLab && phase == Phase.CONFIRM) View.VISIBLE else View.GONE
        binding.panelListen.visibility =
            if (!showingLab && phase == Phase.LISTEN) View.VISIBLE else View.GONE
        binding.panelLab.visibility = if (showingLab) View.VISIBLE else View.GONE
    }

    private fun updateFocusBypassButton() {
        if (isBypass) {
            binding.btnFocusBypass.text = "BYPASS: RAW MIC (Tap to Focus)"
            binding.btnFocusBypass.setBackgroundColor(ContextCompat.getColor(this, R.color.amber_warn))
        } else {
            binding.btnFocusBypass.text = "3. FOCUS ON (Tap for Bypass)"
            binding.btnFocusBypass.setBackgroundColor(ContextCompat.getColor(this, R.color.teal_primary))
        }
    }

    private fun refreshRoutingBanner(): NativeAudioBridge.AudioRouting {
        val r = NativeAudioBridge.detectRouting(this)
        binding.tvRoutingCamera.text = "Mic: ${r.inputLabel} | Out: ${r.outputLabel}"
        if (r.wiredOutputConnected) {
            binding.tvWiredWarning.text = "Camera OFF • Wired earphones active (${r.outputLabel})"
            binding.tvWiredWarning.setTextColor(ContextCompat.getColor(this, R.color.teal_primary))
        } else {
            binding.tvWiredWarning.text =
                "No wired earphones detected — earphone output muted by default to avoid mic feedback. Plug in wired earphones or toggle 'Live Earphone Output'."
            binding.tvWiredWarning.setTextColor(ContextCompat.getColor(this, R.color.amber_warn))
        }
        return r
    }

    private fun play16kClip(samples: FloatArray) {
        previewPlayerJob?.cancel()
        previewPlayerJob = lifecycleScope.launch(Dispatchers.IO) {
            val pcm = ShortArray(samples.size) { i ->
                val v = max(-1.0f, min(1.0f, samples[i]))
                (v * 32767.0f).toInt().toShort()
            }
            val bufBytes = pcm.size * 2
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(16000)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(max(4096, bufBytes))
                .setTransferMode(AudioTrack.MODE_STATIC)
                .build()
            track.write(pcm, 0, pcm.size)
            track.play()
            delay((samples.size / 16L) + 150L)
            track.stop()
            track.release()
        }
    }

    private fun runBenchmark() {
        val paths = installedPaths ?: return
        val guard = ecapaGuard ?: return

        stopAudioSession()
        binding.btnRunBench.isEnabled = false
        binding.tvBenchOutput.text = "Running on-phone benchmark (please wait ~15s)..."

        lifecycleScope.launch(Dispatchers.IO) {
            // Briefly open Oboe so telemetry measures real hardware burst size
            val routing = NativeAudioBridge.detectRouting(this@MainActivity)
            val oboeOk = NativeAudioBridge.nativeStart(routing.inputDeviceId, routing.outputDeviceId)
            val report = try {
                PhoneBenchmark.runFullBenchmark(paths, guard) { status ->
                    launch(Dispatchers.Main) { binding.tvBenchOutput.text = status }
                }
            } finally {
                if (oboeOk) NativeAudioBridge.nativeStop()
            }

            withContext(Dispatchers.Main) {
                binding.tvBenchOutput.text = report
                binding.btnRunBench.isEnabled = true
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopAudioSession()
        cameraExecutor.shutdown()
        faceDetector.close()
        voxLockEngine?.close()
        ecapaGuard?.close()
    }
}
