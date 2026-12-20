package com.muteirl.app.ml

import android.os.Build
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserVoxLockModelConfig
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiser
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiserConfig
import com.muteirl.app.audio.NativeAudioBridge
import com.muteirl.app.audio.WavIo
import java.io.File
import kotlin.math.log10
import kotlin.math.min

object PhoneBenchmark {

    fun runFullBenchmark(
        paths: ModelInstaller.InstalledPaths,
        ecapaGuard: EcapaGuard,
        onStatus: (String) -> Unit,
    ): String {
        val sampleWav = File(paths.selfTestDir, "sample.wav")
        val mixWav = File(paths.selfTestDir, "mixture.wav")
        val goldenWav = File(paths.selfTestDir, "isolated.wav")
        val interfWav = File(paths.selfTestDir, "target_absent_in.wav")

        val sample = WavIo.readMono(sampleWav).samples
        val mix = WavIo.readMono(mixWav).samples
        val golden = WavIo.readMono(goldenWav).samples
        val interf = WavIo.readMono(interfWav).samples

        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else Build.BOARD
        val sb = StringBuilder()
        sb.appendLine("=== MuteIRL Phone Benchmark ===")
        sb.appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.HARDWARE} / $soc)")
        sb.appendLine("ABI: ${Build.SUPPORTED_ABIS.joinToString(",")} | Provider: cpu")
        sb.appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
        sb.appendLine("Audio: ${NativeAudioBridge.nativeGetTelemetry()}")
        sb.appendLine()

        val chunk40 = 640
        for (threads in listOf(1, 2, 4)) {
            onStatus("Benchmarking VoxLock int8 ($threads threads, 40 ms chunks)...")
            val tEnroll0 = System.nanoTime()
            val cfg = OnlineSpeechDenoiserConfig(
                model = OfflineSpeechDenoiserModelConfig(
                    voxlock = OfflineSpeechDenoiserVoxLockModelConfig(
                        enrollModel = paths.enrollOnnx.absolutePath,
                        chunkModel = paths.chunkInt8Onnx.absolutePath,
                        voiceSample = sampleWav.absolutePath,
                    ),
                    numThreads = threads,
                    debug = false,
                    provider = "cpu",
                )
            )
            val denoiser = OnlineSpeechDenoiser(config = cfg)
            val enrollMs = (System.nanoTime() - tEnroll0) / 1e6

            val timesMs = ArrayList<Double>(mix.size / chunk40 + 4)
            val outList = ArrayList<Float>(mix.size + 1024)
            var idx = 0
            while (idx < mix.size) {
                val end = min(idx + chunk40, mix.size)
                val chunk = mix.copyOfRange(idx, end)
                val t0 = System.nanoTime()
                val res = denoiser.run(chunk, 16000).samples
                val dt = (System.nanoTime() - t0) / 1e6
                if (end - idx == chunk40) {
                    timesMs.add(dt)
                }
                for (v in res) outList.add(v)
                idx = end
            }
            val flushed = denoiser.flush().samples
            for (v in flushed) outList.add(v)
            denoiser.release()

            // Drop first 5 warmup chunks for steady-state latency
            val steady = if (timesMs.size > 10) timesMs.drop(5).sorted() else timesMs.sorted()
            val p50 = steady[steady.size / 2]
            val p95 = steady[((steady.size - 1) * 0.95).toInt()]
            val rtf50 = p50 / 40.0
            val rtf95 = p95 / 40.0

            val outArr = outList.toFloatArray()
            val parityDb = siSdr(outArr, golden)
            val ioMs = NativeAudioBridge.nativeGetEstimatedIoLatencyMs()
            val estTotalMs = 24.0 + 40.0 + p50 + ioMs

            sb.appendLine("[VoxLock int8 | ${threads}T | 40 ms]")
            sb.appendLine("  enroll: %.1f ms".format(enrollMs))
            sb.appendLine("  p50: %.2f ms (RTF %.3f) | p95: %.2f ms (RTF %.3f)".format(p50, rtf50, p95, rtf95))
            sb.appendLine("  golden parity SI-SDR: %.2f dB (pass >= 30 dB: %s)".format(parityDb, if (parityDb >= 30.0) "PASS" else "FAIL"))
            sb.appendLine("  est mouth-to-ear: %.1f ms (24 alg + 40 chunk + %.1f CPU + %.1f Oboe)".format(estTotalMs, p50, ioMs))
            sb.appendLine()
        }

        // ECAPA Guard speed & separation check
        onStatus("Benchmarking ECAPA-TDNN Guard (1.5 s window)...")
        ecapaGuard.setReferenceFromAudio(sample)
        val winTarget = golden.copyOfRange(0, min(24000, golden.size))
        val winInterf = interf.copyOfRange(0, min(24000, interf.size))

        val tE0 = System.nanoTime()
        val cosTarget = ecapaGuard.cosineSimilarity(winTarget)
        val ecapaMs = (System.nanoTime() - tE0) / 1e6
        val cosInterf = ecapaGuard.cosineSimilarity(winInterf)

        sb.appendLine("[ECAPA-TDNN Identity Guard]")
        sb.appendLine("  1.5 s window time: %.1f ms".format(ecapaMs))
        sb.appendLine("  cos(target FM1 output): %.3f | cos(interferer): %.3f".format(cosTarget, cosInterf))

        return sb.toString()
    }

    fun siSdr(estRaw: FloatArray, refRaw: FloatArray): Double {
        val n = min(estRaw.size, refRaw.size)
        if (n <= 0) return Double.NaN

        var meanE = 0.0
        var meanR = 0.0
        for (i in 0 until n) {
            meanE += estRaw[i]
            meanR += refRaw[i]
        }
        meanE /= n
        meanR /= n

        var dotER = 0.0
        var dotRR = 0.0
        for (i in 0 until n) {
            val e = estRaw[i] - meanE
            val r = refRaw[i] - meanR
            dotER += e * r
            dotRR += r * r
        }
        val scale = dotER / (dotRR + 1e-8)

        var projPow = 0.0
        var noisePow = 0.0
        for (i in 0 until n) {
            val e = estRaw[i] - meanE
            val r = refRaw[i] - meanR
            val proj = scale * r
            val diff = e - proj
            projPow += proj * proj
            noisePow += diff * diff
        }
        return 10.0 * log10((projPow + 1e-8) / (noisePow + 1e-8))
    }
}
