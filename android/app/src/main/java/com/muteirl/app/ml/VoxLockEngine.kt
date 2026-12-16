package com.muteirl.app.ml

import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserVoxLockModelConfig
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiser
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiserConfig
import com.muteirl.app.audio.WavIo
import java.io.File

class VoxLockEngine(
    private val enrollOnnx: File,
    private val chunkOnnx: File,
    private val cacheDir: File,
) : AutoCloseable {

    private var denoiser: OnlineSpeechDenoiser? = null
    private val lock = Any()

    /**
     * Enrolls on the provided 16 kHz mono samples (must be >= 3.0 s = 48,000 samples).
     * Writes a temporary private WAV for sherpa-onnx, creates the native denoiser,
     * and deletes the WAV immediately after loading.
     */
    fun lockSpeaker(sample16k: FloatArray, numThreads: Int = 2): Long {
        require(sample16k.size >= 48_000) {
            "Voice sample too short (${sample16k.size} samples < 48000)"
        }
        val tmpWav = File(cacheDir, "muteirl_lock_tmp.wav")
        val t0 = System.nanoTime()
        try {
            WavIo.writePcm16Mono(tmpWav, sample16k, 16000)
            val cfg = OnlineSpeechDenoiserConfig(
                model = OfflineSpeechDenoiserModelConfig(
                    voxlock = OfflineSpeechDenoiserVoxLockModelConfig(
                        enrollModel = enrollOnnx.absolutePath,
                        chunkModel = chunkOnnx.absolutePath,
                        voiceSample = tmpWav.absolutePath,
                    ),
                    numThreads = numThreads,
                    debug = false,
                    provider = "cpu",
                )
            )
            val newDenoiser = OnlineSpeechDenoiser(config = cfg)
            synchronized(lock) {
                denoiser?.release()
                denoiser = newDenoiser
            }
            return (System.nanoTime() - t0) / 1_000_000L
        } finally {
            if (tmpWav.exists()) {
                tmpWav.delete()
            }
        }
    }

    fun processChunk(samples16k: FloatArray): FloatArray {
        synchronized(lock) {
            val d = denoiser ?: return samples16k
            return d.run(samples16k, 16000).samples
        }
    }

    fun resetStream() {
        synchronized(lock) {
            denoiser?.reset()
        }
    }

    fun releaseLock() {
        synchronized(lock) {
            denoiser?.release()
            denoiser = null
        }
    }

    override fun close() {
        releaseLock()
    }
}
