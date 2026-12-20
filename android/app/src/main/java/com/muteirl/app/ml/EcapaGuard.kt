package com.muteirl.app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.muteirl.app.audio.NativeAudioBridge
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.sqrt

class EcapaGuard(ecapaOnnx: File, fbankBin: File) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val filterbank: FloatArray

    private val lock = Any()
    private val recentScores = ArrayDeque<Float>(5)
    private var refEmbedding: FloatArray? = null
    private var muted = false
    private var muteThreshold = 0.21f
    private var unmuteThreshold = 0.26f

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
        }
        session = env.createSession(ecapaOnnx.absolutePath, opts)
        inputName = session.inputNames.first()

        val raw = fbankBin.readBytes()
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        filterbank = FloatArray(raw.size / 4) { bb.getFloat() }
    }

    fun setThresholds(mute: Float, unmute: Float) {
        synchronized(lock) {
            muteThreshold = mute
            unmuteThreshold = unmute
        }
    }

    fun setReferenceFromAudio(audio16k: FloatArray): FloatArray {
        val emb = embed(audio16k)
        synchronized(lock) {
            refEmbedding = emb
            recentScores.clear()
            muted = false
        }
        return emb
    }

    fun restoreReferenceEmbedding(embedding: FloatArray) {
        synchronized(lock) {
            refEmbedding = embedding.copyOf()
            recentScores.clear()
            muted = false
        }
    }

    fun snapshotReferenceEmbedding(): FloatArray? {
        synchronized(lock) {
            return refEmbedding?.copyOf()
        }
    }

    fun resetState() {
        synchronized(lock) {
            recentScores.clear()
            muted = false
        }
    }

    fun embed(audio16k: FloatArray): FloatArray {
        val fbank = NativeAudioBridge.nativeComputeFbank80(audio16k, filterbank)
            ?: error("Fbank80 failed")
        val nFrames = fbank.size / 80
        val shape = longArrayOf(1L, nFrames.toLong(), 80L)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(fbank), shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                val outVal = results[0].value
                val rawVec = when (outVal) {
                    is Array<*> -> (outVal[0] as FloatArray)
                    is FloatArray -> outVal
                    else -> error("Unexpected ECAPA output type: ${outVal?.javaClass}")
                }
                return l2Normalize(rawVec)
            }
        }
    }

    data class GuardUpdate(
        val speechActive: Boolean,
        val rawCosine: Float?,
        val medianCosine: Float?,
        val muted: Boolean,
        val rms: Float,
    )

    fun evaluateWindow(window16k: FloatArray): GuardUpdate {
        val ref = synchronized(lock) { refEmbedding }
            ?: return GuardUpdate(false, null, null, false, 0f)
        val rms = computeRms(window16k)
        // Energy speech gate: skip pauses so silence doesn't false-mute
        if (rms < 0.008f) {
            return synchronized(lock) {
                GuardUpdate(false, null, currentMedian(), muted, rms)
            }
        }

        val cur = embed(window16k)
        val cos = dot(cur, ref)
        return synchronized(lock) {
            if (recentScores.size >= 3) recentScores.removeFirst()
            recentScores.addLast(cos)

            val med = currentMedian() ?: cos
            if (recentScores.size >= 2) {
                if (!muted && med < muteThreshold) {
                    muted = true
                } else if (muted && med >= unmuteThreshold) {
                    muted = false
                }
            }
            GuardUpdate(true, cos, med, muted, rms)
        }
    }

    fun cosineSimilarity(audio16k: FloatArray): Float {
        val ref = synchronized(lock) { refEmbedding } ?: return 0f
        return dot(embed(audio16k), ref)
    }

    private fun currentMedian(): Float? {
        if (recentScores.isEmpty()) return null
        val sorted = recentScores.sorted()
        return sorted[sorted.size / 2]
    }

    override fun close() {
        session.close()
    }

    companion object {
        fun computeRms(x: FloatArray): Float {
            if (x.isEmpty()) return 0f
            var acc = 0.0
            for (v in x) acc += v * v
            return sqrt(acc / x.size).toFloat()
        }

        fun dot(a: FloatArray, b: FloatArray): Float {
            var acc = 0.0
            for (i in a.indices) acc += a[i] * b[i]
            return acc.toFloat()
        }

        private fun l2Normalize(v: FloatArray): FloatArray {
            var norm2 = 0.0
            for (x in v) norm2 += x * x
            val inv = (1.0 / (sqrt(norm2) + 1e-12)).toFloat()
            return FloatArray(v.size) { v[it] * inv }
        }
    }
}
