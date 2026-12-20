package com.muteirl.app

import com.muteirl.app.audio.WavIo
import com.muteirl.app.ml.EcapaGuard
import com.muteirl.app.ml.PhoneBenchmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.sin

class WavAndSiSdrTest {
    @Test
    fun wavRoundTripPreservesSamples() {
        val sr = 16000
        val src = FloatArray(sr) { i -> (0.5 * sin(2.0 * Math.PI * 440.0 * i / sr)).toFloat() }
        val tmp = File.createTempFile("muteirl_test_", ".wav")
        try {
            WavIo.writePcm16Mono(tmp, src, sr)
            val read = WavIo.readMono(tmp)
            assertEquals(sr, read.sampleRate)
            assertEquals(src.size, read.samples.size)
            val sdr = PhoneBenchmark.siSdr(read.samples, src)
            assertTrue("Expected > 70 dB PCM16 round-trip SI-SDR, got $sdr", sdr > 70.0)
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun siSdrIsScaleInvariantAndPenalizesNoise() {
        val sr = 16000
        val ref = FloatArray(sr) { i -> (0.4 * sin(2.0 * Math.PI * 300.0 * i / sr)).toFloat() }
        val scaled = FloatArray(sr) { i -> ref[i] * -2.0f }
        val scaledSdr = PhoneBenchmark.siSdr(scaled, ref)
        assertTrue("Expected scale-invariant SI-SDR > 90 dB, got $scaledSdr", scaledSdr > 90.0)

        val ortho = FloatArray(sr) { i -> (0.4 * sin(2.0 * Math.PI * 900.0 * i / sr)).toFloat() }
        val orthoSdr = PhoneBenchmark.siSdr(ortho, ref)
        assertTrue("Expected orthogonal tone SI-SDR < -20 dB, got $orthoSdr", orthoSdr < -20.0)
    }

    @Test
    fun ecapaMathHelpersMatchExpectedValues() {
        val emptyRms = EcapaGuard.computeRms(FloatArray(0))
        assertEquals(0f, emptyRms, 1e-6f)

        val unit = floatArrayOf(0.5f, -0.5f, 0.5f, -0.5f)
        assertEquals(0.5f, EcapaGuard.computeRms(unit), 1e-5f)

        val a = floatArrayOf(1f, 0f, 0f)
        val b = floatArrayOf(0.6f, 0.8f, 0f)
        assertTrue(abs(EcapaGuard.dot(a, b) - 0.6f) < 1e-6f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun wavReadRejectsTooSmallFile() {
        val tmp = File.createTempFile("muteirl_bad_", ".wav")
        try {
            tmp.writeBytes(ByteArray(12))
            WavIo.readMono(tmp)
        } finally {
            tmp.delete()
        }
    }
}
