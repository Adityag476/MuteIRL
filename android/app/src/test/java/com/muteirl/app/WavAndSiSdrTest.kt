package com.muteirl.app

import com.muteirl.app.audio.WavIo
import com.muteirl.app.ml.PhoneBenchmark
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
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
}
