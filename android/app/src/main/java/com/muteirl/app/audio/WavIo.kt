package com.muteirl.app.audio

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

object WavIo {
    data class WavAudio(val samples: FloatArray, val sampleRate: Int)

    fun writePcm16Mono(file: File, samples: FloatArray, sampleRate: Int = 16000) {
        val dataBytes = samples.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put("RIFF".toByteArray(Charsets.US_ASCII))
        header.putInt(36 + dataBytes)
        header.put("WAVE".toByteArray(Charsets.US_ASCII))
        header.put("fmt ".toByteArray(Charsets.US_ASCII))
        header.putInt(16) // PCM fmt chunk size
        header.putShort(1) // PCM
        header.putShort(1) // Mono
        header.putInt(sampleRate)
        header.putInt(sampleRate * 2)
        header.putShort(2)
        header.putShort(16)
        header.put("data".toByteArray(Charsets.US_ASCII))
        header.putInt(dataBytes)

        val pcmBuf = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) {
            val clamped = max(-1.0f, min(1.0f, s))
            pcmBuf.putShort((clamped * 32767.0f).toInt().toShort())
        }

        BufferedOutputStream(FileOutputStream(file)).use { out ->
            out.write(header.array())
            out.write(pcmBuf.array())
        }
    }

    fun readMono(file: File): WavAudio {
        val bytes = BufferedInputStream(FileInputStream(file)).use { it.readBytes() }
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(bytes.size >= 44) { "WAV too small: ${file.name}" }

        var pos = 12
        var audioFormat = 1
        var channels = 1
        var sampleRate = 16000
        var bitsPerSample = 16
        var dataOffset = -1
        var dataSize = 0

        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4, Charsets.US_ASCII)
            val chunkSize = bb.getInt(pos + 4)
            val chunkStart = pos + 8
            if (id == "fmt ") {
                audioFormat = bb.getShort(chunkStart).toInt() and 0xFFFF
                channels = bb.getShort(chunkStart + 2).toInt() and 0xFFFF
                sampleRate = bb.getInt(chunkStart + 4)
                bitsPerSample = bb.getShort(chunkStart + 14).toInt() and 0xFFFF
            } else if (id == "data") {
                dataOffset = chunkStart
                dataSize = min(chunkSize, bytes.size - chunkStart)
                break
            }
            pos = chunkStart + chunkSize + (chunkSize and 1)
        }

        require(dataOffset >= 0) { "No data chunk in ${file.name}" }
        val bytesPerSample = bitsPerSample / 8
        val frameCount = dataSize / (channels * bytesPerSample)
        val out = FloatArray(frameCount)

        var idx = dataOffset
        for (i in 0 until frameCount) {
            var acc = 0.0f
            for (c in 0 until channels) {
                val sample = when {
                    audioFormat == 3 && bitsPerSample == 32 -> bb.getFloat(idx)
                    audioFormat == 1 && bitsPerSample == 16 -> bb.getShort(idx) / 32768.0f
                    audioFormat == 1 && bitsPerSample == 32 -> bb.getInt(idx) / 2147483648.0f
                    else -> error("Unsupported WAV format=$audioFormat bits=$bitsPerSample")
                }
                acc += sample
                idx += bytesPerSample
            }
            out[i] = acc / channels
        }
        return WavAudio(out, sampleRate)
    }
}
