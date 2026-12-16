package com.muteirl.app.audio

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager

object NativeAudioBridge {
    init {
        System.loadLibrary("muteirl_native")
    }

    external fun nativeStart(inputDeviceId: Int, outputDeviceId: Int): Boolean
    external fun nativeStop()
    external fun nativeGetAvailable16k(): Int
    external fun nativeReadCaptured16k(dst: FloatArray, maxSamples: Int): Int
    external fun nativeWriteProcessed16k(src: FloatArray, numSamples: Int)
    external fun nativeClearPlayback()
    external fun nativeSetBypass(bypass: Boolean)
    external fun nativeSetMonitorEnabled(enabled: Boolean)
    external fun nativeSetGuardMuted(muted: Boolean)
    external fun nativeSetOutputGain(gain: Float)
    external fun nativeGetTelemetry(): String
    external fun nativeGetEstimatedIoLatencyMs(): Float
    external fun nativeComputeFbank80(audio16k: FloatArray, filterbank201x80: FloatArray): FloatArray?

    data class AudioRouting(
        val inputDeviceId: Int,
        val inputLabel: String,
        val outputDeviceId: Int,
        val outputLabel: String,
        val wiredOutputConnected: Boolean,
    )

    fun detectRouting(context: Context): AudioRouting {
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val inputs = am.getDevices(AudioManager.GET_DEVICES_INPUTS)
        val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)

        // Prefer built-in mic facing the room rather than an inline headset mic
        val builtInMic = inputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }
            ?: inputs.firstOrNull()

        val wiredOut = outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_USB_DEVICE
        }
        val selectedOut = wiredOut ?: outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
        } ?: outputs.firstOrNull()

        return AudioRouting(
            inputDeviceId = builtInMic?.id ?: 0,
            inputLabel = builtInMic?.let { "${it.productName} (type=${it.type})" } ?: "Default Mic",
            outputDeviceId = selectedOut?.id ?: 0,
            outputLabel = selectedOut?.let { "${it.productName} (type=${it.type})" } ?: "Default Out",
            wiredOutputConnected = wiredOut != null,
        )
    }
}
