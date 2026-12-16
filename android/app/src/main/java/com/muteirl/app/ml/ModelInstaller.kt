package com.muteirl.app.ml

import android.content.Context
import java.io.File
import java.io.FileOutputStream

object ModelInstaller {
    data class InstalledPaths(
        val enrollOnnx: File,
        val chunkInt8Onnx: File,
        val ecapaOnnx: File,
        val fbankBin: File,
        val selfTestDir: File,
    )

    private val assetFiles = listOf(
        "voxlock/enroll.onnx",
        "voxlock/chunk_int8.onnx",
        "ecapa/ecapa_tdnn.onnx",
        "ecapa/fbank_filterbank.bin",
        "selftest/sample.wav",
        "selftest/mixture.wav",
        "selftest/isolated.wav",
        "selftest/target_absent_in.wav",
    )

    fun ensureInstalled(context: Context, onProgress: (String) -> Unit): InstalledPaths {
        val base = File(context.filesDir, "models_v2")
        for (rel in assetFiles) {
            val dst = File(base, rel)
            val expectedLen = runCatching {
                context.assets.openFd(rel).use { it.length }
            }.getOrDefault(-1L)

            if (!dst.exists() || (expectedLen > 0 && dst.length() != expectedLen)) {
                onProgress("Preparing $rel...")
                dst.parentFile?.mkdirs()
                val tmp = File(dst.parentFile, dst.name + ".tmp")
                context.assets.open(rel).use { input ->
                    FileOutputStream(tmp).use { output ->
                        val buf = ByteArray(1024 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                        }
                    }
                }
                if (dst.exists()) dst.delete()
                tmp.renameTo(dst)
            }
        }
        return InstalledPaths(
            enrollOnnx = File(base, "voxlock/enroll.onnx"),
            chunkInt8Onnx = File(base, "voxlock/chunk_int8.onnx"),
            ecapaOnnx = File(base, "ecapa/ecapa_tdnn.onnx"),
            fbankBin = File(base, "ecapa/fbank_filterbank.bin"),
            selfTestDir = File(base, "selftest"),
        )
    }
}
