#include <jni.h>
#include <oboe/Oboe.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#define LOG_TAG "MuteIRLNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int kSampleRate48k = 48000;
constexpr int kDecimFactor = 3;
constexpr size_t kRingCapacity = 262144; // ~5.46s @ 48kHz, power of 2

// 15-tap symmetric Hamming-windowed sinc lowpass FIR (fc = 7200 / 48000 = 0.15)
constexpr int kFirTaps = 15;
constexpr float kFirCoeffs[kFirTaps] = {
    -0.004425f, -0.009166f, 0.000000f, 0.032089f, 0.087279f,
     0.151832f,  0.202863f, 0.222656f, 0.202863f, 0.151832f,
     0.087279f,  0.032089f, 0.000000f,-0.009166f,-0.004425f
}; // sum ~= 1.153 -> normalized at init

template <size_t N>
class LockFreeRing {
public:
    static_assert((N & (N - 1)) == 0, "N must be power of 2");

    void clear() {
        read_.store(0, std::memory_order_relaxed);
        write_.store(0, std::memory_order_relaxed);
    }

    size_t availableRead() const {
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t r = read_.load(std::memory_order_relaxed);
        return w - r;
    }

    size_t availableWrite() const {
        return N - availableRead();
    }

    size_t write(const float* src, size_t count) {
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        const size_t freeSpace = N - (w - r);
        const size_t toWrite = std::min(count, freeSpace);
        for (size_t i = 0; i < toWrite; ++i) {
            buf_[(w + i) & (N - 1)] = src[i];
        }
        write_.store(w + toWrite, std::memory_order_release);
        return toWrite;
    }

    size_t read(float* dst, size_t count) {
        const size_t w = write_.load(std::memory_order_acquire);
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t avail = w - r;
        const size_t toRead = std::min(count, avail);
        for (size_t i = 0; i < toRead; ++i) {
            dst[i] = buf_[(r + i) & (N - 1)];
        }
        read_.store(r + toRead, std::memory_order_release);
        return toRead;
    }

private:
    float buf_[N]{};
    std::atomic<size_t> write_{0};
    std::atomic<size_t> read_{0};
};

class MuteIrlAudioEngine : public oboe::AudioStreamDataCallback,
                           public oboe::AudioStreamErrorCallback {
public:
    MuteIrlAudioEngine() {
        float sum = 0.0f;
        for (float c : kFirCoeffs) sum += c;
        for (int i = 0; i < kFirTaps; ++i) firNorm_[i] = kFirCoeffs[i] / sum;
    }

    ~MuteIrlAudioEngine() override {
        stop();
    }

    bool start(int inputDeviceId, int outputDeviceId) {
        stop();
        captureRing_.clear();
        bypassRing_.clear();
        processedRing_.clear();
        std::memset(decimHist_, 0, sizeof(decimHist_));
        decimHistCount_ = 0;
        decimPhase_ = 0;
        upsamplePrev_ = 0.0f;
        captureOverflow_.store(0, std::memory_order_relaxed);
        playbackUnderrun_.store(0, std::memory_order_relaxed);
        inRms_.store(0.0f, std::memory_order_relaxed);
        outRms_.store(0.0f, std::memory_order_relaxed);
        currentGain_ = 0.0f;
        currentBypassMix_ = bypassMode_.load() ? 1.0f : 0.0f;

        // Open Input stream (48kHz mono float low-latency)
        oboe::AudioStreamBuilder inBuilder;
        inBuilder.setDirection(oboe::Direction::Input)
            ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
            ->setSharingMode(oboe::SharingMode::Shared)
            ->setFormat(oboe::AudioFormat::Float)
            ->setChannelCount(oboe::ChannelCount::Mono)
            ->setSampleRate(kSampleRate48k)
            ->setInputPreset(oboe::InputPreset::VoiceRecognition)
            ->setDataCallback(this)
            ->setErrorCallback(this);
        if (inputDeviceId > 0) {
            inBuilder.setDeviceId(inputDeviceId);
        }

        oboe::Result resIn = inBuilder.openStream(inputStream_);
        if (resIn != oboe::Result::OK && inputDeviceId > 0) {
            LOGE("Input open failed on deviceId=%d (%s); retrying default input", inputDeviceId, oboe::convertToText(resIn));
            inBuilder.setDeviceId(oboe::kUnspecified);
            resIn = inBuilder.openStream(inputStream_);
        }
        if (resIn != oboe::Result::OK) {
            LOGE("Failed to open Oboe input stream: %s", oboe::convertToText(resIn));
            return false;
        }

        // Open Output stream (48kHz mono float low-latency)
        oboe::AudioStreamBuilder outBuilder;
        outBuilder.setDirection(oboe::Direction::Output)
            ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
            ->setSharingMode(oboe::SharingMode::Shared)
            ->setFormat(oboe::AudioFormat::Float)
            ->setChannelCount(oboe::ChannelCount::Mono)
            ->setSampleRate(kSampleRate48k)
            ->setUsage(oboe::Usage::Media)
            ->setContentType(oboe::ContentType::Speech)
            ->setDataCallback(this)
            ->setErrorCallback(this);
        if (outputDeviceId > 0) {
            outBuilder.setDeviceId(outputDeviceId);
        }

        oboe::Result resOut = outBuilder.openStream(outputStream_);
        if (resOut != oboe::Result::OK && outputDeviceId > 0) {
            LOGE("Output open failed on deviceId=%d (%s); retrying default output", outputDeviceId, oboe::convertToText(resOut));
            outBuilder.setDeviceId(oboe::kUnspecified);
            resOut = outBuilder.openStream(outputStream_);
        }
        if (resOut != oboe::Result::OK) {
            LOGE("Failed to open Oboe output stream: %s", oboe::convertToText(resOut));
            inputStream_->close();
            inputStream_.reset();
            return false;
        }

        // Set low buffer size (4 bursts = ~8 ms on 96-frame devices) on output for clean USB-C playback
        const int32_t burst = outputStream_->getFramesPerBurst();
        if (burst > 0) {
            outputStream_->setBufferSizeInFrames(burst * 4);
        }

        if (inputStream_->requestStart() != oboe::Result::OK ||
            outputStream_->requestStart() != oboe::Result::OK) {
            LOGE("Failed to start Oboe streams");
            stop();
            return false;
        }

        running_.store(true, std::memory_order_release);
        LOGI("Oboe started: inSR=%d burst=%d api=%s | outSR=%d burst=%d api=%s",
             inputStream_->getSampleRate(), inputStream_->getFramesPerBurst(),
             oboe::convertToText(inputStream_->getAudioApi()),
             outputStream_->getSampleRate(), outputStream_->getFramesPerBurst(),
             oboe::convertToText(outputStream_->getAudioApi()));
        return true;
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (outputStream_) {
            outputStream_->requestStop();
            outputStream_->close();
            outputStream_.reset();
        }
        if (inputStream_) {
            inputStream_->requestStop();
            inputStream_->close();
            inputStream_.reset();
        }
    }

    oboe::DataCallbackResult onAudioReady(
        oboe::AudioStream* stream,
        void* audioData,
        int32_t numFrames) override {
        auto* buf = static_cast<float*>(audioData);

        if (stream == inputStream_.get()) {
            double sq = 0.0;
            for (int32_t i = 0; i < numFrames; ++i) {
                const float s = buf[i];
                sq += static_cast<double>(s) * s;
            }
            const float rms = numFrames > 0 ? static_cast<float>(std::sqrt(sq / numFrames)) : 0.0f;
            inRms_.store(rms, std::memory_order_relaxed);

            const size_t wrote = captureRing_.write(buf, static_cast<size_t>(numFrames));
            if (wrote < static_cast<size_t>(numFrames)) {
                captureOverflow_.fetch_add(1, std::memory_order_relaxed);
            }
            // Strict SPSC: producer only writes here; consumer trims latency in output callback.
            bypassRing_.write(buf, static_cast<size_t>(numFrames));
            return oboe::DataCallbackResult::Continue;
        }

        if (stream == outputStream_.get()) {
            // Strict SPSC consumer-side latency caps
            while (bypassRing_.availableRead() > 4800) {
                float dump[480];
                bypassRing_.read(dump, 480);
            }
            while (processedRing_.availableRead() > 9600) {
                float dump[480];
                processedRing_.read(dump, 480);
            }

            const bool monitor = monitorEnabled_.load(std::memory_order_relaxed);
            if (!monitor) {
                std::memset(buf, 0, sizeof(float) * static_cast<size_t>(numFrames));
                outRms_.store(0.0f, std::memory_order_relaxed);
                // Drain processed ring so it stays fresh
                float drain[1024];
                while (processedRing_.availableRead() > 0) {
                    size_t chunk = std::min<size_t>(1024, processedRing_.availableRead());
                    processedRing_.read(drain, chunk);
                }
                return oboe::DataCallbackResult::Continue;
            }

            const bool bypass = bypassMode_.load(std::memory_order_relaxed);
            const float targetGain = outputGain_.load(std::memory_order_relaxed) *
                                     (guardMuted_.load(std::memory_order_relaxed) ? 0.0f : 1.0f);
            const float targetBypassMix = bypass ? 1.0f : 0.0f;

            constexpr size_t kMaxScratch = 4096;
            float procScratch[kMaxScratch]{};
            float bypScratch[kMaxScratch]{};
            const size_t n = std::min<size_t>(static_cast<size_t>(numFrames), kMaxScratch);

            const size_t gotProc = processedRing_.read(procScratch, n);
            if (!bypass && gotProc < n) {
                playbackUnderrun_.fetch_add(1, std::memory_order_relaxed);
                for (size_t i = gotProc; i < n; ++i) {
                    procScratch[i] = 0.0f;
                }
            }
            const size_t gotByp = bypassRing_.read(bypScratch, n);
            for (size_t i = gotByp; i < n; ++i) {
                bypScratch[i] = 0.0f;
            }

            constexpr float kSlew = 1.0f / 960.0f; // ~20ms slew @ 48kHz
            double outSq = 0.0;
            for (size_t i = 0; i < n; ++i) {
                currentGain_ += (targetGain - currentGain_) * kSlew;
                currentBypassMix_ += (targetBypassMix - currentBypassMix_) * kSlew;
                const float dry = bypScratch[i] * outputGain_.load(std::memory_order_relaxed);
                const float wet = procScratch[i] * currentGain_;
                const float mixed = dry * currentBypassMix_ + wet * (1.0f - currentBypassMix_);
                const float clipped = std::max(-0.99f, std::min(0.99f, mixed));
                buf[i] = clipped;
                outSq += static_cast<double>(clipped) * clipped;
            }
            outRms_.store(n > 0 ? static_cast<float>(std::sqrt(outSq / n)) : 0.0f, std::memory_order_relaxed);
            return oboe::DataCallbackResult::Continue;
        }

        return oboe::DataCallbackResult::Continue;
    }

    void onErrorAfterClose(oboe::AudioStream* /*stream*/, oboe::Result error) override {
        LOGE("Oboe stream error after close: %s", oboe::convertToText(error));
        running_.store(false, std::memory_order_release);
    }

    // Read up to max16kSamples (decimated 48k -> 16k with 15-tap anti-alias FIR)
    int readCaptured16k(float* out16k, int max16kSamples) {
        const size_t avail48 = captureRing_.availableRead();
        const size_t max48 = static_cast<size_t>(max16kSamples) * kDecimFactor + 32;
        if (avail48 < static_cast<size_t>(kDecimFactor)) return 0;

        const size_t toRead48 = std::min(avail48, max48);
        std::vector<float> tmp48(toRead48);
        const size_t got48 = captureRing_.read(tmp48.data(), toRead48);

        int outCount = 0;
        for (size_t i = 0; i < got48 && outCount < max16kSamples; ++i) {
            // Shift history
            for (int k = 0; k < kFirTaps - 1; ++k) {
                decimHist_[k] = decimHist_[k + 1];
            }
            decimHist_[kFirTaps - 1] = tmp48[i];
            if (decimHistCount_ < kFirTaps) {
                ++decimHistCount_;
            }
            if (decimPhase_ == 0) {
                float acc = 0.0f;
                for (int k = 0; k < kFirTaps; ++k) {
                    acc += decimHist_[k] * firNorm_[k];
                }
                out16k[outCount++] = acc;
            }
            decimPhase_ = (decimPhase_ + 1) % kDecimFactor;
        }
        return outCount;
    }

    // Write 16k samples -> upsampled 16k -> 48k linear interp into playbackRing
    void writeProcessed16k(const float* in16k, int numSamples) {
        if (numSamples <= 0) return;
        std::vector<float> out48(static_cast<size_t>(numSamples) * kDecimFactor);
        float prev = upsamplePrev_;
        for (int i = 0; i < numSamples; ++i) {
            const float cur = in16k[i];
            const float d = cur - prev;
            out48[i * 3 + 0] = prev + d * (1.0f / 3.0f);
            out48[i * 3 + 1] = prev + d * (2.0f / 3.0f);
            out48[i * 3 + 2] = cur;
            prev = cur;
        }
        upsamplePrev_ = prev;
        // Strict SPSC: consumer trims excess latency in output callback.
        processedRing_.write(out48.data(), out48.size());
    }

    void clearPlayback() {
        processedRing_.clear();
        upsamplePrev_ = 0.0f;
    }

    void setBypass(bool bypass) { bypassMode_.store(bypass, std::memory_order_relaxed); }
    void setMonitorEnabled(bool enabled) { monitorEnabled_.store(enabled, std::memory_order_relaxed); }
    void setGuardMuted(bool muted) { guardMuted_.store(muted, std::memory_order_relaxed); }
    void setOutputGain(float gain) { outputGain_.store(std::max(0.0f, std::min(4.0f, gain)), std::memory_order_relaxed); }

    int getCapturedAvailable16k() const {
        return static_cast<int>(captureRing_.availableRead() / kDecimFactor);
    }

    std::string getTelemetryString() const {
        if (!inputStream_ || !outputStream_) {
            return "Oboe stopped";
        }
        char buf[384];
        const int inSr = inputStream_->getSampleRate();
        const int outSr = outputStream_->getSampleRate();
        const int inBurst = inputStream_->getFramesPerBurst();
        const int outBurst = outputStream_->getFramesPerBurst();
        const float ioMs = (inBurst + outBurst) * 1000.0f / static_cast<float>(outSr);
        snprintf(buf, sizeof(buf),
                 "Oboe %s/%s | In %dHz (%d fr) | Out %dHz (%d fr) | Burst IO ~%.1f ms | ovf=%zu und=%zu | inRms=%.3f outRms=%.3f",
                 oboe::convertToText(inputStream_->getAudioApi()),
                 oboe::convertToText(outputStream_->getAudioApi()),
                 inSr, inBurst, outSr, outBurst, ioMs,
                 captureOverflow_.load(std::memory_order_relaxed),
                 playbackUnderrun_.load(std::memory_order_relaxed),
                 inRms_.load(std::memory_order_relaxed),
                 outRms_.load(std::memory_order_relaxed));
        return std::string(buf);
    }

    float getEstimatedIoLatencyMs() const {
        if (!inputStream_ || !outputStream_) return 0.0f;
        const int outSr = std::max(1, outputStream_->getSampleRate());
        const int totalFrames = inputStream_->getFramesPerBurst() + outputStream_->getFramesPerBurst() * 2;
        return totalFrames * 1000.0f / static_cast<float>(outSr);
    }

private:
    std::shared_ptr<oboe::AudioStream> inputStream_;
    std::shared_ptr<oboe::AudioStream> outputStream_;

    LockFreeRing<kRingCapacity> captureRing_;
    LockFreeRing<kRingCapacity> bypassRing_;
    LockFreeRing<kRingCapacity> processedRing_;

    float firNorm_[kFirTaps]{};
    float decimHist_[kFirTaps]{};
    int decimHistCount_{0};
    int decimPhase_{0};
    float upsamplePrev_{0.0f};

    std::atomic<bool> running_{false};
    std::atomic<bool> bypassMode_{false};
    std::atomic<bool> monitorEnabled_{false};
    std::atomic<bool> guardMuted_{false};
    std::atomic<float> outputGain_{1.0f};
    float currentGain_{0.0f};
    float currentBypassMix_{0.0f};

    std::atomic<size_t> captureOverflow_{0};
    std::atomic<size_t> playbackUnderrun_{0};
    std::atomic<float> inRms_{0.0f};
    std::atomic<float> outRms_{0.0f};
};

// Precomputed SpeechBrain Fbank(n_mels=80) tables (n_fft=400, hop=160, center=True, n_stft=201)
struct FbankTables {
    static constexpr int kNfft = 400;
    static constexpr int kHop = 160;
    static constexpr int kNstft = 201;
    static constexpr int kNmels = 80;
    float hamming[kNfft]{};
    float cosTab[kNstft * kNfft]{};
    float sinTab[kNstft * kNfft]{};
    bool initialized{false};

    void ensureInit() {
        if (initialized) return;
        constexpr double kTwoPi = 6.28318530717958647692;
        for (int n = 0; n < kNfft; ++n) {
            hamming[n] = static_cast<float>(0.54 - 0.46 * std::cos(kTwoPi * n / kNfft));
        }
        for (int k = 0; k < kNstft; ++k) {
            for (int n = 0; n < kNfft; ++n) {
                const double angle = kTwoPi * k * n / kNfft;
                cosTab[k * kNfft + n] = static_cast<float>(std::cos(angle));
                sinTab[k * kNfft + n] = static_cast<float>(std::sin(angle));
            }
        }
        initialized = true;
    }
};

MuteIrlAudioEngine gEngine;
FbankTables gFbank;

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeStart(
    JNIEnv*, jobject, jint inputDeviceId, jint outputDeviceId) {
    return gEngine.start(inputDeviceId, outputDeviceId) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeStop(JNIEnv*, jobject) {
    gEngine.stop();
}

JNIEXPORT jint JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeGetAvailable16k(JNIEnv*, jobject) {
    return gEngine.getCapturedAvailable16k();
}

JNIEXPORT jint JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeReadCaptured16k(
    JNIEnv* env, jobject, jfloatArray dst, jint maxSamples) {
    if (maxSamples <= 0) return 0;
    std::vector<float> tmp(static_cast<size_t>(maxSamples));
    const int got = gEngine.readCaptured16k(tmp.data(), maxSamples);
    if (got > 0) {
        env->SetFloatArrayRegion(dst, 0, got, tmp.data());
    }
    return got;
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeWriteProcessed16k(
    JNIEnv* env, jobject, jfloatArray src, jint numSamples) {
    if (numSamples <= 0) return;
    std::vector<float> tmp(static_cast<size_t>(numSamples));
    env->GetFloatArrayRegion(src, 0, numSamples, tmp.data());
    gEngine.writeProcessed16k(tmp.data(), numSamples);
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeClearPlayback(JNIEnv*, jobject) {
    gEngine.clearPlayback();
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeSetBypass(JNIEnv*, jobject, jboolean bypass) {
    gEngine.setBypass(bypass == JNI_TRUE);
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeSetMonitorEnabled(JNIEnv*, jobject, jboolean enabled) {
    gEngine.setMonitorEnabled(enabled == JNI_TRUE);
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeSetGuardMuted(JNIEnv*, jobject, jboolean muted) {
    gEngine.setGuardMuted(muted == JNI_TRUE);
}

JNIEXPORT void JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeSetOutputGain(JNIEnv*, jobject, jfloat gain) {
    gEngine.setOutputGain(gain);
}

JNIEXPORT jstring JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeGetTelemetry(JNIEnv* env, jobject) {
    return env->NewStringUTF(gEngine.getTelemetryString().c_str());
}

JNIEXPORT jfloat JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeGetEstimatedIoLatencyMs(JNIEnv*, jobject) {
    return gEngine.getEstimatedIoLatencyMs();
}

// Compute exact SpeechBrain Fbank(n_mels=80) -> returns flat [nFrames * 80] floats
JNIEXPORT jfloatArray JNICALL
Java_com_muteirl_app_audio_NativeAudioBridge_nativeComputeFbank80(
    JNIEnv* env, jobject, jfloatArray audio16k, jfloatArray filterbank201x80) {
    gFbank.ensureInit();

    const jsize audioLen = env->GetArrayLength(audio16k);
    const jsize fbLen = env->GetArrayLength(filterbank201x80);
    if (audioLen <= 0 || fbLen != FbankTables::kNstft * FbankTables::kNmels) {
        return nullptr;
    }

    std::vector<float> audio(static_cast<size_t>(audioLen));
    std::vector<float> fb(static_cast<size_t>(fbLen));
    env->GetFloatArrayRegion(audio16k, 0, audioLen, audio.data());
    env->GetFloatArrayRegion(filterbank201x80, 0, fbLen, fb.data());

    const int pad = FbankTables::kNfft / 2; // 200
    const int nFrames = 1 + audioLen / FbankTables::kHop;
    std::vector<float> out(static_cast<size_t>(nFrames) * FbankTables::kNmels, 0.0f);

    float winFrame[FbankTables::kNfft]{};
    float power[FbankTables::kNstft]{};

    float maxDb = -1e30f;
    for (int f = 0; f < nFrames; ++f) {
        const int startPadded = f * FbankTables::kHop;
        for (int i = 0; i < FbankTables::kNfft; ++i) {
            const int absIdx = startPadded + i;
            const float s = (absIdx < pad || absIdx >= pad + audioLen) ? 0.0f : audio[absIdx - pad];
            winFrame[i] = s * gFbank.hamming[i];
        }

        for (int b = 0; b < FbankTables::kNstft; ++b) {
            const float* cRow = &gFbank.cosTab[b * FbankTables::kNfft];
            const float* sRow = &gFbank.sinTab[b * FbankTables::kNfft];
            float re = 0.0f;
            float im = 0.0f;
            for (int n = 0; n < FbankTables::kNfft; ++n) {
                const float x = winFrame[n];
                re += x * cRow[n];
                im -= x * sRow[n];
            }
            power[b] = re * re + im * im;
        }

        float* outRow = &out[static_cast<size_t>(f) * FbankTables::kNmels];
        for (int b = 0; b < FbankTables::kNstft; ++b) {
            const float p = power[b];
            const float* fbRow = &fb[b * FbankTables::kNmels];
            for (int m = 0; m < FbankTables::kNmels; ++m) {
                outRow[m] += p * fbRow[m];
            }
        }

        for (int m = 0; m < FbankTables::kNmels; ++m) {
            const float v = std::max(1e-10f, outRow[m]);
            const float db = 10.0f * std::log10(v);
            outRow[m] = db;
            if (db > maxDb) maxDb = db;
        }
    }

    const float floorDb = maxDb - 80.0f;
    for (float& v : out) {
        if (v < floorDb) v = floorDb;
    }

    jfloatArray res = env->NewFloatArray(static_cast<jsize>(out.size()));
    env->SetFloatArrayRegion(res, 0, static_cast<jsize>(out.size()), out.data());
    return res;
}

} // extern "C"
