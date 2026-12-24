package ai.miniskydive.app.brain

import android.content.res.AssetManager
import com.k2fsa.sherpa.onnx.OfflineFireRedAsrCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineParaformerModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File

/**
 * Bundled zero-download offline speech detector & recognizer backed by pre-packaged APK assets:
 * - `models/silero_vad.onnx` (Silero VAD, ~629 KB)
 * - `models/sensevoice/model.int8.onnx` + `models/sensevoice/tokens.txt` (SenseVoice-Small int8, ~228 MB)
 *
 * Also supports optional user-supplied higher-accuracy Chinese models placed under
 * `<externalModelsDir>/<modelId>/` (`model.int8.onnx` + `tokens.txt`):
 * - `firered-asr2-ctc` (FireRedASR2-CTC int8, Mandarin + English + 20+ Chinese dialects)
 * - `paraformer-zh` (Paraformer-zh int8 / Paraformer-zh-small int8)
 */
class LocalSpeechEngine(
    private val assets: AssetManager,
    private val externalModelsDir: File? = null,
) {

    @Volatile
    private var vadInstance: Vad? = null

    @Volatile
    private var recognizerInstance: OfflineRecognizer? = null

    @Volatile
    private var loadedSignature: Pair<String, String>? = null

    @Volatile
    var activeModelId: String = DEFAULT_MODEL_ID
        private set

    private val initLock = Any()
    private val vadLock = Any()
    private val asrLock = Any()

    fun ensureInitialized(
        modelId: String = DEFAULT_MODEL_ID,
        language: String = "",
    ) {
        val normModel = modelId.trim().lowercase().ifEmpty { DEFAULT_MODEL_ID }
        val normLang = normalizeLanguage(language)
        val targetSig = normModel to normLang
        if (vadInstance != null && recognizerInstance != null && loadedSignature == targetSig) return
        synchronized(initLock) {
            if (vadInstance == null) {
                val silero = SileroVadModelConfig().apply {
                    model = "models/silero_vad.onnx"
                    threshold = 0.58f
                    minSilenceDuration = 0.40f
                    minSpeechDuration = 0.18f
                    maxSpeechDuration = 8.0f
                    windowSize = 512
                }
                val vadCfg = VadModelConfig().apply {
                    sileroVadModelConfig = silero
                    sampleRate = 16000
                    numThreads = 1
                    provider = "cpu"
                    debug = false
                }
                synchronized(vadLock) {
                    vadInstance = Vad(assets, vadCfg)
                }
            }
            if (recognizerInstance == null || loadedSignature != targetSig) {
                val (newRec, actualModelId) = buildRecognizer(normModel, normLang)
                synchronized(asrLock) {
                    try {
                        recognizerInstance?.release()
                    } catch (_: Exception) {
                    }
                    recognizerInstance = newRec
                    loadedSignature = targetSig
                    activeModelId = actualModelId
                }
            }
        }
    }

    private fun buildRecognizer(modelId: String, language: String): Pair<OfflineRecognizer, String> {
        val extDir = externalModelsDir?.let { File(it, modelId) }
        val extModel = extDir?.let { File(it, "model.int8.onnx") }
        val extTokens = extDir?.let { File(it, "tokens.txt") }
        val hasExternal = extModel?.isFile == true && extTokens?.isFile == true

        if (hasExternal && modelId == MODEL_FIRERED_CTC) {
            val recCfg = OfflineRecognizerConfig().apply {
                modelConfig = OfflineModelConfig().apply {
                    fireRedAsrCtc = OfflineFireRedAsrCtcModelConfig().apply {
                        model = extModel!!.absolutePath
                    }
                    tokens = extTokens!!.absolutePath
                    numThreads = 3
                    provider = "cpu"
                    debug = false
                }
            }
            return OfflineRecognizer(null, recCfg) to MODEL_FIRERED_CTC
        }

        if (hasExternal && modelId == MODEL_PARAFORMER_ZH) {
            val recCfg = OfflineRecognizerConfig().apply {
                modelConfig = OfflineModelConfig().apply {
                    paraformer = OfflineParaformerModelConfig().apply {
                        model = extModel!!.absolutePath
                    }
                    tokens = extTokens!!.absolutePath
                    numThreads = 3
                    provider = "cpu"
                    debug = false
                }
            }
            return OfflineRecognizer(null, recCfg) to MODEL_PARAFORMER_ZH
        }

        // Default / fallback: bundled offline SenseVoice-Small int8 from APK assets
        val useExternalSenseVoice = hasExternal && modelId == DEFAULT_MODEL_ID
        val svModelPath = if (useExternalSenseVoice) extModel!!.absolutePath else "models/sensevoice/model.int8.onnx"
        val svTokensPath = if (useExternalSenseVoice) extTokens!!.absolutePath else "models/sensevoice/tokens.txt"
        val recCfg = OfflineRecognizerConfig().apply {
            modelConfig = OfflineModelConfig().apply {
                senseVoice = OfflineSenseVoiceModelConfig().apply {
                    model = svModelPath
                    this.language = language
                    useInverseTextNormalization = true
                }
                tokens = svTokensPath
                numThreads = 3
                provider = "cpu"
                debug = false
            }
        }
        val mgr = if (useExternalSenseVoice) null else assets
        return OfflineRecognizer(mgr, recCfg) to DEFAULT_MODEL_ID
    }

    fun resetVad() {
        synchronized(vadLock) {
            vadInstance?.reset()
            vadInstance?.clear()
        }
    }

    /**
     * Feed a 512-sample 16 kHz mono float window (`-1f..1f`) into local Silero VAD.
     * Returns `(inSpeech, completedSegments)`.
     */
    fun feedWindow(samples512: FloatArray): Pair<Boolean, List<FloatArray>> {
        ensureInitialized()
        synchronized(vadLock) {
            val vad = vadInstance ?: return (false to emptyList())
            vad.acceptWaveform(samples512)
            val speaking = vad.isSpeechDetected()
            if (vad.empty()) return (speaking to emptyList())
            val done = mutableListOf<FloatArray>()
            while (!vad.empty()) {
                val seg = vad.front()
                vad.pop()
                if (seg.samples.size >= 1600) {
                    done.add(seg.samples)
                }
            }
            return (speaking to done)
        }
    }

    fun decodeFloatSamples(samples: FloatArray, sampleRate: Int = 16000): String {
        if (samples.size < 1600) return ""
        ensureInitialized()
        synchronized(asrLock) {
            val rec = recognizerInstance ?: return ""
            val stream = rec.createStream()
            return try {
                stream.acceptWaveform(samples, sampleRate)
                rec.decode(stream)
                rec.getResult(stream).text.trim()
            } finally {
                stream.release()
            }
        }
    }

    fun close() {
        synchronized(vadLock) {
            try {
                vadInstance?.release()
            } catch (_: Exception) {
            }
            vadInstance = null
        }
        synchronized(asrLock) {
            try {
                recognizerInstance?.release()
            } catch (_: Exception) {
            }
            recognizerInstance = null
            loadedSignature = null
        }
    }

    companion object {
        const val DEFAULT_MODEL_ID = "sensevoice-int8"
        const val MODEL_FIRERED_CTC = "firered-asr2-ctc"
        const val MODEL_PARAFORMER_ZH = "paraformer-zh"

        fun normalizeLanguage(raw: String): String {
            val v = raw.trim().lowercase()
            return if (v.isEmpty() || v == "auto") "" else v
        }
    }
}
