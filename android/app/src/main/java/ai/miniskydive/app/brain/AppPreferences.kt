package ai.miniskydive.app.brain

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray
import org.json.JSONObject

data class VoicePreset(
    val trigger: String,
    val action: String,
)

data class AgentSettings(
    val llmBaseUrl: String = "https://api.openai.com/v1",
    val llmModel: String = "gpt-4o",
    val llmApiKey: String = "",
    val asrMode: String = "local", // "local" (bundled offline SenseVoice) | "remote" (OpenAI-compatible ASR)
    val asrEndpoint: String = "https://api.siliconflow.cn/v1/audio/transcriptions",
    val asrModel: String = "FunAudioLLM/SenseVoiceSmall",
    val asrApiKey: String = "",
    val earlyActionOnPartial: Boolean = true,
    val maxSteps: Int = 24,
    val voicePresets: List<VoicePreset> = emptyList(),
    val localAsrModel: String = LocalSpeechEngine.DEFAULT_MODEL_ID,
    val localAsrLanguage: String = "auto",
    val verifyAfterAction: Boolean = false,
)

class AppPreferences(context: Context) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences("miniskydive_prefs", Context.MODE_PRIVATE)

    fun load(): AgentSettings = AgentSettings(
        llmBaseUrl = sanitizeAsciiField(prefs.getString("llm_base_url", "https://api.openai.com/v1") ?: "https://api.openai.com/v1"),
        llmModel = sanitizeAsciiField(prefs.getString("llm_model", "gpt-4o") ?: "gpt-4o"),
        llmApiKey = sanitizeAsciiField(prefs.getString("llm_api_key", "") ?: ""),
        asrMode = prefs.getString("asr_mode", "local") ?: "local",
        asrEndpoint = sanitizeAsciiField(
            prefs.getString("asr_endpoint", "https://api.siliconflow.cn/v1/audio/transcriptions")
                ?: "https://api.siliconflow.cn/v1/audio/transcriptions"
        ),
        asrModel = sanitizeAsciiField(prefs.getString("asr_model", "FunAudioLLM/SenseVoiceSmall") ?: "FunAudioLLM/SenseVoiceSmall"),
        asrApiKey = sanitizeAsciiField(prefs.getString("asr_api_key", "") ?: ""),
        earlyActionOnPartial = prefs.getBoolean("early_action_on_partial", true),
        maxSteps = prefs.getInt("max_steps", 24),
        voicePresets = decodePresets(prefs.getString(KEY_VOICE_PRESETS, null)),
        localAsrModel = prefs.getString("local_asr_model", LocalSpeechEngine.DEFAULT_MODEL_ID)
            ?: LocalSpeechEngine.DEFAULT_MODEL_ID,
        localAsrLanguage = prefs.getString("local_asr_language", "auto") ?: "auto",
        verifyAfterAction = prefs.getBoolean("verify_after_action", false),
    )

    fun save(s: AgentSettings) {
        prefs.edit()
            .putString("llm_base_url", sanitizeAsciiField(s.llmBaseUrl).trimEnd('/'))
            .putString("llm_model", sanitizeAsciiField(s.llmModel))
            .putString("llm_api_key", sanitizeAsciiField(s.llmApiKey))
            .putString("asr_mode", s.asrMode.trim())
            .putString("asr_endpoint", sanitizeAsciiField(s.asrEndpoint))
            .putString("asr_model", sanitizeAsciiField(s.asrModel))
            .putString("asr_api_key", sanitizeAsciiField(s.asrApiKey))
            .putBoolean("early_action_on_partial", s.earlyActionOnPartial)
            .putInt("max_steps", s.maxSteps.coerceIn(2, 48))
            .putString(KEY_VOICE_PRESETS, encodePresets(s.voicePresets))
            .putString("local_asr_model", s.localAsrModel.trim().ifEmpty { LocalSpeechEngine.DEFAULT_MODEL_ID })
            .putString("local_asr_language", s.localAsrLanguage.trim().ifEmpty { "auto" })
            .putBoolean("verify_after_action", s.verifyAfterAction)
            .apply()
    }

    fun savePresets(presets: List<VoicePreset>) {
        prefs.edit().putString(KEY_VOICE_PRESETS, encodePresets(presets)).apply()
    }

    companion object {
        const val KEY_VOICE_PRESETS = "voice_presets_json"

        val LOCAL_ASR_MODELS: List<Pair<String, String>> = listOf(
            LocalSpeechEngine.DEFAULT_MODEL_ID to "SenseVoice-Small int8（内置 · 中粤英日韩）",
            LocalSpeechEngine.MODEL_FIRERED_CTC to "FireRedASR2-CTC int8（外置 · 20+方言）",
            LocalSpeechEngine.MODEL_PARAFORMER_ZH to "Paraformer-zh int8（外置 · 中文轻量）",
        )

        val BUILTIN_PRESET_ACTIONS: List<Pair<String, String>> = listOf(
            "swipe_up" to "向上滑",
            "swipe_down" to "向下滑",
            "swipe_left" to "向左滑",
            "swipe_right" to "向右滑",
            "back" to "返回",
            "home" to "回到桌面",
            "recents" to "最近任务",
        )

        private val PRESET_LABELS = BUILTIN_PRESET_ACTIONS.toMap()
        private val UNICODE_DASHES = Regex("[\\u2010-\\u2015\\u2212\\uFE58\\uFE63\\uFF0D]")
        private val NON_VISIBLE_ASCII = Regex("[^\\x21-\\x7E]+")

        fun presetActionLabel(action: String): String =
            PRESET_LABELS[action.trim().lowercase()] ?: action.trim()

        fun encodePresets(presets: List<VoicePreset>): String {
            val arr = JSONArray()
            for (p in presets) {
                val t = p.trigger.trim()
                val a = p.action.trim()
                if (t.isEmpty() || a.isEmpty()) continue
                arr.put(JSONObject().put("trigger", t).put("action", a))
            }
            return arr.toString()
        }

        fun decodePresets(raw: String?): List<VoicePreset> {
            if (raw.isNullOrBlank()) return emptyList()
            return try {
                val arr = JSONArray(raw)
                val out = mutableListOf<VoicePreset>()
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val trigger = obj.optString("trigger").trim()
                    val action = obj.optString("action").trim()
                    if (trigger.isNotEmpty() && action.isNotEmpty()) {
                        out.add(VoicePreset(trigger = trigger, action = action))
                    }
                }
                out
            } catch (_: Exception) {
                emptyList()
            }
        }

        /** Convert Chinese/mobile IME smart dashes (`–`, `—`, `－`) to ASCII `-` and strip non-ASCII/invisible chars. */
        fun sanitizeAsciiField(raw: String): String =
            raw.replace(UNICODE_DASHES, "-")
                .replace('：', ':')
                .replace('／', '/')
                .replace(NON_VISIBLE_ASCII, "")
    }
}
