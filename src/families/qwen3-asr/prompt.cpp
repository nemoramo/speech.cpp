#include "prompt.h"

#include <stdexcept>

#include "error.h"
#include "layout.h"

namespace qwen3_asr {

Prompt::Prompt(const ModelFile & m, const Tokenizer & tokenizer)
    : tokenizer_(tokenizer),
      before_context_(m.str("qwen3-asr.prompt.before_context")),
      before_audio_(m.str("qwen3-asr.prompt.before_audio")),
      after_audio_(m.str("qwen3-asr.prompt.after_audio")),
      language_prefix_(m.str("qwen3-asr.prompt.language_prefix")),
      asr_text_(m.str("qwen3-asr.prompt.asr_text")),
      audio_token_(tokenizer.added_id(m.str("qwen3-asr.prompt.audio_token"))),
      tm2s_(is_tm2s(m)),
      languages_(m.str_array("general.languages")),
      names_(m.str_array("qwen3-asr.language_names")) {}

PromptIds Prompt::ids(const std::string & context, std::optional<size_t> language, int64_t audio_tokens, int64_t frames) const {
    if (tm2s_) {
        if (!context.empty()) throw Error(Fault::Unsupported, "TM2S uses a fixed prompt and does not take prompt context", "prompt");
        if (language) throw Error(Fault::Unsupported, "TM2S checks the language without steering the prompt", "language");
        if (frames <= 0) throw Error(Fault::InvalidArgument, "TM2S requires a positive frame count");
    }
    PromptIds p;
    p.ids = naming("prompt", [&] { return tokenizer_.encode(before_context_ + context + before_audio_); });
    int64_t seconds = 0;
    for (int64_t i = 0; i < audio_tokens; ++i) {
        // Insert each two-second marker at the first row at or after it, including in a partial final window.
        if (tm2s_ && i * frames >= seconds * 100 * audio_tokens) {
            const auto marker = tokenizer_.encode(std::to_string(seconds));
            p.ids.insert(p.ids.end(), marker.begin(), marker.end());
            seconds += 2;
        }
        p.audio_rows.push_back(p.ids.size());
        p.ids.push_back(audio_token_);
    }
    const std::vector<int32_t> after =
        tokenizer_.encode(after_audio_ + (language ? language_prefix_ + names_.at(*language) + asr_text_ : std::string()));
    p.ids.insert(p.ids.end(), after.begin(), after.end());
    return p;
}

}  // namespace qwen3_asr
