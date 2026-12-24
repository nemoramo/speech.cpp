#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.h"
#include "language.h"
#include "log.h"
#include "qwen3-asr/layout.h"
#include "qwen3-asr/recognizer.h"
#include "text-join.h"

namespace {

class Qwen3AsrEngine : public Engine {
public:
    Qwen3AsrEngine(const std::string & path, ggml_backend_t backend) : recognizer_(path, backend) {}

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        const bool tm2s = recognizer_.prompt().tm2s();
        qwen3_asr::RecognitionRequest request;
        if (tm2s) {
            request.decoding = qwen3_asr::parse_decoding(values.string(SPEECH_OPT_DECODING));
            if (values.has(SPEECH_OPT_SPEAKER_COUNT)) {
                request.speaker_count = (int) values.integer(SPEECH_OPT_SPEAKER_COUNT);
                request.clamp_speakers = true;
            }
            if (const auto & span = values.audio_span(); span && span->sample_rate > 0) {
                request.source_samples = span->samples;
                request.source_sample_rate = span->sample_rate;
            }
        } else {
            request.language = forced_language(values.string(SPEECH_OPT_LANGUAGE));
            request.context = values.string(SPEECH_OPT_PROMPT);
            request.draft = values.string(SPEECH_OPT_DRAFT);
        }
        const qwen3_asr::Recognition found = recognizer_.recognize(samples, request, [&](double done) { return run.progress(done); });
        if (run.stopped()) return {};
        run.progress(1);
        Recognized out;
        out.stop = found.limited ? SPEECH_STOP_MODEL_LIMIT : SPEECH_STOP_COMPLETE;
        if (tm2s) {
            const bool want_times = values.boolean(SPEECH_OPT_TIMESTAMPS);
            const bool want_speakers = values.boolean(SPEECH_OPT_SPEAKERS);
            qwen3_asr::Tm2sOptions parse_opts;
            parse_opts.clamp_to_header_count = true;
            const double orig_duration_s =
                (values.audio_span() && values.audio_span()->sample_rate > 0)
                    ? (double) values.audio_span()->samples / (double) values.audio_span()->sample_rate
                    : (double) samples.size() / (double) recognizer_.sample_rate();
            parse_opts.max_duration_s = orig_duration_s;
            const qwen3_asr::Tm2sParseResult parsed = qwen3_asr::parse_tm2s_output(found.text, parse_opts);
            if (parsed.valid) {
                for (const auto & s : parsed.segments) {
                    const std::string sep = text_separator(out.text, s.text);
                    out.text += sep + s.text;
                    if (want_times || want_speakers) {
                        out.segments.push_back({s.start_s, s.end_s, sep + s.text});
                        if (want_speakers) out.speakers.push_back(s.speaker);
                    }
                }
            } else {
                // Keep completed segment text when available, never publishing raw JSON into transcripts.
                for (const auto & s : parsed.segments) {
                    out.text += text_separator(out.text, s.text) + s.text;
                }
                const std::string reason = found.limited ? "the output stopped before closing the TM2S JSON object" : parsed.error;
                if (out.text.empty()) {
                    if (!found.text.empty()) {
                        log_message(LogLevel::Warn, "dropping unparseable TM2S output with no completed segments: " + reason);
                    }
                } else if (want_times || want_speakers) {
                    out.untimed = reason;
                }
            }
            return out;
        }
        out.text = found.text;
        for (size_t language : found.languages) out.languages.push_back(recognizer_.languages()[language]);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds. Allow one
        // incremental decoder step so both prefill and step graphs are compiled.
        qwen3_asr::RecognitionRequest request;
        if (recognizer_.prompt().tm2s()) request.decoding = qwen3_asr::Decoding::JsonAntiRep;
        int decoded = 0;
        recognizer_.recognize(std::vector<float>((size_t) recognizer_.sample_rate(), 0.0f), request,
                              [&](double done) { return done <= 2.0 / 3 || ++decoded < 2; });
    }

private:
    /** The model's language that a request's tag names, which the C API has checked, or none for auto. */
    std::optional<size_t> forced_language(const std::string & tag) const {
        if (language_is_auto(tag)) return std::nullopt;
        const std::vector<std::string> & languages = recognizer_.languages();
        for (size_t i = 0; i < languages.size(); i++) {
            if (bcp47_matches(tag, languages[i])) return i;
        }
        throw std::logic_error("the language " + tag + " passed the C API's check without naming a language of the model");
    }

    qwen3_asr::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of options Qwen3-ASR takes. Standard models (variant "qwen3-asr") take a steering language, optional
 * prompt context and draft decoding, and give no times. TM2S models (variant "tm2s") check the language without
 * steering, omit prompt and draft, expose segment-level timestamps and speaker labels parsed from ordered JSON, take
 * an optional known speaker_count prefix, and default to constrained json-antirep decoding.
 */
FamilyInfo describe_qwen3_asr(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    if (qwen3_asr::is_tm2s(*file)) {
        info.segment_only_timestamps = true;
        OptionSpec mode{SPEECH_OPT_DECODING, false, true, qwen3_asr::decoding_choices().front()};
        mode.choices = qwen3_asr::decoding_choices();
        OptionSpec speaker_count{SPEECH_OPT_SPEAKER_COUNT, false, true};
        speaker_count.minimum = 0;
        speaker_count.maximum = 99;
        info.options = {
            {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
            {SPEECH_OPT_TIMESTAMPS, false, true, false},
            mode,
            {SPEECH_OPT_SPEAKERS, false, true, false},
            speaker_count,
        };
        return info;
    }
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, true, std::string("auto")},
        {SPEECH_OPT_PROMPT, false, true, std::string()},
        {SPEECH_OPT_DRAFT, false, false, std::string()},
    };
    return info;
}

std::unique_ptr<Engine> load_qwen3_asr(const std::string & path, ggml_backend_t backend, int) {
    return std::make_unique<Qwen3AsrEngine>(path, backend);
}
