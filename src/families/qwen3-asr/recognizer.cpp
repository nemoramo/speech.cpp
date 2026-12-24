#include "recognizer.h"

#include <chrono>
#include <cstddef>
#include <utility>

#include "error.h"
#include "layout.h"
#include "log.h"

namespace qwen3_asr {

namespace {

/** Adds the seconds from its construction to its destruction to `total`, when `total` is set. */
struct Timer {
    double * total;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~Timer() {
        if (total) *total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

}  // namespace

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend, std::optional<Qwen3Attention> attention)
    : model_(path, backend, layout),
      frontend_(model_),
      encoder_(model_, backend),
      decoder_(model_, backend, kCacheType, is_tm2s(model_) ? Qwen3Readback::Logits : Qwen3Readback::Pick, attention),
      tokenizer_(model_),
      prompt_(model_, tokenizer_),
      asr_text_(tokenizer_.encode(model_.str("qwen3-asr.prompt.asr_text")).back()),
      transcript_(model_),
      splitter_(model_) {}

Recognition Recognizer::recognize(const std::vector<float> & samples, const RecognitionRequest & request,
                                  const std::function<bool(double)> & progress, std::vector<PartReport> * parts) {
    // Splitting a TM2S recording would restart its timestamps and speaker labels. Check both the original
    // pre-resampling duration and the resampled length so sample-rate rounding cannot admit audio over the limit.
    if (prompt_.tm2s()) {
        const uint64_t max_samples = (uint64_t) splitter_.max_samples();
        const uint64_t model_rate = (uint64_t) sample_rate();
        bool orig_over = false;
        if (request.source_samples && request.source_sample_rate && *request.source_sample_rate > 0) {
            const uint64_t src_rate = (uint64_t) *request.source_sample_rate;
            const uint64_t max_src = (max_samples / model_rate) * src_rate + ((max_samples % model_rate) * src_rate) / model_rate;
            orig_over = (uint64_t) *request.source_samples > max_src;
        }
        if (orig_over || samples.size() > (size_t) splitter_.max_samples()) {
            throw Error(Fault::OutOfRange,
                        "this TM2S model takes at most " + std::to_string(splitter_.max_samples() / sample_rate()) +
                            " seconds in one pass; shorten the recording",
                        "audio");
        }
    }
    const std::vector<float> audio = Frontend::normalize(samples);
    const std::vector<int64_t> bounds = splitter_.bounds(audio);
    const size_t n_parts = bounds.size() - 1;
    if (!prompt_.tm2s() && request.decoding != Decoding::Greedy) {
        throw Error(Fault::Unsupported, "JSON decoding requires a TM2S model", "decoding");
    }
    if (!prompt_.tm2s() && request.speaker_count) {
        throw Error(Fault::Unsupported, "speaker_count requires a TM2S model", "speaker_count");
    }
    if (request.speaker_count && (*request.speaker_count < 0 || *request.speaker_count > 99)) {
        throw Error(Fault::OutOfRange, "speaker_count must be between 0 and 99", "speaker_count");
    }
    if (prompt_.tm2s() && !request.draft.empty()) {
        throw Error(Fault::Unsupported, "TM2S does not take a draft", "draft");
    }
    std::vector<int32_t> prefix;
    if (request.speaker_count) {
        // Stop right before the merged `":[{"` (or `":[]}`) BPE token so the forced prefix matches training tokenization.
        prefix = tokenizer_.encode("{\"speaker_count\":" + std::to_string(*request.speaker_count) + ",\"segments");
    }
    Tm2sOptions tm2s_opts;
    if (request.clamp_speakers && request.speaker_count) tm2s_opts.max_speakers = request.speaker_count;
    // Every part's prompt is made, and checked against the decoder's positions, before any work.
    std::vector<PromptIds> prompts;
    for (size_t k = 0; k < n_parts; k++) {
        const int64_t frames = frontend_.frames((size_t) (bounds[k + 1] - bounds[k]));
        const int64_t audio_tokens = encoder_.tokens(frames);
        prompts.push_back(prompt_.ids(request.context, request.language, audio_tokens, frames));
        if (!prefix.empty()) prompts.back().ids.insert(prompts.back().ids.end(), prefix.begin(), prefix.end());
        const int64_t n = (int64_t) prompts.back().ids.size();
        if (decoder_.positions(n) > decoder_.max_positions()) {
            throw Error(Fault::OutOfRange,
                        "the prompt takes " + std::to_string(n - audio_tokens) + " tokens, which with the audio's " + std::to_string(audio_tokens) +
                            " and the " + std::to_string(decoder_.max_new_tokens()) + " the model may write leave more than its " +
                            std::to_string(decoder_.max_positions()) + " positions; shorten it",
                        "prompt");
        }
    }
    std::optional<Draft> draft;
    if (!request.draft.empty()) draft.emplace(naming("draft", [&] { return tokenizer_.encode(request.draft); }), asr_text_, false);
    // speaker_count == 0 has a unique schema-valid TM2S document (`{"speaker_count":0,"segments":[]}`) across all decoding modes.
    if (prompt_.tm2s() && request.speaker_count && *request.speaker_count == 0) {
        if (!progress(1.0)) return {};
        if (parts) {
            PartReport report;
            report.prompt_rows = (int64_t) prompts.front().ids.size();
            report.ids = tokenizer_.encode("{\"speaker_count\":0,\"segments\":[]}");
            parts->push_back(std::move(report));
        }
        return Recognition{"{\"speaker_count\":0,\"segments\":[]}", {}, false};
    }
    Recognition out;
    for (size_t k = 0; k < n_parts; k++) {
        const std::vector<float> part(audio.begin() + (std::ptrdiff_t) bounds[k], audio.begin() + (std::ptrdiff_t) bounds[k + 1]);
        PartReport report;
        // A forced language ends the prompt with the token after which the text begins.
        if (draft) draft->next_part(request.language.has_value());
        const std::optional<Parsed> parsed = recognize_part(part, prompts[k], request.language,
                                                            [&](double done) { return progress((k + done) / n_parts); },
                                                            draft ? &*draft : nullptr, request.decoding, prefix, tm2s_opts, report);
        if (!parsed) return {};
        // qwen-asr joins the texts of the parts without a separator.
        out.text += parsed->text;
        if (parsed->language && (out.languages.empty() || out.languages.back() != *parsed->language)) out.languages.push_back(*parsed->language);
        if (!parsed->other_language.empty()) {
            log_message(LogLevel::Warn, "Qwen3-ASR wrote the language \"" + parsed->other_language +
                                            "\", which is none of the languages its file names; the result leaves it out");
        }
        out.limited = out.limited || report.limited;
        if (parts) parts->push_back(std::move(report));
    }
    return out;
}

std::optional<Parsed> Recognizer::recognize_part(const std::vector<float> & part, const PromptIds & prompt, std::optional<size_t> forced,
                                                 const std::function<bool(double)> & progress, Draft * draft, Decoding decoding,
                                                 const std::vector<int32_t> & prefix, const Tm2sOptions & tm2s_opts, PartReport & report) {
    const int64_t n = (int64_t) prompt.ids.size();
    std::vector<float> embeds;
    {
        std::vector<float> features;
        {
            Timer t{&report.frontend};
            features = frontend_.features(part);
        }
        const size_t windows = encoder_.windows((int64_t) features.size() / frontend_.mels()).size();
        std::optional<std::vector<float>> encoded;
        {
            Timer t{&report.encoder};
            encoded = encoder_.encode(features, [&](size_t done) { return progress((double) done / windows / 3); });
        }
        if (!encoded) return std::nullopt;
        Timer t{&report.prefill};
        embeds = decoder_.embeddings(prompt, *encoded);
    }
    report.prompt_rows = n;
    {
        Timer t{&report.prefill};
        if (!decoder_.prefill(embeds, n, [&](int64_t rows) { return progress((1 + (double) rows / n) / 3); })) return std::nullopt;
    }
    embeds.clear();
    embeds.shrink_to_fit();
    std::optional<Generation> generation;
    {
        Timer t{&report.decode};
        std::optional<Tm2sConstraint> constraint;
        if (decoding != Decoding::Greedy) {
            constraint.emplace(tokenizer_, decoding == Decoding::JsonAntiRep, tm2s_opts);
            for (int32_t id : prefix) {
                if (!constraint->accept(id, tokenizer_.piece(id))) {
                    throw Error(Fault::InvalidArgument, "forced TM2S speaker_count prefix is not legal", "speaker_count");
                }
            }
        }
        generation = decoder_.generate(
            [&](size_t tokens) { return progress((2 + (double) tokens / decoder_.max_new_tokens()) / 3); },
            draft, nullptr, constraint ? &*constraint : nullptr);
    }
    if (!generation) return std::nullopt;
    report.ids = prefix;
    report.ids.insert(report.ids.end(), generation->ids.begin(), generation->ids.end());
    if (draft) {
        report.draft_checks = draft->checks;
        report.draft_checked = draft->checked;
        report.draft_kept = draft->kept;
    }
    report.limited = generation->limited;
    if (prompt_.tm2s()) return Parsed{tokenizer_.decode(report.ids), std::nullopt, {}};
    return transcript_.parse(tokenizer_.decode(report.ids), forced);
}

}  // namespace qwen3_asr
