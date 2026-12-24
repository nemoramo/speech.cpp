// Compares TM2S with dump_tm2s.py through the first eight teacher-forced steps.
// Usage: tm2s-check MODEL.gguf cpu|gpu [--mini-20min] [CASE_DIR...]
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include "args.h"
#include "backend.h"
#include "compare.h"
#include "error.h"
#include "npy.h"
#include "qwen3-asr/recognizer.h"

using namespace qwen3_asr;

// Against the FP32 reference, F16 exceeds 45 dB on acoustic stages and 30 dB on logits;
// Q8_0 retains >30 dB on projected features and >15 dB on logits (observed >16 dB on CPU and >18 dB on GPU, 8/8 top-1).
static void check(const std::string & stage, const std::vector<float> & actual, const std::vector<float> & expected, double min_snr) {
    if (actual.empty() || expected.size() != actual.size()) throw std::runtime_error(stage + " has a wrong shape");
    const auto diff = compare(actual, expected);
    print_diff(stage, diff);
    if (!std::isfinite(diff.max_abs) || !(diff.snr_db >= min_snr)) {
        throw std::runtime_error(stage + " falls below " + std::to_string((int) min_snr) + " dB");
    }
}

static void run(Recognizer & model, Decoder & decoder, const std::filesystem::path & dir, bool quantized) {
    const double stage_snr = quantized ? 30.0 : 45.0;
    const double logit_snr = quantized ? 15.0 : 30.0;
    const auto read = [&](const std::string & name) { return read_npy((dir / (name + ".npy")).u8string()); };
    const auto input = read("audio").f32;
    const auto frames = model.frontend().frames(input.size());
    const auto prompt = model.prompt().ids("", {}, model.encoder().tokens(frames), frames);
    if (prompt.ids != read("prompt").i32) throw std::runtime_error("TM2S prompt mismatch");
    const auto mel = model.frontend().features(input);
    check("mel", mel, read("mel").f32, 45.0);
    const auto projected = model.encoder().encode(mel).value();
    check("projected", projected, read("projected").f32, stage_snr);
    const auto embeddings = decoder.embeddings(prompt, projected);
    check("embeddings", embeddings, read("embeddings").f32, stage_snr);
    decoder.prefill(embeddings, (int64_t) prompt.ids.size(), [](int64_t) { return true; });
    const auto ref = read("logits");
    const size_t width = decoder.logits().size();
    if (ref.shape.size() != 2 || ref.shape[0] != 8 || ref.shape[1] != (int64_t) width || ref.f32.size() != 8 * width) throw std::runtime_error("invalid logits");
    size_t matches = 0;
    double worst = INFINITY;
    for (size_t i = 0; i < ref.f32.size(); i += width) {
        const auto & got = decoder.logits();
        const auto * target = ref.f32.data() + i;
        const auto id = std::max_element(target, target + width) - target;
        if (std::max_element(got.begin(), got.end()) - got.begin() == id) ++matches;
        const auto d = compare(got.data(), target, width);
        if (!std::isfinite(d.max_abs) || !(d.snr_db >= logit_snr)) {
            throw std::runtime_error("logits fall below " + std::to_string((int) logit_snr) + " dB");
        }
        worst = std::min(worst, d.snr_db);
        if (i + width < ref.f32.size()) decoder.step((int32_t) id);
    }
    std::printf("logits worst SNR %.2f dB, top-1 %zu/%lld\n", worst, matches, (long long) ref.shape[0]);
    if (matches != (size_t) ref.shape[0]) throw std::runtime_error("teacher-forced choices differ");
}

// Exercise short-audio nonzero framing (1..16001 samples) and the 20-minute boundary without a full decode.
static void check_mini_length(Recognizer & model) {
    for (size_t n : {size_t(1), size_t(159), size_t(160), size_t(161), size_t(7999), size_t(16001)}) {
        std::vector<float> wave(n);
        for (size_t i = 0; i < n; ++i) wave[i] = 0.25f * std::sin(0.05f * (float) i);
        const int64_t expected_frames = ((int64_t) n + 159) / 160;
        if (model.frontend().frames(n) != expected_frames) {
            throw std::runtime_error("unexpected TM2S frame count for " + std::to_string(n) + " samples");
        }
        const auto mel = model.frontend().features(wave);
        if (mel.size() != (size_t) (expected_frames * model.frontend().mels()) ||
            !std::all_of(mel.begin(), mel.end(), [](float v) { return std::isfinite(v) && v >= -2.5f && v <= 4.0f; })) {
            throw std::runtime_error("short-audio features failed for " + std::to_string(n) + " samples");
        }
        // Verify the hop-padded contract directly: partial hops must match zero-padding to whole 160-sample hops.
        if (n % 160 != 0) {
            std::vector<float> padded = wave;
            padded.resize((size_t) expected_frames * 160, 0.0f);
            if (mel != model.frontend().features(padded)) {
                throw std::runtime_error("hop-padded features differ from explicit zero-padding at " + std::to_string(n) + " samples");
            }
        }
    }
    const size_t samples = 1200 * (size_t) model.sample_rate();
    std::vector<float> audio(samples);
    if (!model.prompt().tm2s() || model.splitter().bounds(audio).size() != 2) {
        throw std::runtime_error("Mini must keep 20 minutes in one part");
    }
    const auto frames = model.frontend().frames(samples);
    const auto prompt = model.prompt().ids("", {}, model.encoder().tokens(frames), frames);
    if (prompt.audio_rows.size() != 15600 ||
        model.decoder().max_new_tokens() < 22000 ||
        model.decoder().positions(prompt.ids.size()) > model.decoder().max_positions()) {
        throw std::runtime_error("the 20-minute Mini prompt and its output budget do not fit");
    }
    const auto last = prompt.audio_rows.size() - 26;
    const std::vector<int32_t> anchor(prompt.ids.begin() + prompt.audio_rows[last - 1] + 1,
                                      prompt.ids.begin() + prompt.audio_rows[last]);
    if (anchor != model.tokenizer().encode("1198")) throw std::runtime_error("missing last two-second marker (1198)");

    audio.push_back(0.0f);
    try {
        model.recognize(audio, {}, [](double) { return false; });
    } catch (const Error & error) {
        if (error.fault() != Fault::OutOfRange || error.input() != "audio") throw;
        std::printf("Mini keeps 20 minutes in one pass (%zu prompt tokens, 15600 audio, 22000 max_new_tokens) and rejects one sample more.\n",
                    prompt.ids.size());
        return;
    }
    throw std::runtime_error("Mini accepted an overlong recording");
}

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 4) {
        std::fprintf(stderr, "usage: tm2s-check MODEL.gguf cpu|gpu [--mini-20min] [CASE_DIR...]\n");
        return 2;
    }
    try {
        size_t idx = 3;
        bool mini = false;
        while (idx < args.size() && args[idx].rfind("--", 0) == 0) {
            if (args[idx] == "--mini-20min") mini = true;
            else throw std::runtime_error("unknown flag: " + args[idx]);
            ++idx;
        }
        if (!mini && idx == args.size()) {
            throw std::runtime_error("give --mini-20min and/or at least one CASE_DIR");
        }
        auto backend = init_backend(args[2]);
        {
            Recognizer model(args[1], backend);
            const bool quantized = ggml_is_quantized(model.model().tensor("dec.output")->type);
            const ggml_type cache_type = args[2] == "cpu" ? GGML_TYPE_F32 : kCacheType;
            Decoder decoder(model.model(), backend, cache_type, Qwen3Readback::Logits);
            if (mini) check_mini_length(model);
            for (; idx < args.size(); ++idx) run(model, decoder, std::filesystem::u8path(args[idx]), quantized);
        }
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
