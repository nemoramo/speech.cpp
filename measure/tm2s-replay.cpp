// Measures next-token agreement under reference prefixes, independently of free generation.
// Usage: tm2s-replay MODEL.gguf cpu|gpu CASE_DIR...
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include "args.h"
#include "backend.h"
#include "npy.h"
#include "qwen3-asr/recognizer.h"

using namespace qwen3_asr;

static void replay(Recognizer & model, Decoder & decoder, const std::filesystem::path & dir) {
    const auto audio = read_npy((dir / "audio.npy").u8string()).f32;
    const auto expected = read_npy((dir / "response.npy").u8string()).i32;
    const auto frames = model.frontend().frames(audio.size());
    const auto prompt = model.prompt().ids("", {}, model.encoder().tokens(frames), frames);
    if (prompt.ids != read_npy((dir / "prompt.npy").u8string()).i32) throw std::runtime_error("prompt mismatch");
    if (expected.empty() || expected.size() > (size_t) decoder.max_new_tokens()) throw std::runtime_error("invalid response length");
    const auto encoded = model.encoder().encode(model.frontend().features(Frontend::normalize(audio))).value();
    decoder.prefill(decoder.embeddings(prompt, encoded), (int64_t) prompt.ids.size(), [](int64_t) { return true; });
    size_t exact = 0, top2 = 0, prefix = expected.size();
    float worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto & l = decoder.logits();
        const int32_t target = expected[i];
        if (target < 0 || (size_t) target >= l.size()) throw std::runtime_error("reference id out of range");
        const auto best = std::max_element(l.begin(), l.end());
        if (best - l.begin() == target) {
            ++exact;
            ++top2;
        } else {
            prefix = std::min(prefix, i);
            if (std::count_if(l.begin(), l.end(), [&](float x) { return x > l[target]; }) < 2) ++top2;
            worst = std::max(worst, *best - l[target]);
        }
        if (i + 1 < expected.size()) decoder.step(target);
    }
    std::printf("%s %zu %zu %zu %zu %.5f\n", dir.filename().u8string().c_str(), expected.size(), exact, top2, prefix, worst);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 4) {
        std::fprintf(stderr, "usage: tm2s-replay MODEL.gguf cpu|gpu CASE_DIR...\n");
        return 2;
    }
    try {
        auto backend = init_backend(args[2]);
        {
            Recognizer model(args[1], backend);
            Decoder decoder(model.model(), backend, kCacheType, Qwen3Readback::Logits);
            std::puts("case tokens top1 top2 common_prefix largest_logit_gap");
            for (size_t i = 3; i < args.size(); ++i) replay(model, decoder, std::filesystem::u8path(args[i]));
        }
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
