// Checks every TM2S prompt against a reference and times TM2S inference (default: json-antirep).
// Usage: tm2s-timing MODEL.gguf cpu|gpu RUNS [--decoding MODE] [--clamp-speakers] [--speaker-count N] CASE_DIR...
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include "args.h"
#include "backend.h"
#include "json.h"
#include "npy.h"
#include "qwen3-asr/recognizer.h"

using namespace qwen3_asr;
using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static void run(Recognizer & model, const std::filesystem::path & dir, int runs, const RecognitionRequest & request) {
    const auto audio = read_npy((dir / "audio.npy").u8string()).f32;
    const auto expected = read_npy((dir / "prompt.npy").u8string()).i32;
    if (audio.empty() || expected.empty()) throw std::runtime_error("empty reference or wrong data type");
    const auto frames = model.frontend().frames(audio.size());
    const auto prompt = model.prompt().ids("", {}, model.encoder().tokens(frames), frames);
    if (prompt.ids != expected) {
        const auto diff = std::mismatch(prompt.ids.begin(), prompt.ids.end(), expected.begin(), expected.end());
        throw std::runtime_error(dir.filename().u8string() + ": prompt mismatch at " +
                                 std::to_string(diff.first - prompt.ids.begin()) + " of " +
                                 std::to_string(prompt.ids.size()) + " vs " + std::to_string(expected.size()));
    }
    for (int r = 0; r < runs; ++r) {
        std::vector<PartReport> reports;
        const auto start = Clock::now();
        auto result = model.recognize(audio, request, [](double) { return true; }, &reports);
        const double wall = elapsed(start);
        const auto & part = reports.at(0);
        std::printf("{\"case\":%s,\"run\":%d,\"audio\":%.6f,\"wall\":%.6f,\"frontend\":%.6f,\"encoder\":%.6f,"
                    "\"prefill\":%.6f,\"decode\":%.6f,\"prompt_tokens\":%zu,\"tokens\":%zu,\"limited\":%s,\"text\":%s}\n",
                    json_string(dir.filename().u8string()).c_str(), r, (double) audio.size() / model.sample_rate(),
                    wall, part.frontend, part.encoder, part.prefill, part.decode, (size_t) part.prompt_rows, part.ids.size(),
                    result.limited ? "true" : "false", json_string(result.text).c_str());
        std::fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 5) {
        std::fprintf(stderr, "usage: tm2s-timing MODEL.gguf cpu|gpu RUNS [--decoding MODE] [--clamp-speakers] [--speaker-count N] CASE_DIR...\n");
        return 2;
    }
    try {
        const auto start = Clock::now();
        const int runs = std::stoi(args[3]);
        if (runs < 0) throw std::runtime_error("use zero runs to check only prompts");
        RecognitionRequest base;
        base.decoding = Decoding::JsonAntiRep;
        struct Item {
            std::filesystem::path dir;
            RecognitionRequest req;
        };
        std::vector<Item> items;
        for (size_t i = 4; i < args.size(); ++i) {
            if (args[i] == "--decoding") {
                if (i + 1 >= args.size()) throw std::runtime_error("missing value for --decoding");
                base.decoding = parse_decoding(args[++i]);
            } else if (args[i] == "--clamp-speakers") {
                base.clamp_speakers = true;
            } else if (args[i] == "--speaker-count") {
                if (i + 1 >= args.size()) throw std::runtime_error("missing value for --speaker-count");
                const std::string & v = args[++i];
                base.speaker_count = (v == "auto" || v == "none") ? std::nullopt : std::optional<int>(std::stoi(v));
            } else {
                items.push_back({std::filesystem::u8path(args[i]), base});
            }
        }
        if (items.empty()) throw std::runtime_error("give at least one case directory");
        auto backend = init_backend(args[2]);
        {
            Recognizer model(args[1], backend);
            if (!model.prompt().tm2s()) throw std::runtime_error("expected TM2S weights");
            std::fprintf(stderr, "backend=%s threads=%d load_s=%.4f\n", ggml_backend_name(backend), default_threads(), elapsed(start));
            for (const auto & item : items) run(model, item.dir, runs, item.req);
        }
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
