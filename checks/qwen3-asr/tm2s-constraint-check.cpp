// Tests ordered JSON schema, parser, repetition guards and oracle speaker_count constraints against the TM2S vocabulary.
// Usage: tm2s-constraint-check MODEL.gguf
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "args.h"
#include "qwen3-asr/layout.h"
#include "qwen3-asr/tm2s.h"
#include "qwen3-asr/tokenizer.h"
#include "text-join.h"

using namespace qwen3_asr;

static void require(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

static const std::string root = R"({"speaker_count":2,"segments":[)";
static const std::string segment = R"({"speaker":"speaker_0","start_s":0.0,"end_s":1.2,"text":")";

static void check_schema() {
    const auto valid = [](const std::string & text, Tm2sOptions opts = {}) {
        Tm2sGrammar state(opts);
        for (char c : text) {
            if (!state.accept(std::string_view(&c, 1))) return false;
        }
        return state.complete();
    };
    require(valid(R"( { "speaker_count" : 0 , "segments" : [ ] } )"), "empty array");
    require(valid(root + segment + R"(引号\"🙂\\\n\u8bed\uD83D\uDE42"},{"speaker":"speaker_99","start_s":2,"end_s":3.4e+1,"text":"ok"}]})"),
            "valid escapes, surrogate pair and UTF-8 across token boundaries");
    require(!valid(root + segment + "hi"), "truncated JSON");
    require(!valid(root + segment + "hi\"}]}\n{}"), "extra object");
    require(!valid(root + segment + R"(\x20"}]})"), "unknown escape");
    require(!valid(root + segment + "\xc0\xaf\"}]}"), "overlong UTF-8");
    require(!valid(root + segment + "hi\n\"}]}"), "raw newline");
    require(!valid(root + segment + "hi\"},]}"), "trailing comma");
    require(!valid(R"({"segments":[],"speaker_count":0})"), "field order");
    require(!valid(R"({"speaker_count":1.2,"segments":[]})"), "fractional count");
    require(!valid(R"({"speaker_count":-1,"segments":[]})"), "negative speaker_count");
    require(!valid(R"({"speaker_count":1,"segments":[]})"), "empty segments when speaker_count > 0");
    require(!valid(R"({"speaker_count":0,"segments":[{"speaker":"speaker_0","start_s":0.0,"end_s":1.0,"text":"hi"}]})"),
            "non-empty segments when speaker_count is 0");
    require(!valid(root + segment + "\"}]}"), "empty segment text");
    require(!valid(root + segment + "   \"}]}"), "whitespace-only segment text");
    require(!valid(root + segment + R"(\t"}]})"), "escaped tab-only segment text");
    require(!valid(root + segment + R"(\u0020"}]})"), "escaped space-only segment text");
    require(!valid(root + segment + R"(\u3000"}]})"), "escaped ideographic-space-only segment text");
    require(!valid(root + segment + R"(\uD800"}]})"), "unpaired high surrogate");
    require(!valid(root + segment + R"(\uDC00"}]})"), "unpaired low surrogate");
    require(!valid(root + segment + R"(\uD800x"}]})"), "high surrogate followed by non-escape");
    require(!valid(root + segment + R"(\uD800\u0041"}]})"), "high surrogate followed by BMP escape");
    require(!valid(root + segment + R"(a\u0000b"}]})"), "embedded NUL escape");

    // Incremental Unicode escape validation must reject impossible prefixes immediately (zero dead ends).
    {
        Tm2sGrammar inc;
        require(inc.accept(root + segment + R"(\uD)"), "high-surrogate prefix \\uD");
        Tm2sGrammar bad_low = inc;
        require(!bad_low.accept("C"), "unpaired low surrogate rejected at 2nd hex digit");
        require(inc.accept(R"(83D\u)"), "valid high surrogate followed by \\u");
        Tm2sGrammar bad_hi1 = inc;
        require(!bad_hi1.accept("0"), "low-surrogate continuation rejects non-D 1st hex digit");
        require(inc.accept("D"), "low-surrogate continuation accepts D");
        Tm2sGrammar bad_hi2 = inc;
        require(!bad_hi2.accept("8"), "low-surrogate continuation rejects <C 2nd hex digit");
        require(inc.accept(R"(E42"}]})"), "valid low surrogate completes pair");
        require(inc.complete(), "surrogate pair closes JSON");
    }
    {
        Tm2sGrammar nul;
        require(nul.accept(root + segment + R"(a\u000)"), "three zeros before 4th hex digit");
        require(!nul.accept("0"), "\\u0000 rejected on 4th hex digit");
        require(nul.accept(R"(1"}]})"), "\\u0001 accepted");
    }
    require(!valid(root + R"({"speaker":"speaker_0","start_s":-0.5,"end_s":1.2,"text":"x"}]})"), "negative start_s");
    require(!valid(root + R"({"speaker":"speaker_0","start_s":1.2,"end_s":1.2,"text":"x"}]})"), "zero-length segment");
    require(!valid(root + R"({"speaker":"speaker_0","start_s":1.40,"end_s":140e-2,"text":"x"}]})"), "mathematically equal timestamps");
    require(!valid(root + R"({"speaker":"speaker_0","start_s":2.0,"end_s":1.2,"text":"x"}]})"), "reversed timestamps");
    for (auto bad : {"Speaker_0", "speaker_00", "speaker_100", "speaker_"}) {
        std::string s = segment;
        require(!valid(root + s.replace(s.find("speaker_0"), 9, bad) + "x\"}]}"), "speaker pattern");
    }
    for (auto bad : {"01", "1.", "1e", "NaN", "+2"}) {
        std::string s = segment;
        require(!valid(root + s.replace(s.find("0.0"), 3, bad) + "x\"}]}"), "invalid number");
    }

    // Speaker-ID upper-bound clamping (digit-by-digit, zero dead-ends).
    Tm2sOptions clamp3;
    clamp3.max_speakers = 3;
    require(valid(R"({"speaker_count":3,"segments":[{"speaker":"speaker_0","start_s":0.0,"end_s":1.0,"text":"a"},{"speaker":"speaker_2","start_s":1.0,"end_s":2.0,"text":"b"}]})", clamp3),
            "clamped speaker IDs within [0, 3)");
    require(!valid(R"({"speaker_count":3,"segments":[{"speaker":"speaker_3","start_s":0.0,"end_s":1.0,"text":"a"}]})", clamp3),
            "clamped speaker ID >= max_speakers");
    Tm2sGrammar partial(clamp3);
    require(partial.accept(R"({"speaker_count":3,"segments":[{"speaker":"speaker_)"), "partial prefix before speaker digit");
    require(!partial.accept("3"), "out-of-range speaker digit rejected immediately to prevent dead-ends");
    require(partial.accept("2"), "in-range speaker digit accepted");
    require(!partial.accept("0"), "second digit making 20 >= 3 rejected immediately");
    require(partial.accept("\""), "closing quote after valid digit");

    // Output parser shares strict grammar + semantic validation.
    std::vector<Tm2sSegment> segs;
    require(parse_tm2s_output(R"({"speaker_count":0,"segments":[]})", segs) && segs.empty(), "parse empty segments");
    require(parse_tm2s_output(
                R"({"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.12,"end_s":1.5,"text":"hi \"a\"\u4e2d\uD83D\uDE42"},{"speaker":"speaker_1","start_s":1.0,"end_s":2.25,"text":"ok"}]})",
                segs),
            "parse valid TM2S JSON");
    require(segs.size() == 2 && segs[0].speaker == 0 && std::fabs(segs[0].start_s - 0.12) < 1e-9 &&
                segs[0].text == "hi \"a\"中🙂" && segs[1].speaker == 1 && segs[1].text == "ok",
            "parsed segment values");
    require(parse_tm2s_output(R"({"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.0,"end_s":1.0,"text":"solo"}]})", segs),
            "declared speaker_count acts as upper bound when fewer speakers speak");
    require(!parse_tm2s_output(R"({"speaker_count":2,"segments":[{"speaker":"speaker_1","start_s":0.0,"end_s":1.0,"text":"a"}]})", segs),
            "parser rejects speakers not starting at 0");
    require(!parse_tm2s_output(
                R"({"speaker_count":3,"segments":[{"speaker":"speaker_0","start_s":0.0,"end_s":1.0,"text":"a"},{"speaker":"speaker_2","start_s":1.0,"end_s":2.0,"text":"b"}]})",
                segs),
            "parser rejects skipped speaker IDs violating first-appearance order");
    require(!parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0")", segs), "truncated JSON fails parse");
    require(!parse_tm2s_output(R"({"speaker_count":0.2,"segments":[]})", segs), "parser rejects fractional count");
    require(!parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_00","start_s":0.0,"end_s":1.0,"text":"a"}]})", segs),
            "parser rejects speaker_00");
    require(!parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":2.0,"end_s":1.0,"text":"a"}]})", segs),
            "parser rejects reversed times");
    require(!parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":1.0,"end_s":2.0,"text":"a"},{"speaker":"speaker_0","start_s":0.5,"end_s":1.5,"text":"b"}]})", segs),
            "parser rejects non-monotonic start_s");

    Tm2sOptions bounded;
    bounded.clamp_to_header_count = true;
    bounded.max_duration_s = 0.0099375;
    auto oob_spk = parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_1","start_s":0.0,"end_s":0.005,"text":"a"}]})", bounded);
    require(oob_spk.closed && !oob_spk.valid && oob_spk.segments.size() == 1, "parser flags speaker >= speaker_count");
    auto overrun = parse_tm2s_output(R"({"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0.0,"end_s":0.03,"text":"a"}]})", bounded);
    require(overrun.closed && !overrun.valid && overrun.segments.size() == 1, "parser flags any end_s exceeding exact audio duration");

    // Unicode-aware segment joining avoids stray spaces before closing ASCII punctuation and between unspaced scripts.
    require(text_separator("hello", "world") == " ", "space between Latin words");
    require(text_separator("hello", ", world").empty(), "no space before closing ASCII punctuation");
    require(text_separator("hello", ". Next").empty(), "no space before period");
    require(text_separator("你好", "世界").empty(), "no space between CJK segments");
}

static void check_guards(const Tokenizer & tok) {
    auto feed = [&](Tm2sConstraint & state, const std::string & bytes) {
        for (auto id : tok.encode(bytes)) require(state.accept(id, tok.piece(id)), "valid continuation rejected");
    };
    const int32_t tok_a = tok.encode("a").at(0);
    const int32_t tok_b = tok.encode("b").at(0);
    const int32_t tok_I = tok.encode("I").at(0);
    const auto quote_I_ids = tok.encode("\"I");
    require(quote_I_ids.size() == 1 && tok.piece(quote_I_ids[0]) == "\"I", "expected single-token \"I in vocabulary");
    const int32_t tok_quote_I = quote_I_ids[0];

    Tm2sConstraint words(tok, true);
    feed(words, root + segment);
    for (int i = 0; i < 4; ++i) {
        require(words.penalty(tok_a) == 0, "short response suppressed");
        require(words.accept(tok_a, tok.piece(tok_a)), "text token");
    }
    require(words.penalty(tok_a) == 50 && !words.penalty(tok_b), "one-token loop");
    feed(words, "\"}," + segment);
    require(!words.penalty(tok_a), "penalty leaked across turns");
    for (int i = 0; i < 3; ++i) {
        require(words.accept(tok_a, tok.piece(tok_a)) && words.accept(tok_b, tok.piece(tok_b)), "multi-token pattern");
    }
    require(words.penalty(tok_a) == 50, "multi-token loop");

    // Starting a turn with cross-delimiter `"I` must not delay intra-turn loop detection by one token.
    Tm2sConstraint quote_loop(tok, true);
    feed(quote_loop, root + R"({"speaker":"speaker_0","start_s":0.0,"end_s":1.2,"text":)");
    require(quote_loop.accept(tok_quote_I, tok.piece(tok_quote_I)), "open with \"I");
    for (int i = 0; i < 3; ++i) {
        require(quote_loop.penalty(tok_I) == 0, "first four I tokens unpenalized");
        require(quote_loop.accept(tok_I, tok.piece(tok_I)), "repeat I");
    }
    require(quote_loop.penalty(tok_I) == 50, "5th I penalized immediately after starting with \"I");

    // Whole-object copy guard penalizes text-bearing tokens, never standalone opening or closing quotes.
    Tm2sConstraint turns(tok, true);
    feed(turns, root);
    const auto turn = segment + "yes\"},";
    feed(turns, turn);
    feed(turns, turn);
    for (auto id : tok.encode(R"({"speaker":"speaker_0","start_s":0.0,"end_s":1.2,"text":)")) {
        require(!turns.penalty(id), "whole-object guard penalized pre-text JSON");
        require(turns.accept(id, tok.piece(id)), "duplicate turn prefix");
    }
    const int32_t tok_quote = tok.encode("\"").at(0);
    require(!turns.penalty(tok_quote), "whole-object guard penalized standalone opening quote");
    require(turns.accept(tok_quote, tok.piece(tok_quote)), "opening quote");
    const int32_t tok_yes = tok.encode("yes").at(0);
    require(turns.penalty(tok_yes) == 50, "third identical object text went unnoticed");
    require(turns.accept(tok_yes, tok.piece(tok_yes)), "duplicate turn text");
    require(!turns.penalty(tok_quote), "whole-object guard penalized standalone closing quote");

    auto make_seg = [](int spk, double st, double en, const std::string & txt) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), R"({"speaker":"speaker_%d","start_s":%.2f,"end_s":%.2f,"text":")", spk, st, en);
        return std::string(buf) + txt + "\"},";
    };

    // Rule B content-token threshold: single-token `interesting` is allowed up to 9 times, while 3-token `123` is caught on the 5th.
    const auto interesting_ids = tok.encode("interesting");
    require(interesting_ids.size() == 1, "expected single-token interesting");
    Tm2sConstraint single_long(tok, true);
    feed(single_long, root);
    for (int i = 0; i < 8; ++i) {
        feed(single_long, make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "interesting"));
    }
    feed(single_long, R"({"speaker":"speaker_0","start_s":16.00,"end_s":17.00,"text":")");
    require(!single_long.penalty(interesting_ids[0]), "single-token word falsely treated as multi-token");

    const auto num123_ids = tok.encode("123");
    require(num123_ids.size() == 3, "expected 3-token 123");
    Tm2sConstraint short_3tok(tok, true);
    feed(short_3tok, root);
    for (int i = 0; i < 4; ++i) {
        feed(short_3tok, make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "123"));
    }
    feed(short_3tok, R"({"speaker":"speaker_0","start_s":8.00,"end_s":9.00,"text":")");
    require(short_3tok.penalty(num123_ids[0]) == 50, "3-token short text missed multi-token cap");

    // Partial UTF-8 token pieces must still count toward Rule B's 3-token threshold (e.g. `诶。` = 3 BPE tokens).
    const auto split_utf8_ids = tok.encode("诶。");
    require(split_utf8_ids.size() == 3, "expected 3-token split-UTF8 sequence for 诶。");
    Tm2sConstraint split_utf8(tok, true);
    feed(split_utf8, root);
    for (int i = 0; i < 4; ++i) {
        feed(split_utf8, make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "诶。"));
    }
    feed(split_utf8, R"({"speaker":"speaker_0","start_s":8.00,"end_s":9.00,"text":")");
    require(split_utf8.accept(split_utf8_ids[0], tok.piece(split_utf8_ids[0])), "partial UTF-8 lead piece accepted");
    require(split_utf8.penalty(split_utf8_ids[1]) == 50, "3-token split-UTF8 text missed multi-token cap");

    // Constant backchannels: 9th allowed, 10th penalized by Rule B.
    Tm2sConstraint backchannels(tok, true);
    feed(backchannels, root);
    for (int i = 0; i < 9; ++i) {
        for (auto id : tok.encode(make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "嗯。"))) {
            require(!backchannels.penalty(id), "distinct backchannels suppressed before 10th");
            require(backchannels.accept(id, tok.piece(id)), "backchannel syntax");
        }
    }
    feed(backchannels, R"({"speaker":"speaker_1","start_s":18.00,"end_s":19.00,"text":")");
    require(backchannels.penalty(tok.encode("嗯。").at(0)) == 50, "10th identical short segment went unnoticed");

    // Rule A with cross-delimiter tokens `"I`, `:"-` (TextColon -> Quote -> Text), and split escaped quote `\"`.
    Tm2sConstraint ghost(tok, true);
    feed(ghost, root);
    feed(ghost, make_seg(0, 1272.64, 1273.60, "I"));
    feed(ghost, R"({"speaker":"speaker_1","start_s":1272.64,"end_s":1273.60,"text":)");
    require(ghost.accept(tok_quote_I, tok.piece(tok_quote_I)), "cross-delimiter \"I token");
    require(ghost.accept(99, "\"},{\"speaker\":\"speaker_0\","), "cross-boundary segment transition");
    feed(ghost, R"("start_s":1274.08,"end_s":1275.04,"text":"I"},)");
    feed(ghost, R"({"speaker":"speaker_1","start_s":1274.08,"end_s":1275.04,"text":)");
    require(ghost.penalty(tok_quote_I) == 50, "cross-delimiter \"I bypassed Rule A");
    feed(ghost, "\"");
    require(ghost.penalty(tok_I) == 50, "standalone I bypassed Rule A");

    const auto colon_dash = tok.encode(":\"-");
    require(colon_dash.size() == 1 && tok.piece(colon_dash[0]) == ":\"-", "expected single-token :\"- in vocabulary");
    Tm2sConstraint colon_cross(tok, true);
    feed(colon_cross, root);
    for (int i = 0; i < 9; ++i) feed(colon_cross, make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "-"));
    feed(colon_cross, R"({"speaker":"speaker_1","start_s":18.00,"end_s":19.00,"text")");
    require(colon_cross.penalty(colon_dash[0]) == 50, "TextColon cross-delimiter token :\"- bypassed blocked_texts");

    // Merged key-closing delimiter token `":"+` starting from TextKey (`"text` -> `":"+`).
    const auto text_plus_ids = tok.encode(R"("text":"+ )");
    require(text_plus_ids.size() >= 2 && tok.piece(text_plus_ids[0]) == "\"text" && tok.piece(text_plus_ids[1]) == "\":\"+",
            "expected [\"text, \":\"+] tokenization");
    Tm2sConstraint key_cross(tok, true);
    feed(key_cross, root);
    for (int i = 0; i < 9; ++i) feed(key_cross, make_seg(i % 2, 2.0 * i, 2.0 * i + 1.0, "+"));
    feed(key_cross, R"({"speaker":"speaker_1","start_s":18.00,"end_s":19.00,)");
    require(key_cross.accept(text_plus_ids[0], tok.piece(text_plus_ids[0])), "partial TextKey token \"text");
    require(key_cross.penalty(text_plus_ids[1]) == 50, "TextKey cross-delimiter token \":\"+ bypassed blocked_texts");

    // Split escaped quote: `\` at end of one token, `"I` at start of next token.
    Tm2sConstraint split_esc(tok, true);
    feed(split_esc, root);
    for (int i = 0; i < 4; ++i) feed(split_esc, make_seg(0, 2.0 * i, 2.0 * i + 1.0, R"(a\"I)"));
    feed(split_esc, R"({"speaker":"speaker_0","start_s":8.00,"end_s":9.00,"text":"a)");
    require(split_esc.accept(tok.encode("\\").at(0), "\\"), "split escape backslash");
    require(split_esc.penalty(tok_quote_I) == 50, "split escaped quote bypassed blocked_texts");

    // Rule C (pair cycle A,A,B,B,A,A,B,B) and Rule D (pair-echo shadowing).
    Tm2sConstraint pcycle(tok, true);
    feed(pcycle, root);
    const char * seq[] = {"I", "I", "mean,", "mean,", "I", "I", "mean,", "mean,"};
    for (int i = 0; i < 8; ++i) feed(pcycle, make_seg(i % 2, 390.0 + 1.5 * i, 391.0 + 1.5 * i, seq[i]));
    feed(pcycle, R"({"speaker":"speaker_0","start_s":402.00,"end_s":403.00,"text":")");
    require(pcycle.penalty(tok_I) == 50, "pair cycle loop went unnoticed");

    Tm2sConstraint shadow(tok, true);
    feed(shadow, root);
    const char * sh[] = {"you", "you", "could", "could", "describe", "describe", "for"};
    for (int i = 0; i < 7; ++i) feed(shadow, make_seg(i % 2, 50.0 + 1.0 * i, 51.0 + 1.0 * i, sh[i]));
    feed(shadow, R"({"speaker":"speaker_1","start_s":57.00,"end_s":58.00,"text":")");
    require(shadow.penalty(tok.encode("for").at(0)) == 50, "pair-echo shadowing went unnoticed");

    // Verify oracle speaker_count prefix tokenization matches BPE boundary cleanly for 0, 1, 2, 12.
    for (int k : {0, 1, 2, 12}) {
        const std::string pfx = "{\"speaker_count\":" + std::to_string(k) + ",\"segments";
        const std::string full = pfx + (k == 0 ? "\":[]}" : "\":[{\"");
        const auto pfx_ids = tok.encode(pfx);
        const auto full_ids = tok.encode(full);
        require(full_ids.size() > pfx_ids.size() && std::equal(pfx_ids.begin(), pfx_ids.end(), full_ids.begin()),
                "oracle speaker_count prefix split a merged BPE token");
        Tm2sOptions opts;
        opts.max_speakers = k;
        Tm2sConstraint c(tok, true, opts);
        for (int32_t id : pfx_ids) require(c.accept(id, tok.piece(id)), "oracle prefix rejected by grammar");
    }
}

static void check_selection(const ModelFile & file, const Tokenizer & tok) {
    auto eos = file.i32_array("qwen3-asr.generation.eos_ids");
    const int32_t open = tok.encode("{").at(0), bad = tok.encode("!").at(0);
    std::vector<float> logits(file.u32("qwen3-asr.decoder.vocab_size"), -std::numeric_limits<float>::infinity());
    logits.at(eos.at(0)) = 20;
    logits.at(bad) = 10;
    logits.at(open) = 1;
    Tm2sConstraint state(tok, false);
    require(state.pick(logits, eos) == open, "premature EOS or illegal token");
    require(state.accept(1, R"("speaker_count":0,"segments":[]})"), "partial token transition");
    require(state.pick(logits, eos) == eos.front(), "missing EOS after the root object");
}

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() != 2) return 2;
    try {
        check_schema();
        ModelFile file(args[1], layout);
        Tokenizer tok(file);
        check_guards(tok);
        check_selection(file, tok);
        std::puts("TM2S schema, parser, repetition and token selection checks passed.");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
