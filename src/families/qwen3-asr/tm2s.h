#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qwen3_asr {

class Tokenizer;

enum class Decoding { Greedy, Json, JsonAntiRep };

/** TM2S decoding mode names in option choice order, the default first. */
const std::vector<std::string> & decoding_choices();

/** Parses a TM2S decoding mode name ("greedy", "json", "json-antirep"). */
Decoding parse_decoding(std::string_view name);

/** One parsed segment from a TM2S JSON transcript. */
struct Tm2sSegment {
    int speaker = -1;
    double start_s = 0.0;
    double end_s = 0.0;
    std::string text;
};

/** Optional bounds enforced by Tm2sGrammar and parse_tm2s_output(). */
struct Tm2sOptions {
    /** When set, restricts speaker IDs to 0 <= speaker < *max_speakers (and count to *max_speakers when clamped). */
    std::optional<int> max_speakers;
    /**
     * When true, validates each segment speaker against 0 <= speaker < speaker_count (upper bound; fewer distinct
     * speakers than speaker_count may speak in a recording when numbered 0..distinct-1 in order of first appearance).
     */
    bool clamp_to_header_count = false;
    /** When set, validates every completed segment strictly against end_s <= *max_duration_s. */
    std::optional<double> max_duration_s;
};

/** Result of parsing a TM2S JSON object through the shared grammar and semantic validator. */
struct Tm2sParseResult {
    int speaker_count = 0;
    std::vector<Tm2sSegment> segments;
    /** True when the entire input closed a syntactically valid TM2S JSON object. */
    bool closed = false;
    /** True when both closed and all semantic checks (speaker bounds, order, duration) passed. */
    bool valid = false;
    /** Human-readable reason when !valid. */
    std::string error;
};

/** Parses a TM2S JSON transcript with Tm2sGrammar and validates semantic invariants. */
Tm2sParseResult parse_tm2s_output(std::string_view json, const Tm2sOptions & opts = {});

/** Backwards-compatible helper returning true iff parse_tm2s_output() is valid. */
bool parse_tm2s_output(std::string_view json, std::vector<Tm2sSegment> & segments, const Tm2sOptions & opts = {});

/** Summary of what one token piece did inside a Tm2sGrammar transition. */
struct Tm2sTrace {
    bool entered_speaker = false;
    bool entered_text = false;
    bool closed_text = false;
    /** True when this piece consumed at least one payload byte inside a segment's text string (including partial UTF-8/escapes). */
    bool text_touched = false;
    /** Decoded UTF-8 bytes appended to the active (or just-closed) segment text by this piece. */
    std::string text_added;
    /** Any segments whose closing text quote occurred during this piece. */
    std::vector<Tm2sSegment> completed;
};

/**
 * Incremental recognizer for the ordered TM2S JSON schema. Enforces non-negative counts
 * and timestamps, 0 <= start_s < end_s, non-empty non-whitespace decoded text,
 * speaker_count == 0 iff segments == [], valid UTF-8, valid UTF-16 surrogate escapes,
 * and no embedded NUL. Copy before trying a candidate token.
 */
class Tm2sGrammar {
public:
    explicit Tm2sGrammar(Tm2sOptions opts = {}) : opts_(opts) {}

    /** Consumes a nonempty byte piece, which may cross fields or split UTF-8 code points. */
    bool accept(std::string_view bytes, Tm2sTrace * trace = nullptr);
    /** Consumes a single byte. */
    bool accept_byte(unsigned char c) { return consume(c, nullptr); }
    /** Whether an end token is legal now. */
    bool complete() const { return field_ == Done; }
    /** Whether the next byte belongs to the transcript string. */
    bool in_text() const { return field_ == Text; }
    /** Whether the next byte may enter the transcript string (including merged key/delimiter tokens like `":"+`). */
    bool near_text() const { return field_ == Text || field_ == Quote || field_ == TextColon || field_ == TextKey; }
    /** Whether the decoder is inside the speaker field. */
    bool in_speaker() const { return field_ == SpeakerPrefix || field_ == SpeakerId; }
    /** Whether the current segment has parsed start_s and end_s. */
    bool has_times() const { return has_times_; }
    int speaker_count() const { return speaker_count_; }
    int speaker_id() const { return speaker_id_; }
    double start_s() const { return start_s_; }
    double end_s() const { return end_s_; }
    const std::string & cur_text() const { return cur_text_; }

private:
    enum Field {
        Root, CountKey, CountColon, Count, CountComma, SegmentsKey, SegmentsColon, Array, First,
        Object, SpeakerKey, SpeakerColon, SpeakerPrefix, SpeakerId, SpeakerComma,
        StartKey, StartColon, Start, StartComma, EndKey, EndColon, End, EndComma,
        TextKey, TextColon, Quote, Text, CloseObject, More, CloseRoot, Done
    };
    enum Number { Begin, Zero, Integer, Point, Fraction, Exp, ExpSign, Exponent };

    bool consume(unsigned char c, Tm2sTrace * trace);
    bool number(unsigned char c, Tm2sTrace * trace);
    bool text(unsigned char c, Tm2sTrace * trace);
    void emit_code_point(uint32_t cp, Tm2sTrace * trace);
    std::optional<int> active_speaker_limit() const;
    void advance();

    Tm2sOptions opts_;
    Field field_ = Root;
    Number number_ = Begin;
    size_t offset_ = 0;
    bool escaped_ = false;
    bool has_count_ = false;
    int speaker_count_ = 0;
    int speaker_id_ = 0;
    bool has_text_ = false;
    bool has_times_ = false;
    double start_s_ = 0.0;
    double end_s_ = 0.0;
    std::string num_buf_;
    std::string cur_text_;
    int hex_ = 0;
    uint32_t u16_ = 0;
    // Surrogate state: 0 none, 1 expecting '\\', 2 expecting 'u', 3 reading low-surrogate hex digits.
    int low_surrogate_stage_ = 0;
    uint32_t high_surrogate_ = 0;
    int continuation_ = 0;
    uint32_t utf8_cp_ = 0;
    unsigned char low_ = 0x80, high_ = 0xbf;
};

/** Request-local token selection with finite penalties confined to repetitive continuations. */
class Tm2sConstraint {
public:
    Tm2sConstraint(const Tokenizer & tokenizer, bool anti_rep, Tm2sOptions opts = {})
        : tokenizer_(tokenizer), anti_rep_(anti_rep), grammar_(opts) {}

    /** Picks the highest scoring legal token, committing its grammar and repetition state. */
    int32_t pick(const std::vector<float> & logits, const std::vector<int32_t> & eos);
    /** Tracks a selected token and its original bytes, including cross-delimiter tokens. */
    bool accept(int32_t id, std::string_view piece);
    /** The finite adjustment for a token at the current prefix. */
    float penalty(int32_t id) const;

private:
    struct SegmentRec {
        bool has_times = false;
        double start_s = 0.0;
        double end_s = 0.0;
        std::string text;
        size_t text_tokens = 0;
        bool dup_ts_same = false;
    };

    struct StepGuard {
        std::vector<std::string> blocked_texts;
        std::vector<std::string> intra_hard_pieces;
        std::optional<int32_t> whole_object_id;
        bool check_win32 = false;
    };

    StepGuard prepare_step() const;
    float eval_penalty(const StepGuard & guard, int32_t id, const Tm2sTrace & trace) const;
    void commit(int32_t id, const Tm2sGrammar & next_grammar, const Tm2sTrace & trace);

    const Tokenizer & tokenizer_;
    bool anti_rep_;
    Tm2sGrammar grammar_;
    std::vector<int32_t> history_;
    std::vector<size_t> speakers_;
    std::vector<std::string> cur_text_pieces_;
    size_t cur_text_tokens_ = 0;
    std::vector<SegmentRec> recent_segs_;
};

}  // namespace qwen3_asr
