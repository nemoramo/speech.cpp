#include "tm2s.h"

#include <cmath>
#include <locale>
#include <sstream>
#include <string>

#include "error.h"
#include "unicode.h"

namespace qwen3_asr {

namespace {

bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');
}

unsigned hex_val(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    return 10 + (c >= 'a' ? c - 'a' : c - 'A');
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

// Correctly rounded, locale-independent parser for non-negative JSON numbers already syntax-checked by Tm2sGrammar.
bool parse_nonneg_number(std::string_view s, double & out) {
    if (s.empty()) return false;
    std::istringstream iss{std::string(s)};
    iss.imbue(std::locale::classic());
    double val = 0.0;
    if (!(iss >> val) || !iss.eof() || !std::isfinite(val) || val < 0.0) return false;
    out = val;
    return true;
}

bool parse_nonneg_int(std::string_view s, int & out) {
    if (s.empty() || s.size() > 6) return false;
    int val = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        val = val * 10 + (ch - '0');
    }
    out = val;
    return true;
}

}  // namespace

const std::vector<std::string> & decoding_choices() {
    static const std::vector<std::string> kChoices = {"json-antirep", "json", "greedy"};
    return kChoices;
}

Decoding parse_decoding(std::string_view name) {
    static constexpr Decoding kModes[] = {Decoding::JsonAntiRep, Decoding::Json, Decoding::Greedy};
    const auto & choices = decoding_choices();
    for (size_t i = 0; i < choices.size(); ++i) {
        if (name == choices[i]) return kModes[i];
    }
    throw Error(Fault::InvalidArgument, "expected decoding mode greedy, json or json-antirep", "decoding");
}

std::optional<int> Tm2sGrammar::active_speaker_limit() const {
    std::optional<int> limit = opts_.max_speakers;
    if (opts_.clamp_to_header_count && has_count_) {
        limit = limit ? std::min(*limit, speaker_count_) : speaker_count_;
    }
    return limit;
}

void Tm2sGrammar::advance() {
    field_ = static_cast<Field>(field_ + 1);
    offset_ = 0;
    number_ = Begin;
    num_buf_.clear();
    if (field_ == SpeakerPrefix) {
        has_times_ = false;
        speaker_id_ = 0;
    }
    if (field_ == Text) {
        has_text_ = false;
        cur_text_.clear();
    }
}

void Tm2sGrammar::emit_code_point(uint32_t cp, Tm2sTrace * trace) {
    const size_t before = cur_text_.size();
    append_utf8(cur_text_, cp);
    if (!python_space(cp)) has_text_ = true;
    if (trace) trace->text_added.append(cur_text_.data() + before, cur_text_.size() - before);
}

bool Tm2sGrammar::accept(std::string_view bytes, Tm2sTrace * trace) {
    if (bytes.empty()) return false;
    for (unsigned char c : bytes) {
        if (!consume(c, trace)) return false;
    }
    return true;
}

bool Tm2sGrammar::consume(unsigned char c, Tm2sTrace * trace) {
    if (field_ == Text) return text(c, trace);
    if (field_ == SpeakerId) {
        if (c == '"' && offset_) {
            advance();
            return true;
        }
        if (c < '0' || c > '9' || offset_ >= 2) return false;
        const int next_id = offset_ == 0 ? (c - '0') : speaker_id_ * 10 + (c - '0');
        // Check the speaker bound on every digit so multi-token speaker IDs can never enter a dead end.
        if (const auto limit = active_speaker_limit(); limit && next_id >= *limit) return false;
        speaker_id_ = next_id;
        offset_ = !offset_ && c == '0' ? 2 : offset_ + 1;
        return true;
    }
    if (!offset_ && number_ == Begin && is_ws(c)) return true;
    if (field_ == Count || field_ == Start || field_ == End) return number(c, trace);
    if (field_ == First || field_ == More) {
        if (c == ']') {
            // speaker_count > 0 must emit at least one segment; speaker_count == 0 must emit [].
            if (field_ == First && speaker_count_ > 0) return false;
            field_ = CloseRoot;
        } else if (field_ == First && c == '{' && speaker_count_ > 0) {
            field_ = SpeakerKey;
        } else if (field_ == More && c == ',') {
            field_ = Object;
        } else {
            return false;
        }
        return true;
    }
    static constexpr std::string_view literals[] = {
        "{", "\"speaker_count\"", ":", "", ",", "\"segments\"", ":", "[", "",
        "{", "\"speaker\"", ":", "\"speaker_", "", ",",
        "\"start_s\"", ":", "", ",", "\"end_s\"", ":", "", ",",
        "\"text\"", ":", "\"", "", "}", "", "}", ""
    };
    static_assert(sizeof(literals) / sizeof(*literals) == Done + 1);
    auto word = literals[field_];
    if (word.empty() || c != word[offset_]) return false;
    if (++offset_ == word.size()) {
        const Field finished = field_;
        advance();
        if (trace) {
            if (finished == SpeakerColon) trace->entered_speaker = true;
            if (finished == Quote) trace->entered_text = true;
        }
    }
    return true;
}

bool Tm2sGrammar::number(unsigned char c, Tm2sTrace * trace) {
    const bool digit = c >= '0' && c <= '9';
    if (number_ == Begin) {
        if (!digit) return false;
        if (field_ == Count && opts_.max_speakers && (c - '0') > *opts_.max_speakers) return false;
        number_ = c == '0' ? Zero : Integer;
        num_buf_.push_back(static_cast<char>(c));
    } else if (number_ == Integer && digit) {
        if (field_ == Count) {
            if (num_buf_.size() >= 2) return false;
            const int next_count = (num_buf_[0] - '0') * 10 + (c - '0');
            if (opts_.max_speakers && next_count > *opts_.max_speakers) return false;
        }
        num_buf_.push_back(static_cast<char>(c));
    } else if (field_ != Count && (number_ == Zero || number_ == Integer) && c == '.') {
        number_ = Point;
        num_buf_.push_back(static_cast<char>(c));
    } else if ((number_ == Point || number_ == Fraction) && digit) {
        number_ = Fraction;
        num_buf_.push_back(static_cast<char>(c));
    } else if (field_ != Count && (number_ == Integer || number_ == Zero || number_ == Fraction) && (c == 'e' || c == 'E')) {
        number_ = Exp;
        num_buf_.push_back(static_cast<char>(c));
    } else if (number_ == Exp && (c == '+' || c == '-')) {
        number_ = ExpSign;
        num_buf_.push_back(static_cast<char>(c));
    } else if ((number_ == Exp || number_ == ExpSign || number_ == Exponent) && digit) {
        number_ = Exponent;
        num_buf_.push_back(static_cast<char>(c));
    } else {
        if (number_ != Integer && number_ != Zero && number_ != Fraction && number_ != Exponent) return false;
        if (field_ == Count) {
            int count = 0;
            if (!parse_nonneg_int(num_buf_, count) || count > 99) return false;
            if (opts_.max_speakers && count > *opts_.max_speakers) return false;
            speaker_count_ = count;
            has_count_ = true;
        } else {
            double val = 0.0;
            if (!parse_nonneg_number(num_buf_, val)) return false;
            if (field_ == Start) {
                start_s_ = val;
            } else if (field_ == End) {
                if (!(val > start_s_)) return false;
                end_s_ = val;
                has_times_ = true;
            }
        }
        advance();
        return consume(c, trace);
    }
    return true;
}

bool Tm2sGrammar::text(unsigned char c, Tm2sTrace * trace) {
    auto mark_touched = [&]() {
        if (trace) trace->text_touched = true;
    };
    if (low_surrogate_stage_ == 1) {
        if (c != '\\') return false;
        low_surrogate_stage_ = 2;
        mark_touched();
        return true;
    }
    if (low_surrogate_stage_ == 2) {
        if (c != 'u') return false;
        low_surrogate_stage_ = 3;
        hex_ = 4;
        u16_ = 0;
        mark_touched();
        return true;
    }
    if (continuation_) {
        if (c < low_ || c > high_) return false;
        utf8_cp_ = (utf8_cp_ << 6) | (c & 0x3fu);
        --continuation_;
        low_ = 0x80;
        high_ = 0xbf;
        mark_touched();
        if (continuation_ == 0) emit_code_point(utf8_cp_, trace);
        return true;
    }
    if (hex_) {
        if (!is_hex(c)) return false;
        const unsigned d = hex_val(c);
        // Reject impossible surrogate ranges and \u0000 as soon as the prefix settles so decoding never enters a dead end.
        if (low_surrogate_stage_ == 3) {
            if (hex_ == 4 && d != 0xd) return false;
            if (hex_ == 3 && d < 0xc) return false;
        } else {
            if (hex_ == 3 && (u16_ & 0xfu) == 0xd && d >= 0xc) return false;
            if (hex_ == 1 && u16_ == 0 && d == 0) return false;
        }
        u16_ = (u16_ << 4) | d;
        mark_touched();
        if (--hex_ == 0) {
            if (low_surrogate_stage_ == 3) {
                low_surrogate_stage_ = 0;
                const uint32_t cp = 0x10000u + (((high_surrogate_ - 0xd800u) << 10) | (u16_ - 0xdc00u));
                emit_code_point(cp, trace);
            } else if (u16_ >= 0xd800 && u16_ <= 0xdbff) {
                high_surrogate_ = u16_;
                low_surrogate_stage_ = 1;
            } else {
                emit_code_point(u16_, trace);
            }
        }
        return true;
    }
    if (escaped_) {
        escaped_ = false;
        switch (c) {
            case '"': case '\\': case '/': mark_touched(); emit_code_point(c, trace); return true;
            case 'b': mark_touched(); emit_code_point('\b', trace); return true;
            case 'f': mark_touched(); emit_code_point('\f', trace); return true;
            case 'n': mark_touched(); emit_code_point('\n', trace); return true;
            case 'r': mark_touched(); emit_code_point('\r', trace); return true;
            case 't': mark_touched(); emit_code_point('\t', trace); return true;
            case 'u': mark_touched(); hex_ = 4; u16_ = 0; return true;
            default: return false;
        }
    }
    if (c == '\\') {
        escaped_ = true;
        mark_touched();
        return true;
    }
    if (c == '"') {
        if (!has_text_) return false;
        if (trace) {
            trace->closed_text = true;
            trace->completed.push_back({speaker_id_, start_s_, end_s_, cur_text_});
        }
        advance();
        return true;
    }
    if (c < 0x20) return false;
    if (c >= 0x80) {
        // Exclude overlong forms, UTF-16 surrogates and code points above U+10FFFF.
        if (c < 0xc2 || c > 0xf4) return false;
        continuation_ = c < 0xe0 ? 1 : (c < 0xf0 ? 2 : 3);
        utf8_cp_ = c & (c < 0xe0 ? 0x1fu : (c < 0xf0 ? 0x0fu : 0x07u));
        if (c == 0xe0) low_ = 0xa0;
        if (c == 0xed) high_ = 0x9f;
        if (c == 0xf0) low_ = 0x90;
        if (c == 0xf4) high_ = 0x8f;
        mark_touched();
        return true;
    }
    mark_touched();
    emit_code_point(c, trace);
    return true;
}

Tm2sParseResult parse_tm2s_output(std::string_view json, const Tm2sOptions & opts) {
    Tm2sParseResult res;
    Tm2sOptions syntax_opts;
    syntax_opts.max_speakers = opts.max_speakers;
    syntax_opts.clamp_to_header_count = false;
    Tm2sGrammar grammar(syntax_opts);
    Tm2sTrace trace;
    const bool accepted = grammar.accept(json, &trace);
    res.speaker_count = grammar.speaker_count();
    res.segments = std::move(trace.completed);
    res.closed = accepted && grammar.complete();
    if (!res.closed) {
        res.error = "the output did not close a valid TM2S JSON object";
        return res;
    }
    int next_speaker = 0;
    double prev_start = 0.0;
    for (size_t i = 0; i < res.segments.size(); ++i) {
        const auto & s = res.segments[i];
        if (opts.clamp_to_header_count && s.speaker >= res.speaker_count) {
            res.error = "a segment names a speaker outside speaker_count";
            return res;
        }
        if (s.speaker > next_speaker) {
            res.error = "segment speakers are not numbered from 0 in order of first appearance";
            return res;
        }
        if (s.speaker == next_speaker) ++next_speaker;
        if (i > 0 && s.start_s < prev_start - 1e-9) {
            res.error = "segment start times are not in chronological order";
            return res;
        }
        if (opts.max_duration_s && s.end_s > *opts.max_duration_s) {
            res.error = "a segment timestamp exceeds the audio duration";
            return res;
        }
        prev_start = s.start_s;
    }
    res.valid = true;
    return res;
}

bool parse_tm2s_output(std::string_view json, std::vector<Tm2sSegment> & segments, const Tm2sOptions & opts) {
    Tm2sParseResult res = parse_tm2s_output(json, opts);
    segments = res.valid ? std::move(res.segments) : std::vector<Tm2sSegment>{};
    return res.valid;
}

}  // namespace qwen3_asr
