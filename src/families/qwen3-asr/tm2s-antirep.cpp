#include "tm2s.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "error.h"
#include "tokenizer.h"

namespace qwen3_asr {

namespace {

constexpr float kLoopPenalty = 50.0f;
constexpr double kDupTsTol = 0.12;
constexpr double kShadowGapMax = 2.5;
constexpr size_t kRecentSegCap = 24;

bool close_times(double s1, double e1, double s2, double e2) {
    return std::fabs(s1 - s2) <= kDupTsTol && std::fabs(e1 - e2) <= kDupTsTol;
}

}  // namespace

void Tm2sConstraint::commit(int32_t id, const Tm2sGrammar & next_grammar, const Tm2sTrace & trace) {
    if (!anti_rep_) {
        grammar_ = next_grammar;
        return;
    }
    if (trace.entered_speaker) speakers_.push_back(history_.empty() ? 0 : history_.size() - 1);
    history_.push_back(id);
    if (trace.entered_text) {
        cur_text_pieces_.clear();
        cur_text_tokens_ = 0;
    }
    if (trace.text_touched) ++cur_text_tokens_;
    if (!trace.text_added.empty()) cur_text_pieces_.push_back(trace.text_added);

    for (const auto & seg : trace.completed) {
        SegmentRec rec;
        rec.has_times = true;
        rec.start_s = seg.start_s;
        rec.end_s = seg.end_s;
        rec.text = seg.text;
        rec.text_tokens = std::max<size_t>(1, cur_text_tokens_);
        if (!recent_segs_.empty() && recent_segs_.back().has_times && !rec.text.empty()) {
            const auto & prev = recent_segs_.back();
            rec.dup_ts_same = close_times(rec.start_s, rec.end_s, prev.start_s, prev.end_s) && rec.text == prev.text;
        }
        recent_segs_.push_back(std::move(rec));
        if (recent_segs_.size() > kRecentSegCap) recent_segs_.erase(recent_segs_.begin());
        cur_text_pieces_.clear();
        cur_text_tokens_ = 0;
    }

    grammar_ = next_grammar;
}

bool Tm2sConstraint::accept(int32_t id, std::string_view piece) {
    if (piece.empty()) return false;
    auto next = grammar_;
    Tm2sTrace trace;
    if (!next.accept(piece, anti_rep_ ? &trace : nullptr)) return false;
    commit(id, next, trace);
    return true;
}

Tm2sConstraint::StepGuard Tm2sConstraint::prepare_step() const {
    StepGuard g;
    if (!anti_rep_) return g;

    const auto & h = history_;
    const size_t n = h.size();
    const bool near_text = grammar_.near_text();

    // Whole-object copy guard: checked only on text-bearing continuations inside or entering text.
    if (near_text && speakers_.size() >= 3) {
        const auto * last = speakers_.data() + speakers_.size() - 3;
        const size_t a = last[0], b = last[1], c = last[2], prefix = n - c;
        if (b - a == c - b && prefix >= 10 && prefix < c - b &&
            std::equal(h.begin() + a, h.begin() + b, h.begin() + b) &&
            std::equal(h.begin() + c, h.end(), h.begin() + b)) {
            g.whole_object_id = h[b + prefix];
        }
    }

    if (near_text && !recent_segs_.empty()) {
        const size_t ns = recent_segs_.size();
        const auto & prev = recent_segs_.back();
        const auto add_block = [&](const std::string & text) {
            if (!text.empty() && std::find(g.blocked_texts.begin(), g.blocked_texts.end(), text) == g.blocked_texts.end()) {
                g.blocked_texts.push_back(text);
            }
        };
        const auto same_text = [&](size_t i, size_t j) { return recent_segs_[i].text == recent_segs_[j].text; };
        const auto has_period = [&](size_t p, size_t copies) {
            if (ns < copies * p) return false;
            bool constant = true;
            for (size_t j = 1; j < p; ++j) {
                if (!same_text(ns - p, ns - p + j)) constant = false;
            }
            if (constant) return false;
            for (size_t k = 1; k < copies; ++k) {
                for (size_t j = 0; j < p; ++j) {
                    if (!same_text(ns - p + j, ns - (k + 1) * p + j)) return false;
                }
            }
            return true;
        };

        // Rule A: Simultaneous duplicate-timestamp ghost echo across alternating speakers.
        if (grammar_.has_times() && prev.has_times &&
            close_times(grammar_.start_s(), grammar_.end_s(), prev.start_s, prev.end_s)) {
            const auto first = recent_segs_.begin() + (ns > 8 ? ns - 8 : 0);
            if (std::any_of(first, recent_segs_.end(), [](const SegmentRec & r) { return r.dup_ts_same; })) {
                add_block(prev.text);
            }
        }

        // Rule B: Consecutive / sliding-window same-text cap based on content-token count (preserves <=8 short backchannels).
        if (!prev.text.empty()) {
            size_t consec = 0, win10 = 0;
            for (size_t i = ns; i-- > 0 && same_text(i, ns - 1);) ++consec;
            for (size_t i = ns > 10 ? ns - 10 : 0; i < ns; ++i) {
                if (same_text(i, ns - 1)) ++win10;
            }
            const bool multi_tok = prev.text_tokens >= 3;
            if (multi_tok ? (consec >= 4 || win10 >= 6) : (consec >= 9 || win10 >= 9)) {
                add_block(prev.text);
            }
        }

        // Rule C: Cross-segment cycles (non-constant p=2 x4, p=3..4 x3, and pair cycle A,A,B,B x2).
        for (size_t p : {size_t(2), size_t(3), size_t(4)}) {
            if (has_period(p, p == 2 ? 4 : 3)) add_block(recent_segs_[ns - p].text);
        }
        if (has_period(4, 2) && same_text(ns - 4, ns - 3) && same_text(ns - 2, ns - 1)) {
            add_block(recent_segs_[ns - 4].text);
        }

        // Rule D: Consecutive pair-echo shadowing (A,A, B,B, C,C -> block D after D).
        if (ns >= 7 && same_text(ns - 7, ns - 6) && same_text(ns - 5, ns - 4) && same_text(ns - 3, ns - 2) &&
            !same_text(ns - 2, ns - 1) && (!same_text(ns - 6, ns - 4) || !same_text(ns - 4, ns - 2))) {
            const auto tight_pair = [&](size_t idx) {
                return !(recent_segs_[idx].has_times && recent_segs_[idx - 1].has_times &&
                         std::fabs(recent_segs_[idx].start_s - recent_segs_[idx - 1].start_s) > kShadowGapMax);
            };
            if (tight_pair(ns - 6) && tight_pair(ns - 4) && tight_pair(ns - 2)) add_block(prev.text);
        }
    }

    if (grammar_.in_text()) {
        const auto & tp = cur_text_pieces_;
        const size_t length = tp.size();
        for (size_t period = 1; period <= 16; ++period) {
            const size_t needed = period == 1 ? 4 : 3 * period;
            if (length < needed) break;
            if (std::equal(tp.end() - needed, tp.end() - period, tp.end() - needed + period)) {
                const std::string & next_piece = tp[length - period];
                if (std::find(g.intra_hard_pieces.begin(), g.intra_hard_pieces.end(), next_piece) == g.intra_hard_pieces.end()) {
                    g.intra_hard_pieces.push_back(next_piece);
                }
            }
        }
        g.check_win32 = length >= 24;
    }
    return g;
}

float Tm2sConstraint::eval_penalty(const StepGuard & guard, int32_t id, const Tm2sTrace & trace) const {
    if (!anti_rep_) return 0;
    if (!trace.text_added.empty() &&
        std::find(guard.intra_hard_pieces.begin(), guard.intra_hard_pieces.end(), trace.text_added) != guard.intra_hard_pieces.end()) {
        return kLoopPenalty;
    }
    if (guard.whole_object_id && *guard.whole_object_id == id && !trace.text_added.empty()) {
        return kLoopPenalty;
    }

    if (!guard.blocked_texts.empty() && !trace.text_added.empty()) {
        const std::string_view base = trace.entered_text ? std::string_view() : std::string_view(grammar_.cur_text());
        const size_t total = base.size() + trace.text_added.size();
        for (const std::string & target : guard.blocked_texts) {
            const bool match = trace.closed_text ? (total == target.size()) : (total <= target.size());
            if (match && target.compare(0, base.size(), base) == 0 &&
                target.compare(base.size(), trace.text_added.size(), trace.text_added) == 0) {
                return kLoopPenalty;
            }
        }
    }

    if (guard.check_win32 && !trace.text_added.empty()) {
        const auto & tp = cur_text_pieces_;
        if (std::find(tp.end() - 3, tp.end(), trace.text_added) != tp.end() &&
            std::count(tp.end() - std::min<size_t>(tp.size(), 32), tp.end(), trace.text_added) >= 12) return 25;
    }
    return 0;
}

float Tm2sConstraint::penalty(int32_t id) const {
    if (!anti_rep_) return 0;
    const std::string piece = tokenizer_.piece(id);
    if (piece.empty()) return 0;
    Tm2sGrammar trial = grammar_;
    Tm2sTrace trace;
    if (!trial.accept(piece, &trace)) return 0;
    return eval_penalty(prepare_step(), id, trace);
}

int32_t Tm2sConstraint::pick(const std::vector<float> & logits, const std::vector<int32_t> & eos) {
    const auto stop = [&](int32_t id) { return std::find(eos.begin(), eos.end(), id) != eos.end(); };
    if (logits.empty()) throw Error(Fault::Device, "TM2S requires next-token logits");
    const StepGuard guard = prepare_step();
    const bool need_trace = anti_rep_;

    auto try_token = [&](int32_t id, Tm2sGrammar & next_grammar, Tm2sTrace & trace, float & pen) -> bool {
        pen = 0;
        if (stop(id)) return grammar_.complete();
        if (tokenizer_.special(id)) return false;
        const std::string piece = tokenizer_.piece(id);
        next_grammar = grammar_;
        trace = {};
        if (!next_grammar.accept(piece, need_trace ? &trace : nullptr)) return false;
        if (need_trace) pen = eval_penalty(guard, id, trace);
        return true;
    };

    int32_t best = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    Tm2sGrammar best_grammar;
    Tm2sTrace best_trace;
    float best_pen = 0;
    // Usually the unconstrained maximum is already legal and unpenalized.
    if (!std::isfinite(logits[best]) || !try_token(best, best_grammar, best_trace, best_pen) || best_pen != 0) {
        best = -1;
        float score = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!std::isfinite(logits[i]) || logits[i] <= score) continue;
            const int32_t id = (int32_t) i;
            Tm2sGrammar trial_grammar;
            Tm2sTrace trial_trace;
            float pen = 0;
            if (!try_token(id, trial_grammar, trial_trace, pen)) continue;
            const float value = logits[i] - pen;
            if (value > score) {
                score = value;
                best = id;
                best_grammar = std::move(trial_grammar);
                best_trace = std::move(trial_trace);
            }
        }
        if (best < 0) throw Error(Fault::Device, "no finite token continues the TM2S JSON prefix");
    }
    if (!stop(best)) commit(best, best_grammar, best_trace);
    return best;
}

}  // namespace qwen3_asr
