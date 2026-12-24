#pragma once

#include <cstdint>
#include <optional>
#include <string>

/** The Unicode code point that begins `s` (or ends it, with `last`), or nothing for an empty or ill-formed string. */
std::optional<uint32_t> boundary_code_point(const std::string & s, bool last);

/**
 * Whether `cp` belongs to a script written without spaces between words (Han, Hiragana, Katakana, and their radical,
 * symbol, punctuation, and full-width blocks).
 */
bool unspaced_script(uint32_t cp);

/** The separator to place between `before` and `after`: a space, unless either is empty, spaced at the join, or unspaced script. */
std::string text_separator(const std::string & before, const std::string & after);
