#include "text-join.h"

#include "unicode.h"
#include "utf8.h"

std::optional<uint32_t> boundary_code_point(const std::string & s, bool last) {
    if (s.empty()) return std::nullopt;
    size_t at = 0, n = s.size();
    if (last) {
        at = n - 1;
        while (at > 0 && ((unsigned char) s[at] & 0xC0) == 0x80) at--;
        n -= at;
    } else {
        const unsigned char lead = (unsigned char) s[0];
        n = lead < 0x80 ? 1 : lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2;
    }
    const auto decoded = decode_utf8(s.substr(at, n));
    if (!decoded || decoded->size() != 1) return std::nullopt;
    return (*decoded)[0];
}

bool unspaced_script(uint32_t cp) {
    return (cp >= 0x2E80 && cp <= 0x2FDF) || (cp >= 0x3000 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x33FF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0xFF00 && cp <= 0xFFEF) || (cp >= 0x1AFF0 && cp <= 0x1B16F) || (cp >= 0x20000 && cp <= 0x323AF);
}

namespace {

bool closing_punctuation(uint32_t cp) {
    switch (cp) {
        case '.': case ',': case ';': case ':': case '?': case '!': case ')': case ']': case '}': case 0x2026:
            return true;
        default:
            return false;
    }
}

}  // namespace

std::string text_separator(const std::string & before, const std::string & after) {
    const std::optional<uint32_t> a = boundary_code_point(before, true), b = boundary_code_point(after, false);
    if (!a || !b || python_space(*a) || python_space(*b) || unspaced_script(*a) || unspaced_script(*b) || closing_punctuation(*b)) {
        return "";
    }
    return " ";
}
