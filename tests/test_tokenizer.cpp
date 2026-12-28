#include <tinyinfer/tokenizer.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "tiny_model.hpp"

using namespace tinyinfer;

namespace {

// 3 special tokens, 256 byte tokens, then the pieces below from ID 259.
Tokenizer tiny_tokenizer() {
    std::vector<std::pair<std::string, float>> pieces = {{"<unk>", 0}, {"<s>", 0}, {"</s>", 0}};
    for (unsigned b = 0; b < 256; ++b) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", b);
        pieces.emplace_back(name, 0.0F);
    }
    for (const char* single : {" ", "a", "b", "c"}) pieces.emplace_back(single, -100.0F);
    pieces.emplace_back("ab", -2.0F);    // 263
    pieces.emplace_back("bc", -1.0F);    // 264, preferred over "ab"
    pieces.emplace_back("abc", -3.0F);   // 265
    pieces.emplace_back("aa", -5.0F);    // 266
    pieces.emplace_back(" a", -6.0F);    // 267
    pieces.emplace_back("é", -100.0F);   // 268

    const TempFile file;
    std::ofstream out(file.path(), std::ios::binary);
    const auto write = [&](const auto& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    write(std::int32_t{6});
    for (const auto& [piece, score] : pieces) {
        write(score);
        write(static_cast<std::int32_t>(piece.size()));
        out << piece;
    }
    out.close();
    return Tokenizer::load(file.path(), static_cast<int>(pieces.size()));
}

using Ids = std::vector<int>;

}  // namespace

TEST(merges_by_score) {
    const Tokenizer t = tiny_tokenizer();
    CHECK(t.encode("abc") == (Ids{1, 259, 265}));  // bc first, then a + bc
    CHECK(t.encode("abab") == (Ids{1, 259, 263, 263}));
}

TEST(ties_go_to_the_left) {
    CHECK(tiny_tokenizer().encode("aaa") == (Ids{1, 259, 266, 260}));
}

TEST(unknown_characters_become_bytes) {
    const Tokenizer t = tiny_tokenizer();
    CHECK(t.encode("é", false) == (Ids{259, 268}));
    CHECK(t.encode("ß", false) == (Ids{259, 3 + 0xC3, 3 + 0x9F}));
    CHECK(t.encode(std::string_view("\0", 1), false) == (Ids{259, 3}));
}

TEST(empty_text) {
    const Tokenizer t = tiny_tokenizer();
    CHECK(t.encode("") == Ids{1});
    CHECK(t.encode("", false).empty());
}

TEST(decode_reverses_encode) {
    const Tokenizer t = tiny_tokenizer();
    for (const std::string text : {"abc", " a b", "ß\n\x80 é", "aaaaabcbcbc"}) {
        CHECK(t.decode(t.encode(text)) == text);
    }
}

TEST(rejects_bad_files) {
    CHECK_THROWS(Tokenizer::load("/does/not/exist", 300), std::runtime_error);
    const TempFile file;
    std::ofstream(file.path()) << "nope";
    CHECK_THROWS(Tokenizer::load(file.path(), 300), std::runtime_error);
    CHECK_THROWS(Tokenizer::load(file.path(), 5), std::runtime_error);
}

int main() { return check::run_all(); }
