// Byte-pair-encoding tokenizer compatible with llama2.c's tokenizer.bin.
#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tinyinfer {

class Tokenizer {
public:
    static constexpr int kBos = 1;  // beginning of sequence
    static constexpr int kEos = 2;  // end of sequence

    // The file does not store its vocabulary size, so the caller passes it
    // (normally model.config().vocab_size). Throws std::runtime_error.
    static Tokenizer load(const std::filesystem::path& path, int vocab_size);

    std::vector<int> encode(std::string_view text, bool add_bos = true) const;

    // Text for `token`. The previous token matters because the space that
    // starts the first word after BOS is dropped. A single token may be only
    // part of a UTF-8 character. The view lives as long as the tokenizer.
    std::string_view decode(int previous, int token) const;

    std::string decode(std::span<const int> tokens) const;

    int vocab_size() const { return static_cast<int>(pieces_.size()); }

private:
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };

    int find(std::string_view piece) const;  // -1 if absent

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::vector<std::string> decoded_;  // pieces_ with "<0xNN>" turned into the byte
    std::unordered_map<std::string, int, Hash, std::equal_to<>> ids_;
};

}  // namespace tinyinfer
