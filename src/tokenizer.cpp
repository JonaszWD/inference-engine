#include <tinyinfer/tokenizer.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace tinyinfer {
namespace {

// Tokens 0 to 2 are special; tokens 3 to 258 stand for the 256 byte values.
constexpr int kFirstByteToken = 3;

bool is_continuation_byte(char c) { return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U; }

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Byte tokens are spelled "<0x0A>" in the vocabulary.
std::string decode_piece(const std::string& piece) {
    if (piece.size() == 6 && piece.starts_with("<0x") && piece[5] == '>') {
        const int high = hex_digit(piece[3]);
        const int low = hex_digit(piece[4]);
        if (high >= 0 && low >= 0) return std::string(1, static_cast<char>(high * 16 + low));
    }
    return piece;
}

}  // namespace

Tokenizer Tokenizer::load(const std::filesystem::path& path, int vocab_size) {
    const auto fail = [&](const char* reason) {
        throw std::runtime_error(path.string() + ": " + reason);
    };
    if (vocab_size < kFirstByteToken + 256) fail("vocabulary is too small for this format");
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open file");
    const auto read = [&](void* data, std::size_t size) {
        in.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
        if (!in) fail("file is truncated");
    };

    std::int32_t max_length = 0;
    read(&max_length, sizeof(max_length));
    if (max_length <= 0 || max_length > 4096) fail("not a tokenizer file (bad header)");

    Tokenizer t;
    for (int id = 0; id < vocab_size; ++id) {
        float score = 0;
        std::int32_t length = 0;
        read(&score, sizeof(score));
        read(&length, sizeof(length));
        if (length < 0 || length > max_length) fail("bad token length");
        std::string piece(static_cast<std::size_t>(length), '\0');
        read(piece.data(), piece.size());
        t.ids_.emplace(piece, id);
        t.decoded_.push_back(decode_piece(piece));
        t.scores_.push_back(score);
        t.pieces_.push_back(std::move(piece));
    }
    return t;
}

int Tokenizer::find(std::string_view piece) const {
    const auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view text, bool add_bos) const {
    // The tokens form a doubly linked list, so merging two of them is O(1).
    struct Node {
        int token;
        int previous;
        int next;
    };
    std::vector<Node> nodes;
    const auto append = [&](int token) {
        const int index = static_cast<int>(nodes.size());
        nodes.push_back({token, index - 1, index + 1});
    };

    if (add_bos) append(kBos);
    if (!text.empty()) {
        // The model was trained with a space before the first word.
        if (const int space = find(" "); space >= 0) append(space);
    }

    // Start with one token per UTF-8 character, or one per byte for characters
    // that are not in the vocabulary.
    for (std::size_t begin = 0; begin < text.size();) {
        std::size_t end = begin + 1;
        while (end < text.size() && end - begin < 4 && is_continuation_byte(text[end])) ++end;
        const std::string_view character = text.substr(begin, end - begin);
        if (const int id = find(character); id >= 0) {
            append(id);
        } else {
            for (const char byte : character) {
                append(static_cast<unsigned char>(byte) + kFirstByteToken);
            }
        }
        begin = end;
    }
    if (nodes.empty()) return {};
    nodes.back().next = -1;

    // Repeatedly merge the adjacent pair whose result has the best score, the
    // leftmost one on ties. Queue entries go stale when a neighbour is merged
    // first; they are recognised by their token values and skipped.
    struct Merge {
        float score;
        int left;
        int left_token;
        int right_token;
        int merged;
    };
    const auto worse = [](const Merge& a, const Merge& b) {
        return a.score != b.score ? a.score < b.score : a.left > b.left;
    };
    std::priority_queue<Merge, std::vector<Merge>, decltype(worse)> queue(worse);
    std::string joined;
    const auto consider = [&](int left) {
        if (left < 0 || nodes[left].next < 0) return;
        const int a = nodes[left].token;
        const int b = nodes[nodes[left].next].token;
        joined.assign(pieces_[a]).append(pieces_[b]);
        if (const int id = find(joined); id >= 0) queue.push({scores_[id], left, a, b, id});
    };
    for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) consider(i);

    while (!queue.empty()) {
        const Merge best = queue.top();
        queue.pop();
        Node& left = nodes[best.left];
        if (left.token != best.left_token || left.next < 0 ||
            nodes[left.next].token != best.right_token) {
            continue;
        }
        Node& right = nodes[left.next];
        left.token = best.merged;
        left.next = right.next;
        right.token = -1;  // no queue entry matches a removed node
        if (left.next >= 0) nodes[left.next].previous = best.left;
        consider(left.previous);
        consider(best.left);
    }

    std::vector<int> tokens;
    // Merges keep the left node, so the first node is always alive.
    for (int i = 0; i >= 0; i = nodes[i].next) tokens.push_back(nodes[i].token);
    return tokens;
}

std::string_view Tokenizer::decode(int previous, int token) const {
    std::string_view piece = decoded_.at(static_cast<std::size_t>(token));
    if (previous == kBos && piece.starts_with(' ')) piece.remove_prefix(1);
    return piece;
}

std::string Tokenizer::decode(std::span<const int> tokens) const {
    std::string text;
    int previous = 0;
    for (const int token : tokens) {
        if (token != kBos && token != kEos) text += decode(previous, token);
        previous = token;
    }
    return text;
}

}  // namespace tinyinfer
