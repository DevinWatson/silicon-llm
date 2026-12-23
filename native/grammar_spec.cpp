// SiliconLLM v5.0 — Native C++20 Zero-Entropy Speculative Grammar Jump-Ahead DFA
//                  + C ABI exports for PagedRadixPool (`native/paged_radix_kv.h`)
//
// Compile:
//   clang++ -O3 -std=c++20 -dynamiclib \
//     -Wl,-install_name,@rpath/libgrammar_spec.dylib \
//     native/grammar_spec.cpp -o native/libgrammar_spec.dylib

#include "paged_radix_kv.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace silicon {

// ============================================================================
// 1. Minimal Zero-Dependency JSON Parser (for JSON Schema compilation in C++20)
// ============================================================================
struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind{Kind::Null};
    bool bool_val{false};
    double num_val{0.0};
    std::string str_val;
    std::vector<JsonVal> arr_val;
    // Preserve insertion order for deterministic schema key ordering!
    std::vector<std::pair<std::string, JsonVal>> obj_val;

    const JsonVal* get(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string as_string(const std::string& def = "") const {
        return (kind == Kind::String) ? str_val : def;
    }
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view s) : s_(s) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    std::string_view s_;
    size_t pos_{0};

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') return parse_str_val(out);
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bool_val = true;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bool_val = false;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num(out);
        return false;
    }

    bool parse_raw_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(char(cp));
                        } else if (cp < 0x800) {
                            out.push_back(char(0xC0 | (cp >> 6)));
                            out.push_back(char(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(char(0xE0 | (cp >> 12)));
                            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(char(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_str_val(JsonVal& out) {
        out = JsonVal{};
        out.kind = JsonVal::Kind::String;
        return parse_raw_string(out.str_val);
    }

    bool parse_num(JsonVal& out) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string tmp(s_.substr(start, pos_ - start));
        out = JsonVal{};
        out.kind = JsonVal::Kind::Number;
        try {
            out.num_val = std::stod(tmp);
        } catch (...) {
            return false;
        }
        return true;
    }

    bool parse_arr(JsonVal& out) {
        ++pos_;  // skip '['
        out = JsonVal{};
        out.kind = JsonVal::Kind::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonVal elem;
            if (!parse_val(elem)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_obj(JsonVal& out) {
        ++pos_;  // skip '{'
        out = JsonVal{};
        out.kind = JsonVal::Kind::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_raw_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonVal val;
            if (!parse_val(val)) return false;
            out.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }
};

static std::string json_escape_string(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 2);
    out.push_back('"');
    for (unsigned char c : raw) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
    return out;
}

static std::string json_stringify_literal(const JsonVal& v) {
    switch (v.kind) {
        case JsonVal::Kind::Null: return "null";
        case JsonVal::Kind::Bool: return v.bool_val ? "true" : "false";
        case JsonVal::Kind::String: return json_escape_string(v.str_val);
        case JsonVal::Kind::Number: {
            long long iv = static_cast<long long>(v.num_val);
            if (static_cast<double>(iv) == v.num_val) return std::to_string(iv);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.12g", v.num_val);
            return std::string(buf);
        }
        default: return "null";
    }
}

// ============================================================================
// 2. Character-Level Deterministic Finite Automaton (CharDFA) + Token Matcher
// ============================================================================
class GrammarDFA {
public:
    static constexpr int32_t INVALID_STATE = -1;

    struct VocabTrieNode {
        // Compact sparse transitions for fast longest-match token lookup on forced chains
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t token_id{-1};

        int32_t find_child(uint8_t b) const {
            for (const auto& kv : children) {
                if (kv.first == b) return kv.second;
            }
            return -1;
        }
    };

    GrammarDFA() = default;

    // Load vocabulary token byte slices and build first-byte index + prefix trie.
    void load_vocabulary(const uint8_t* vocab_bytes, const int32_t* token_offsets, int32_t vocab_size) {
        vocab_size_ = std::max(0, vocab_size);
        vocab_bytes_.clear();
        token_offsets_.assign(static_cast<size_t>(vocab_size_ + 1), 0);
        for (int b = 0; b < 256; ++b) tokens_by_first_byte_[b].clear();
        trie_.clear();
        trie_.push_back(VocabTrieNode{});

        if (vocab_size_ == 0 || !vocab_bytes || !token_offsets) return;
        int32_t total_bytes = token_offsets[vocab_size_];
        vocab_bytes_.assign(vocab_bytes, vocab_bytes + total_bytes);
        std::memcpy(token_offsets_.data(), token_offsets, static_cast<size_t>(vocab_size_ + 1) * sizeof(int32_t));

        for (int32_t tid = 0; tid < vocab_size_; ++tid) {
            int32_t off = token_offsets_[static_cast<size_t>(tid)];
            int32_t end = token_offsets_[static_cast<size_t>(tid + 1)];
            int32_t len = end - off;
            if (len <= 0) continue;
            uint8_t first = vocab_bytes_[static_cast<size_t>(off)];
            tokens_by_first_byte_[first].push_back(tid);

            // Insert into prefix trie (prefer lower token_id on exact duplicate byte strings)
            int32_t cur = 0;
            for (int32_t i = 0; i < len; ++i) {
                uint8_t ch = vocab_bytes_[static_cast<size_t>(off + i)];
                int32_t nxt = trie_[static_cast<size_t>(cur)].find_child(ch);
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(trie_.size());
                    trie_[static_cast<size_t>(cur)].children.emplace_back(ch, nxt);
                    trie_.push_back(VocabTrieNode{});
                }
                cur = nxt;
            }
            if (trie_[static_cast<size_t>(cur)].token_id < 0) {
                trie_[static_cast<size_t>(cur)].token_id = tid;
            }
        }
    }

    void set_eos_token_id(int32_t eos_id) {
        std::lock_guard<std::mutex> lk(mask_mu_);
        eos_token_id_ = eos_id;
        mask_cache_.clear();
    }

    // Build DFA from a JSON Schema string.
    bool compile_json_schema(std::string_view schema_json) {
        JsonVal root;
        MiniJsonParser parser(schema_json);
        if (!parser.parse(root) || root.kind != JsonVal::Kind::Object) return false;

        reset_states();
        int32_t start = add_state(false);
        int32_t accept = add_state(true);
        start_state_ = start;

        if (!compile_schema_node(root, start, accept)) {
            return false;
        }
        finalize_dfa();
        return true;
    }

    // Build DFA from an EBNF structural template string:
    //   Supports sequences of:
    //     "literal text"         (exact forced chain)
    //     <string>               (JSON string body without outer quotes)
    //     <json_string>          (quoted JSON string)
    //     <int> | <integer>      (signed integer)
    //     <number>               (JSON number)
    //     <bool>                 (true | false)
    //     <null>                 (null)
    //     <ident> | <word>       ([A-Za-z_][A-Za-z0-9_]*)
    //     ("optA" | "optB" ...)  (alternation of literals)
    bool compile_ebnf(std::string_view tmpl) {
        reset_states();
        int32_t start = add_state(false);
        start_state_ = start;

        struct Elem {
            enum class Kind { Literal, Placeholder, Alt };
            Kind kind;
            std::string text;
            std::vector<std::string> alts;
        };
        std::vector<Elem> elems;

        size_t i = 0;
        while (i < tmpl.size()) {
            while (i < tmpl.size() && std::isspace(static_cast<unsigned char>(tmpl[i]))) ++i;
            if (i >= tmpl.size()) break;
            if (tmpl[i] == '"') {
                ++i;
                std::string lit;
                while (i < tmpl.size() && tmpl[i] != '"') {
                    if (tmpl[i] == '\\' && i + 1 < tmpl.size()) {
                        ++i;
                        char e = tmpl[i++];
                        if (e == 'n') lit.push_back('\n');
                        else if (e == 't') lit.push_back('\t');
                        else if (e == 'r') lit.push_back('\r');
                        else lit.push_back(e);
                    } else {
                        lit.push_back(tmpl[i++]);
                    }
                }
                if (i >= tmpl.size() || tmpl[i] != '"') return false;
                ++i;
                elems.push_back(Elem{Elem::Kind::Literal, std::move(lit), {}});
            } else if (tmpl[i] == '<') {
                ++i;
                size_t st = i;
                while (i < tmpl.size() && tmpl[i] != '>') ++i;
                if (i >= tmpl.size()) return false;
                std::string name(tmpl.substr(st, i - st));
                ++i;
                elems.push_back(Elem{Elem::Kind::Placeholder, std::move(name), {}});
            } else if (tmpl[i] == '(') {
                ++i;
                Elem el{Elem::Kind::Alt, "", {}};
                while (i < tmpl.size()) {
                    while (i < tmpl.size() && (std::isspace(static_cast<unsigned char>(tmpl[i])) || tmpl[i] == '|')) ++i;
                    if (i < tmpl.size() && tmpl[i] == ')') {
                        ++i;
                        break;
                    }
                    if (i < tmpl.size() && tmpl[i] == '"') {
                        ++i;
                        std::string lit;
                        while (i < tmpl.size() && tmpl[i] != '"') {
                            if (tmpl[i] == '\\' && i + 1 < tmpl.size()) {
                                ++i;
                                lit.push_back(tmpl[i++]);
                            } else {
                                lit.push_back(tmpl[i++]);
                            }
                        }
                        if (i >= tmpl.size()) return false;
                        ++i;
                        el.alts.push_back(std::move(lit));
                    } else {
                        return false;
                    }
                }
                if (el.alts.empty()) return false;
                elems.push_back(std::move(el));
            } else {
                return false;
            }
        }
        if (elems.empty()) return false;

        // Allocate junction states between elements so variable-length constructs
        // (int, number, ident) can inspect the exact follow-byte of the next element!
        std::vector<int32_t> nodes;
        nodes.push_back(start);
        for (size_t k = 0; k < elems.size(); ++k) {
            nodes.push_back(add_state(k + 1 == elems.size()));
        }

        // Compile elements in REVERSE so follow-transitions at nodes[k+1] already exist!
        for (int k = static_cast<int>(elems.size()) - 1; k >= 0; --k) {
            const Elem& el = elems[static_cast<size_t>(k)];
            int32_t s_in = nodes[static_cast<size_t>(k)];
            int32_t s_out = nodes[static_cast<size_t>(k + 1)];
            if (el.kind == Elem::Kind::Literal) {
                add_literal_chain(s_in, s_out, el.text);
            } else if (el.kind == Elem::Kind::Alt) {
                add_string_trie(s_in, s_out, el.alts);
            } else {
                if (el.text == "json_string") {
                    int32_t body = add_state(false);
                    set_edge(s_in, '"', body);
                    add_string_body(body, s_out);
                } else if (el.text == "string") {
                    add_string_body_unterminated(s_in, s_out);
                } else if (el.text == "int" || el.text == "integer") {
                    add_integer(s_in, s_out);
                } else if (el.text == "number") {
                    add_number(s_in, s_out);
                } else if (el.text == "bool") {
                    add_string_trie(s_in, s_out, {"true", "false"});
                } else if (el.text == "null") {
                    add_literal_chain(s_in, s_out, "null");
                } else if (el.text == "ident" || el.text == "word" || el.text == "sql_ident") {
                    add_ident(s_in, s_out);
                } else {
                    return false;
                }
            }
        }
        finalize_dfa();
        return true;
    }

    int32_t start_state() const { return start_state_; }
    int32_t num_states() const { return static_cast<int32_t>(trans_.size()); }
    int32_t vocab_size() const { return vocab_size_; }

    bool is_accept(int32_t state) const {
        if (state < 0 || state >= static_cast<int32_t>(is_accept_.size())) return false;
        return is_accept_[static_cast<size_t>(state)] != 0;
    }

    int32_t advance_bytes(int32_t state, const uint8_t* data, int32_t len) const {
        int32_t cur = state;
        for (int32_t i = 0; i < len; ++i) {
            if (cur < 0 || cur >= static_cast<int32_t>(trans_.size())) return INVALID_STATE;
            cur = trans_[static_cast<size_t>(cur)][data[i]];
            if (cur < 0) return INVALID_STATE;
        }
        return cur;
    }

    int32_t advance_token(int32_t state, int32_t token_id) const {
        if (token_id == eos_token_id_ && eos_token_id_ >= 0 && is_accept(state)) {
            return state;
        }
        if (token_id < 0 || token_id >= vocab_size_) return INVALID_STATE;
        int32_t off = token_offsets_[static_cast<size_t>(token_id)];
        int32_t end = token_offsets_[static_cast<size_t>(token_id + 1)];
        if (end <= off) return INVALID_STATE;
        return advance_bytes(state, vocab_bytes_.data() + off, end - off);
    }

    // Extract the maximal zero-entropy deterministic byte sequence starting from `state`.
    std::string forced_bytes_from(int32_t state, int32_t max_bytes = 256) const {
        std::string out;
        int32_t cur = state;
        while (cur >= 0 && cur < static_cast<int32_t>(single_byte_.size()) &&
               static_cast<int32_t>(out.size()) < max_bytes) {
            int16_t b = single_byte_[static_cast<size_t>(cur)];
            if (b < 0) break;
            out.push_back(static_cast<char>(static_cast<uint8_t>(b)));
            cur = trans_[static_cast<size_t>(cur)][static_cast<uint8_t>(b)];
        }
        return out;
    }

    // Zero-Entropy Speculative Grammar Jump-Ahead:
    // Given current DFA `state`, greedily emits up to `max_jump` deterministic vocabulary tokens
    // covering the zero-entropy forced path (keys, quotes, colons, commas, braces, fixed literals)
    // with ZERO draft compute!
    int32_t jump_ahead(int32_t state, int32_t max_jump, int32_t* out_token_ids, int32_t* out_next_state) const {
        if (out_next_state) *out_next_state = state;
        if (state < 0 || state >= static_cast<int32_t>(single_byte_.size()) || max_jump <= 0 || !out_token_ids) {
            return 0;
        }
        std::string forced = forced_bytes_from(state, max_jump * 16);
        if (forced.empty()) return 0;

        int32_t emitted = 0;
        size_t pos = 0;
        int32_t cur_state = state;
        while (pos < forced.size() && emitted < max_jump) {
            // Longest exact prefix match in the vocabulary trie
            int32_t node = 0;
            int32_t best_tid = -1;
            size_t best_len = 0;
            for (size_t k = pos; k < forced.size(); ++k) {
                uint8_t ch = static_cast<uint8_t>(forced[k]);
                int32_t nxt = trie_[static_cast<size_t>(node)].find_child(ch);
                if (nxt < 0) break;
                node = nxt;
                if (trie_[static_cast<size_t>(node)].token_id >= 0) {
                    best_tid = trie_[static_cast<size_t>(node)].token_id;
                    best_len = (k - pos) + 1;
                }
            }
            if (best_tid < 0 || best_len == 0) {
                break;
            }
            int32_t nxt_state = advance_bytes(
                cur_state,
                reinterpret_cast<const uint8_t*>(forced.data() + pos),
                static_cast<int32_t>(best_len)
            );
            if (nxt_state < 0) break;
            out_token_ids[emitted++] = best_tid;
            cur_state = nxt_state;
            pos += best_len;
        }
        if (out_next_state) *out_next_state = cur_state;
        return emitted;
    }

    // Compute (and cache) the allowed-token bitmask for `state`.
    // Writes `(vocab_size + 63) / 64` uint64 words into `out_bitset`.
    // Returns total number of allowed tokens at `state` (or -1 on error).
    int32_t allowed_mask(int32_t state, uint64_t* out_bitset, int32_t num_words) const {
        if (state < 0 || state >= static_cast<int32_t>(trans_.size()) || !out_bitset) return -1;
        int32_t need_words = (vocab_size_ + 63) / 64;
        if (num_words < need_words) return -2;

        std::lock_guard<std::mutex> lk(mask_mu_);
        auto it = mask_cache_.find(state);
        if (it == mask_cache_.end()) {
            MaskEntry entry;
            entry.words.assign(static_cast<size_t>(need_words), 0ULL);
            entry.count = 0;

            const auto& row = trans_[static_cast<size_t>(state)];
            for (int b = 0; b < 256; ++b) {
                int32_t s1 = row[static_cast<size_t>(b)];
                if (s1 < 0) continue;
                for (int32_t tid : tokens_by_first_byte_[static_cast<size_t>(b)]) {
                    int32_t off = token_offsets_[static_cast<size_t>(tid)];
                    int32_t end = token_offsets_[static_cast<size_t>(tid + 1)];
                    int32_t cur = s1;
                    bool ok = true;
                    for (int32_t p = off + 1; p < end; ++p) {
                        cur = trans_[static_cast<size_t>(cur)][vocab_bytes_[static_cast<size_t>(p)]];
                        if (cur < 0) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        uint64_t bit = 1ULL << (static_cast<uint32_t>(tid) & 63u);
                        uint64_t& w = entry.words[static_cast<size_t>(tid >> 6)];
                        if ((w & bit) == 0ULL) {
                            w |= bit;
                            entry.count += 1;
                        }
                    }
                }
            }
            if (is_accept_[static_cast<size_t>(state)] && eos_token_id_ >= 0 && eos_token_id_ < vocab_size_) {
                uint64_t bit = 1ULL << (static_cast<uint32_t>(eos_token_id_) & 63u);
                uint64_t& w = entry.words[static_cast<size_t>(eos_token_id_ >> 6)];
                if ((w & bit) == 0ULL) {
                    w |= bit;
                    entry.count += 1;
                }
            }
            it = mask_cache_.emplace(state, std::move(entry)).first;
        }
        std::memcpy(out_bitset, it->second.words.data(), static_cast<size_t>(need_words) * sizeof(uint64_t));
        for (int32_t w = need_words; w < num_words; ++w) out_bitset[w] = 0ULL;
        return it->second.count;
    }

private:
    struct MaskEntry {
        std::vector<uint64_t> words;
        int32_t count{0};
    };

    void reset_states() {
        trans_.clear();
        is_accept_.clear();
        single_byte_.clear();
        start_state_ = 0;
        std::lock_guard<std::mutex> lk(mask_mu_);
        mask_cache_.clear();
    }

    int32_t add_state(bool accept = false) {
        int32_t id = static_cast<int32_t>(trans_.size());
        std::array<int32_t, 256> row{};
        row.fill(INVALID_STATE);
        trans_.push_back(row);
        is_accept_.push_back(accept ? 1u : 0u);
        return id;
    }

    void set_edge(int32_t from, uint8_t b, int32_t to) {
        trans_[static_cast<size_t>(from)][b] = to;
    }

    void copy_outgoing_edges(int32_t dst, int32_t src) {
        for (int b = 0; b < 256; ++b) {
            int32_t t = trans_[static_cast<size_t>(src)][static_cast<size_t>(b)];
            if (t >= 0 && trans_[static_cast<size_t>(dst)][static_cast<size_t>(b)] < 0) {
                trans_[static_cast<size_t>(dst)][static_cast<size_t>(b)] = t;
            }
        }
        if (is_accept_[static_cast<size_t>(src)]) {
            is_accept_[static_cast<size_t>(dst)] = 1u;
        }
    }

    void add_literal_chain(int32_t start, int32_t end, const std::string& lit) {
        if (lit.empty()) {
            copy_outgoing_edges(start, end);
            return;
        }
        int32_t cur = start;
        for (size_t i = 0; i + 1 < lit.size(); ++i) {
            uint8_t b = static_cast<uint8_t>(lit[i]);
            int32_t nxt = trans_[static_cast<size_t>(cur)][b];
            if (nxt < 0) {
                nxt = add_state(false);
                set_edge(cur, b, nxt);
            }
            cur = nxt;
        }
        set_edge(cur, static_cast<uint8_t>(lit.back()), end);
    }

    // Build deterministic trie over alternative literal strings (forces shared prefixes!).
    void add_string_trie(int32_t start, int32_t end, const std::vector<std::string>& choices) {
        if (choices.size() == 1) {
            add_literal_chain(start, end, choices[0]);
            return;
        }
        // Group recursively by first character
        std::array<std::vector<std::string>, 256> buckets;
        bool has_empty = false;
        for (const auto& s : choices) {
            if (s.empty()) {
                has_empty = true;
            } else {
                buckets[static_cast<uint8_t>(s[0])].push_back(s.substr(1));
            }
        }
        if (has_empty) {
            copy_outgoing_edges(start, end);
        }
        for (int b = 0; b < 256; ++b) {
            auto& sub = buckets[static_cast<size_t>(b)];
            if (sub.empty()) continue;
            if (sub.size() == 1 && sub[0].empty()) {
                set_edge(start, static_cast<uint8_t>(b), end);
            } else {
                int32_t mid = add_state(false);
                set_edge(start, static_cast<uint8_t>(b), mid);
                add_string_trie(mid, end, sub);
            }
        }
    }

    // JSON string body after opening `"`, ending right after closing `"`.
    void add_string_body(int32_t body, int32_t after_quote) {
        int32_t esc = add_state(false);
        int32_t u1 = add_state(false);
        int32_t u2 = add_state(false);
        int32_t u3 = add_state(false);
        int32_t u4 = add_state(false);

        // Printable ASCII + valid UTF-8 continuation/lead bytes (excluding '"' and '\\')
        for (int c = 0x20; c < 0x7F; ++c) {
            if (c == '"' || c == '\\') continue;
            set_edge(body, static_cast<uint8_t>(c), body);
        }
        for (int c = 0x80; c < 0xF5; ++c) {
            set_edge(body, static_cast<uint8_t>(c), body);
        }
        set_edge(body, '"', after_quote);
        set_edge(body, '\\', esc);

        const char* simple_esc = "\"\\/bfnrt";
        for (const char* p = simple_esc; *p; ++p) {
            set_edge(esc, static_cast<uint8_t>(*p), body);
        }
        set_edge(esc, 'u', u1);
        auto add_hex = [&](int32_t f, int32_t t) {
            for (int c = '0'; c <= '9'; ++c) set_edge(f, static_cast<uint8_t>(c), t);
            for (int c = 'a'; c <= 'f'; ++c) set_edge(f, static_cast<uint8_t>(c), t);
            for (int c = 'A'; c <= 'F'; ++c) set_edge(f, static_cast<uint8_t>(c), t);
        };
        add_hex(u1, u2);
        add_hex(u2, u3);
        add_hex(u3, u4);
        add_hex(u4, body);
    }

    // Unquoted string placeholder in EBNF (terminated by follow-set of `after`).
    void add_string_body_unterminated(int32_t start, int32_t after) {
        int32_t body = add_state(false);
        for (int c = 0x20; c < 0x7F; ++c) {
            if (c == '"' || c == '\n' || c == '\r') continue;
            if (trans_[static_cast<size_t>(after)][static_cast<size_t>(c)] >= 0) continue;
            set_edge(start, static_cast<uint8_t>(c), body);
            set_edge(body, static_cast<uint8_t>(c), body);
        }
        copy_outgoing_edges(body, after);
    }

    void add_ident(int32_t start, int32_t after) {
        int32_t body = add_state(false);
        for (int c = 'a'; c <= 'z'; ++c) { set_edge(start, static_cast<uint8_t>(c), body); set_edge(body, static_cast<uint8_t>(c), body); }
        for (int c = 'A'; c <= 'Z'; ++c) { set_edge(start, static_cast<uint8_t>(c), body); set_edge(body, static_cast<uint8_t>(c), body); }
        set_edge(start, '_', body);
        set_edge(body, '_', body);
        for (int c = '0'; c <= '9'; ++c) set_edge(body, static_cast<uint8_t>(c), body);
        copy_outgoing_edges(body, after);
    }

    // Integer: -?(0|[1-9][0-9]*), immediately inheriting follow-transitions from `after`.
    void add_integer(int32_t start, int32_t after) {
        int32_t sign = add_state(false);
        int32_t zero = add_state(false);
        int32_t digits = add_state(false);

        set_edge(start, '-', sign);
        set_edge(start, '0', zero);
        set_edge(sign, '0', zero);
        for (int d = '1'; d <= '9'; ++d) {
            set_edge(start, static_cast<uint8_t>(d), digits);
            set_edge(sign, static_cast<uint8_t>(d), digits);
        }
        for (int d = '0'; d <= '9'; ++d) {
            set_edge(digits, static_cast<uint8_t>(d), digits);
        }
        copy_outgoing_edges(zero, after);
        copy_outgoing_edges(digits, after);
    }

    // Number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    void add_number(int32_t start, int32_t after) {
        int32_t sign = add_state(false);
        int32_t zero = add_state(false);
        int32_t digits = add_state(false);
        int32_t dot = add_state(false);
        int32_t frac = add_state(false);
        int32_t exp_e = add_state(false);
        int32_t exp_sign = add_state(false);
        int32_t exp_digits = add_state(false);

        set_edge(start, '-', sign);
        set_edge(start, '0', zero);
        set_edge(sign, '0', zero);
        for (int d = '1'; d <= '9'; ++d) {
            set_edge(start, static_cast<uint8_t>(d), digits);
            set_edge(sign, static_cast<uint8_t>(d), digits);
        }
        for (int d = '0'; d <= '9'; ++d) {
            set_edge(digits, static_cast<uint8_t>(d), digits);
            set_edge(dot, static_cast<uint8_t>(d), frac);
            set_edge(frac, static_cast<uint8_t>(d), frac);
            set_edge(exp_e, static_cast<uint8_t>(d), exp_digits);
            set_edge(exp_sign, static_cast<uint8_t>(d), exp_digits);
            set_edge(exp_digits, static_cast<uint8_t>(d), exp_digits);
        }
        set_edge(zero, '.', dot);
        set_edge(digits, '.', dot);
        set_edge(zero, 'e', exp_e);
        set_edge(zero, 'E', exp_e);
        set_edge(digits, 'e', exp_e);
        set_edge(digits, 'E', exp_e);
        set_edge(frac, 'e', exp_e);
        set_edge(frac, 'E', exp_e);
        set_edge(exp_e, '+', exp_sign);
        set_edge(exp_e, '-', exp_sign);

        copy_outgoing_edges(zero, after);
        copy_outgoing_edges(digits, after);
        copy_outgoing_edges(frac, after);
        copy_outgoing_edges(exp_digits, after);
    }

    // Recursive JSON Schema compiler (compiles fields right-to-left so follow sets are exact!).
    bool compile_schema_node(const JsonVal& schema, int32_t start, int32_t after) {
        // 1. `const`: 100% deterministic forced literal!
        if (const JsonVal* c = schema.get("const")) {
            add_literal_chain(start, after, json_stringify_literal(*c));
            return true;
        }
        // 2. `enum`: trie of serialized JSON literals (forces common prefix automatically!)
        if (const JsonVal* en = schema.get("enum"); en && en->kind == JsonVal::Kind::Array && !en->arr_val.empty()) {
            std::vector<std::string> lits;
            lits.reserve(en->arr_val.size());
            for (const auto& item : en->arr_val) {
                lits.push_back(json_stringify_literal(item));
            }
            add_string_trie(start, after, lits);
            return true;
        }

        std::string typ = schema.get("type") ? schema.get("type")->as_string() : "";
        if (typ.empty() && schema.get("properties")) typ = "object";

        if (typ == "string") {
            int32_t body = add_state(false);
            set_edge(start, '"', body);
            add_string_body(body, after);
            return true;
        }
        if (typ == "integer") {
            add_integer(start, after);
            return true;
        }
        if (typ == "number") {
            add_number(start, after);
            return true;
        }
        if (typ == "boolean") {
            add_string_trie(start, after, {"true", "false"});
            return true;
        }
        if (typ == "null") {
            add_literal_chain(start, after, "null");
            return true;
        }
        if (typ == "array") {
            const JsonVal* items = schema.get("items");
            int32_t min_items = 0;
            if (const JsonVal* mi = schema.get("minItems"); mi && mi->kind == JsonVal::Kind::Number) {
                min_items = std::max(0, static_cast<int32_t>(mi->num_val));
            }
            int32_t after_lbrack = add_state(false);
            set_edge(start, '[', after_lbrack);

            int32_t after_elem = add_state(false);
            // Set follow edges of after_elem BEFORE compiling item schema!
            set_edge(after_elem, ']', after);
            int32_t after_comma = add_state(false);
            add_literal_chain(after_elem, after_comma, ", ");

            // Wire element schema from both `after_lbrack` and `after_comma` -> `after_elem`
            // (compile item once into `elem_start`, then share!)
            int32_t elem_start = add_state(false);
            JsonVal default_item;
            default_item.kind = JsonVal::Kind::Object;
            if (items && items->kind == JsonVal::Kind::Object) {
                if (!compile_schema_node(*items, elem_start, after_elem)) return false;
            } else {
                add_integer(elem_start, after_elem);
            }
            copy_outgoing_edges(after_comma, elem_start);
            copy_outgoing_edges(after_lbrack, elem_start);
            if (min_items == 0) {
                set_edge(after_lbrack, ']', after);
            }
            return true;
        }
        if (typ == "object") {
            const JsonVal* props = schema.get("properties");
            if (!props || props->kind != JsonVal::Kind::Object || props->obj_val.empty()) {
                add_literal_chain(start, after, "{}");
                return true;
            }

            // Determine deterministic key order: required keys in order, then remaining properties.
            std::vector<std::pair<std::string, const JsonVal*>> ordered_fields;
            const JsonVal* req = schema.get("required");
            if (req && req->kind == JsonVal::Kind::Array && !req->arr_val.empty()) {
                for (const auto& rk : req->arr_val) {
                    if (rk.kind != JsonVal::Kind::String) continue;
                    if (const JsonVal* ps = props->get(rk.str_val)) {
                        ordered_fields.emplace_back(rk.str_val, ps);
                    }
                }
            }
            for (const auto& kv : props->obj_val) {
                bool exists = false;
                for (const auto& ef : ordered_fields) {
                    if (ef.first == kv.first) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) ordered_fields.emplace_back(kv.first, &kv.second);
            }

            // Build structural chain right-to-left:
            //   start --`{"k0": `--> v0_start --[v0]--> v0_end --`, "k1": `--> v1_start ... --`}`--> after
            int32_t next_after = add_state(false);
            add_literal_chain(next_after, after, "}");

            for (int idx = static_cast<int>(ordered_fields.size()) - 1; idx >= 0; --idx) {
                const auto& [kname, kschema] = ordered_fields[static_cast<size_t>(idx)];
                int32_t val_start = add_state(false);
                if (!compile_schema_node(*kschema, val_start, next_after)) return false;

                std::string prefix = (idx == 0 ? "{" : ", ") + json_escape_string(kname) + ": ";
                int32_t entry_state = (idx == 0) ? start : add_state(false);
                add_literal_chain(entry_state, val_start, prefix);
                next_after = entry_state;
            }
            return true;
        }
        return false;
    }

    void finalize_dfa() {
        const size_t n = trans_.size();
        single_byte_.assign(n, -1);
        for (size_t s = 0; s < n; ++s) {
            if (is_accept_[s]) {
                single_byte_[s] = -1;
                continue;
            }
            int16_t only_b = -1;
            int cnt = 0;
            for (int b = 0; b < 256; ++b) {
                if (trans_[s][static_cast<size_t>(b)] >= 0) {
                    only_b = static_cast<int16_t>(b);
                    ++cnt;
                    if (cnt > 1) break;
                }
            }
            single_byte_[s] = (cnt == 1) ? only_b : -1;
        }
    }

    int32_t start_state_{0};
    int32_t vocab_size_{0};
    int32_t eos_token_id_{-1};
    std::vector<uint8_t> vocab_bytes_;
    std::vector<int32_t> token_offsets_;
    std::array<std::vector<int32_t>, 256> tokens_by_first_byte_;
    std::vector<VocabTrieNode> trie_;

    std::vector<std::array<int32_t, 256>> trans_;
    std::vector<uint8_t> is_accept_;
    std::vector<int16_t> single_byte_;

    mutable std::mutex mask_mu_;
    mutable std::unordered_map<int32_t, MaskEntry> mask_cache_;
};

}  // namespace silicon

// ============================================================================
// 3. C ABI Exports (Compiled into `native/libgrammar_spec.dylib`)
// ============================================================================
extern "C" {

// --- PagedRadixPool C ABI ---
void* paged_pool_create(int32_t num_pages) {
    return new silicon::PagedRadixPool(num_pages);
}

void paged_pool_destroy(void* pool) {
    delete static_cast<silicon::PagedRadixPool*>(pool);
}

int32_t paged_pool_alloc_seq(void* pool) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->allocate_seq();
}

int32_t paged_pool_free_seq(void* pool, int32_t seq_id) {
    if (!pool) return 0;
    return static_cast<silicon::PagedRadixPool*>(pool)->free_seq(seq_id) ? 1 : 0;
}

int32_t paged_pool_seq_len(void* pool, int32_t seq_id) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->seq_len(seq_id);
}

int32_t paged_pool_get_page_refcount(void* pool, int32_t page_id) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->page_ref_count(page_id);
}

uint32_t paged_pool_get_page_pincount(void* pool, int32_t page_id) {
    if (!pool) return 0u;
    return static_cast<silicon::PagedRadixPool*>(pool)->page_pin_count(page_id);
}

int32_t paged_pool_kv_fork(void* pool, int32_t parent_seq_id, int32_t k, int32_t* out_child_seq_ids) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->kv_fork(parent_seq_id, k, out_child_seq_ids);
}

int32_t paged_pool_reserve_append(
    void* pool,
    int32_t seq_id,
    int32_t num_new_tokens,
    silicon::PagedCopyOp* out_cow_ops,
    int32_t max_cow_ops,
    int32_t* out_num_cow,
    silicon::PagedWriteSlot* out_write_slots,
    int32_t max_write_slots,
    int32_t* out_num_writes
) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->reserve_append(
        seq_id, num_new_tokens, out_cow_ops, max_cow_ops, out_num_cow,
        out_write_slots, max_write_slots, out_num_writes
    );
}

int32_t paged_pool_trim_seq(void* pool, int32_t seq_id, int32_t new_len) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->trim_seq(seq_id, new_len);
}

int32_t paged_pool_pin_prefix(void* pool, int32_t seq_id, const int32_t* tokens, int32_t n_tokens) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->pin_prefix(seq_id, tokens, n_tokens);
}

int32_t paged_pool_match_prefix(
    void* pool,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t leave_one_token,
    int32_t* out_page_ids,
    int32_t max_pages
) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->match_prefix_pages(
        tokens, n_tokens, leave_one_token != 0, out_page_ids, max_pages
    );
}

int32_t paged_pool_attach_prefix(void* pool, int32_t seq_id, const int32_t* page_ids, int32_t n_pages) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->attach_prefix_pages(seq_id, page_ids, n_pages);
}

int32_t paged_pool_get_block_table(
    void* pool,
    const int32_t* seq_ids,
    int32_t batch_size,
    int32_t* out_block_table,
    int32_t max_pages_per_seq,
    int32_t* out_seq_lens
) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->fill_block_table(
        seq_ids, batch_size, out_block_table, max_pages_per_seq, out_seq_lens
    );
}

int32_t paged_pool_get_seq_pages(void* pool, int32_t seq_id, int32_t* out_pages, int32_t max_pages) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->get_seq_pages(seq_id, out_pages, max_pages);
}

int32_t paged_pool_evict_lru(void* pool, int32_t target_pages) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->evict_lru_pages(target_pages);
}

int32_t paged_pool_get_stats(void* pool, silicon::PagedPoolStats* out_stats) {
    if (!pool || !out_stats) return -1;
    *out_stats = static_cast<silicon::PagedRadixPool*>(pool)->stats();
    return 0;
}

int32_t paged_pool_update_page_bounds(
    void* pool,
    int32_t page_id,
    const float* k_min_ptr,
    const float* k_max_ptr,
    int32_t head_dim
) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->update_page_quest_bounds(
        page_id, k_min_ptr, k_max_ptr, head_dim
    );
}

int32_t paged_pool_quest_select_pages(
    void* pool,
    int32_t seq_id,
    const float* q_ptr,
    int32_t head_dim,
    int32_t sink_pages,
    int32_t recent_pages,
    int32_t budget_pages,
    int32_t* out_page_ids
) {
    if (!pool) return -1;
    return static_cast<silicon::PagedRadixPool*>(pool)->quest_select_pages(
        seq_id, q_ptr, head_dim, sink_pages, recent_pages, budget_pages, out_page_ids
    );
}

// --- TurboQuant 1-Bit QJL (Quantized Johnson-Lindenstrauss) ARM64 NEON Inner-Product Residual ---
// Packs `n_vecs x dim` float residuals into `n_vecs x (dim / 8)` sign bitmaps (`bit=1 iff r >= 0`)
// plus `out_norms[n_vecs]` (`||r||_2`). `dim` must be divisible by 8.
int32_t turboquant_qjl_pack_signs(
    const float* src,
    int32_t n_vecs,
    int32_t dim,
    uint8_t* out_packed_signs,
    float* out_norms
) {
    if (!src || !out_packed_signs || !out_norms || n_vecs <= 0 || dim <= 0 || (dim % 8) != 0) {
        return -1;
    }
    const int32_t bytes_per_vec = dim / 8;
    for (int32_t v = 0; v < n_vecs; ++v) {
        const float* row = src + static_cast<size_t>(v) * static_cast<size_t>(dim);
        uint8_t* dst = out_packed_signs + static_cast<size_t>(v) * static_cast<size_t>(bytes_per_vec);
        double sq = 0.0;
        for (int32_t b = 0; b < bytes_per_vec; ++b) {
            uint8_t mask = 0;
            const float* seg = row + b * 8;
            for (int bit = 0; bit < 8; ++bit) {
                float val = seg[bit];
                sq += static_cast<double>(val) * static_cast<double>(val);
                if (val >= 0.0f) mask |= static_cast<uint8_t>(1u << bit);
            }
            dst[b] = mask;
        }
        out_norms[v] = static_cast<float>(std::sqrt(sq));
    }
    return 0;
}

// Unbiased 2-sided 1-bit QJL inner-product estimator via ARM64 NEON hardware popcount (`vcntq_u8`):
//   E[(2 * popcount(~(sign(S q) ^ sign(S r))) - D) / D] = 1 - 2*arccos(rho)/pi ≈ (2/pi) * rho
//   => <q, r_k> ≈ (pi / 2) / D * ||q||_2 * ||r_k||_2 * (2 * popcount(~(q_bits ^ k_bits)) - D)
int32_t turboquant_qjl_popcount_scores(
    const uint8_t* q_signs,
    float q_norm,
    const uint8_t* k_signs,
    const float* k_norms,
    int32_t n_keys,
    int32_t dim,
    float* out_scores
) {
    if (!q_signs || !k_signs || !k_norms || !out_scores || n_keys <= 0 || dim <= 0 || (dim % 8) != 0) {
        return -1;
    }
    const int32_t bytes_per_vec = dim / 8;
    constexpr float kPiOver2 = 1.5707963267948966f;
    const float base_scale = (kPiOver2 * q_norm) / static_cast<float>(dim);

    for (int32_t k = 0; k < n_keys; ++k) {
        const uint8_t* kr = k_signs + static_cast<size_t>(k) * static_cast<size_t>(bytes_per_vec);
        int32_t match_bits = 0;
        int32_t b = 0;
#if defined(__aarch64__)
        for (; b + 16 <= bytes_per_vec; b += 16) {
            uint8x16_t qv = vld1q_u8(q_signs + b);
            uint8x16_t kv = vld1q_u8(kr + b);
            uint8x16_t xnor_v = vmvnq_u8(veorq_u8(qv, kv));
            uint8x16_t cnt = vcntq_u8(xnor_v);
            match_bits += static_cast<int32_t>(vaddvq_u8(cnt));
        }
#endif
        for (; b < bytes_per_vec; ++b) {
            uint8_t xnor_b = static_cast<uint8_t>(~(q_signs[b] ^ kr[b]));
            match_bits += __builtin_popcount(static_cast<unsigned int>(xnor_b));
        }
        const int32_t signed_agreement = 2 * match_bits - dim;
        out_scores[k] = base_scale * k_norms[k] * static_cast<float>(signed_agreement);
    }
    return 0;
}

// --- GrammarDFA C ABI ---
void* grammar_dfa_create_json_schema(
    const char* schema_json,
    int32_t schema_len,
    const uint8_t* vocab_bytes,
    const int32_t* token_offsets,
    int32_t vocab_size,
    int32_t eos_token_id
) {
    if (!schema_json || schema_len <= 0) return nullptr;
    auto dfa = std::make_unique<silicon::GrammarDFA>();
    dfa->load_vocabulary(vocab_bytes, token_offsets, vocab_size);
    dfa->set_eos_token_id(eos_token_id);
    if (!dfa->compile_json_schema(std::string_view(schema_json, static_cast<size_t>(schema_len)))) {
        return nullptr;
    }
    return dfa.release();
}

void* grammar_dfa_create_ebnf(
    const char* ebnf_template,
    int32_t ebnf_len,
    const uint8_t* vocab_bytes,
    const int32_t* token_offsets,
    int32_t vocab_size,
    int32_t eos_token_id
) {
    if (!ebnf_template || ebnf_len <= 0) return nullptr;
    auto dfa = std::make_unique<silicon::GrammarDFA>();
    dfa->load_vocabulary(vocab_bytes, token_offsets, vocab_size);
    dfa->set_eos_token_id(eos_token_id);
    if (!dfa->compile_ebnf(std::string_view(ebnf_template, static_cast<size_t>(ebnf_len)))) {
        return nullptr;
    }
    return dfa.release();
}

void grammar_dfa_destroy(void* dfa) {
    delete static_cast<silicon::GrammarDFA*>(dfa);
}

int32_t grammar_dfa_start_state(void* dfa) {
    return dfa ? static_cast<silicon::GrammarDFA*>(dfa)->start_state() : -1;
}

int32_t grammar_dfa_num_states(void* dfa) {
    return dfa ? static_cast<silicon::GrammarDFA*>(dfa)->num_states() : 0;
}

int32_t grammar_dfa_is_accept(void* dfa, int32_t state) {
    return (dfa && static_cast<silicon::GrammarDFA*>(dfa)->is_accept(state)) ? 1 : 0;
}

int32_t grammar_dfa_advance_token(void* dfa, int32_t state, int32_t token_id) {
    if (!dfa) return -1;
    return static_cast<silicon::GrammarDFA*>(dfa)->advance_token(state, token_id);
}

int32_t grammar_dfa_advance_bytes(void* dfa, int32_t state, const uint8_t* bytes, int32_t len) {
    if (!dfa || !bytes || len < 0) return -1;
    return static_cast<silicon::GrammarDFA*>(dfa)->advance_bytes(state, bytes, len);
}

int32_t grammar_allowed_mask(void* dfa, int32_t state, uint64_t* out_bitset, int32_t num_words) {
    if (!dfa) return -1;
    return static_cast<silicon::GrammarDFA*>(dfa)->allowed_mask(state, out_bitset, num_words);
}

int32_t grammar_jump_ahead(
    void* dfa,
    int32_t state,
    int32_t max_jump,
    int32_t* out_token_ids,
    int32_t* out_next_state
) {
    if (!dfa) return -1;
    return static_cast<silicon::GrammarDFA*>(dfa)->jump_ahead(state, max_jump, out_token_ids, out_next_state);
}

int32_t grammar_forced_bytes(void* dfa, int32_t state, char* out_buf, int32_t max_len) {
    if (!dfa || !out_buf || max_len <= 0) return -1;
    std::string fb = static_cast<silicon::GrammarDFA*>(dfa)->forced_bytes_from(state, max_len);
    int32_t take = std::min(static_cast<int32_t>(fb.size()), max_len);
    if (take > 0) std::memcpy(out_buf, fb.data(), static_cast<size_t>(take));
    return take;
}

}  // extern "C"
