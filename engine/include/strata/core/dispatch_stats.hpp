// strata/core/dispatch_stats.hpp - aggregate dispatch counters (BW-MEASURE, P0.2 of the Blackwell plan).
//
// Which kernel path a run really took: the dense projection kernel by type and shape, the grouped expert path, the hyper-connection
// format, the head, the all-resident or partial window graph, and why a fast path was declined.  Counted where a path is CHOSEN:
//   * inside a graph capture (Verifier::record_window): once per recorded window, binned by the window width T and the graph kind;
//     a run's total calls = counts of that bin x how often that graph was launched (graph_launch(), one increment per launch);
//   * outside a capture (the draft head, the prompt path): every call, bin "eager".
// Nothing is read back from the device and nothing runs inside a timed device region.  A call costs one mutex and one hash lookup
// (tens of ns, against a kernel launch of microseconds); STRATA_DISPATCH_STATS=0 turns it off.
//
// Strata 3-tier dispatch metadata (P0-01): DispatchTier (T0_GENERIC, T1_ARCH, T2_MODEL_RECIPE), recipe_id, and missing_hint
// records alongside the legacy counters.  All existing structs and callers remain unchanged.
//
// The report is JSON, written at exit when STRATA_DISPATCH_REPORT=<path> (or fallback STRATA_DISPATCH_REPORT=<path>) is set
// (and by the CLI's --stats to stdout as "dispatch").
// Header only, standard C++17, no CUDA / HIP / SYCL / Metal types: every backend compiles it.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::dispatch {

struct Key {
    uint16_t cat = 0, var = 0, scope = 0, t = 0, ncols = 0, pad = 0;
    uint32_t n_in = 0, n_out = 0;
    bool operator==(const Key& o) const { return std::memcmp(this, &o, sizeof(Key)) == 0; }
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        uint64_t a, b;
        std::memcpy(&a, reinterpret_cast<const char*>(&k), 8);
        std::memcpy(&b, reinterpret_cast<const char*>(&k) + 8, 8);
        uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C159E3779B9ull + (a << 6) + (a >> 2));
        h ^= h >> 29;
        return (size_t) h;
    }
};

enum Cat : uint16_t { kStr = 0, kDense = 1, kExpert = 2, kHc = 3, kHead = 4, kWindow = 5 };

// Strata 3-tier kernel dispatch resolution level.
enum class DispatchTier : uint8_t {
    T0_GENERIC = 0,
    T1_ARCH = 1,
    T2_MODEL_RECIPE = 2,
};

constexpr const char* dispatch_tier_name(DispatchTier t) {
    switch (t) {
        case DispatchTier::T0_GENERIC:      return "T0_GENERIC";
        case DispatchTier::T1_ARCH:         return "T1_ARCH";
        case DispatchTier::T2_MODEL_RECIPE: return "T2_MODEL_RECIPE";
        default:                            return "UNKNOWN";
    }
}

namespace detail {

inline std::string ascii_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

}  // namespace detail

inline bool parse_dispatch_tier(const char* s, DispatchTier& out) {
    if (s == nullptr || s[0] == '\0') return false;
    const std::string low = detail::ascii_lower(s);
    if (low == "0" || low == "t0" || low == "t0_generic") {
        out = DispatchTier::T0_GENERIC;
        return true;
    }
    if (low == "1" || low == "t1" || low == "t1_arch") {
        out = DispatchTier::T1_ARCH;
        return true;
    }
    if (low == "2" || low == "t2" || low == "t2_model_recipe") {
        out = DispatchTier::T2_MODEL_RECIPE;
        return true;
    }
    return false;
}

// Strict-tier threshold helpers (P0-03): returns 0, 1, 2 or -1 if invalid/unset.
inline int parse_strict_tier(const char* s) {
    DispatchTier tier = DispatchTier::T0_GENERIC;
    return parse_dispatch_tier(s, tier) ? static_cast<int>(static_cast<uint8_t>(tier)) : -1;
}

constexpr bool tier_meets_strict(DispatchTier tier, int strict_tier) {
    if (strict_tier <= 0) return true;
    return static_cast<int>(static_cast<uint8_t>(tier)) >= strict_tier;
}

inline int strict_tier_from_env() {
    const char* v = std::getenv("STRATA_STRICT_TIER");
    if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_STRICT_TIER");
    const int parsed = parse_strict_tier(v);
    return parsed >= 0 ? parsed : 0;
}

inline std::string make_missing_tier2_hint(const std::string& model,
                                           const std::string& recipe_id,
                                           const std::string& quant) {
    if (model.empty() || recipe_id.empty() || quant.empty()) return {};
    return "models/" + detail::ascii_lower(model) + "/quants/" +
           detail::ascii_lower(recipe_id) + "_" + detail::ascii_lower(quant) + ".cuh";
}

struct DispatchRecord {
    std::string model;
    std::string recipe_id;
    std::string quant;
    std::string op;
    std::string resolved_path;
    std::string reason;
    std::string missing_hint;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t t = 0;
    DispatchTier tier = DispatchTier::T0_GENERIC;
};

// Formats a single structured dispatch log line matching ROADMAP.md / RULES.md:
//   [dispatch] model=<m> recipe=<r> quant=<q> op=<op> (N=<n> K=<k> T=<t>) resolved=<T...> ... missing_tier2=<hint>
inline std::string format_dispatch_record(const DispatchRecord& r) {
    std::string out = "[dispatch] model=";
    out += r.model.empty() ? "unknown" : r.model;
    out += " recipe=";
    out += r.recipe_id.empty() ? "unknown" : r.recipe_id;
    out += " quant=";
    out += r.quant.empty() ? "unknown" : r.quant;
    out += " op=";
    out += r.op.empty() ? "unknown" : r.op;
    if (r.n != 0 || r.k != 0 || r.t != 0) {
        char shape[96];
        std::snprintf(shape, sizeof shape, " (N=%u K=%u T=%u)", r.n, r.k, r.t);
        out += shape;
    }
    out += " resolved=";
    out += dispatch_tier_name(r.tier);
    if (!r.resolved_path.empty()) {
        out += " (";
        out += r.resolved_path;
        out += ")";
    }
    if (!r.reason.empty()) {
        out += " reason=";
        out += r.reason;
    }
    const std::string hint = (r.tier != DispatchTier::T2_MODEL_RECIPE && r.missing_hint.empty())
                                 ? make_missing_tier2_hint(r.model, r.recipe_id, r.quant)
                                 : r.missing_hint;
    if (!hint.empty()) {
        out += " missing_tier2=";
        out += hint;
    }
    return out;
}

class Stats {
public:
    // leaked on purpose: the atexit report must not run after the maps are destroyed
    static Stats& get() { static Stats* s = new Stats(); return *s; }
    bool on() const { return on_; }

    // the current thread's bin: 0 = eager, else 1 + (T * 4 + kind) of the graph being captured
    static uint16_t& scope() { thread_local uint16_t s = 0; return s; }

    void set_context(const std::string& model, const std::string& recipe_id) {
        std::lock_guard<std::mutex> lk(m_);
        model_ = model;
        recipe_id_ = recipe_id;
    }

    void count(const Key& k, uint64_t n = 1) {
        if (!on_) return;
        std::lock_guard<std::mutex> lk(m_);
        map_[k] += n;
    }
    // a free-text path / reason; interned once per distinct text
    void note(const char* text, uint64_t n = 1) {
        if (!on_) return;
        std::lock_guard<std::mutex> lk(m_);
        auto it = intern_.find(text);
        uint16_t id;
        if (it == intern_.end()) { id = (uint16_t) names_.size(); names_.push_back(text); intern_.emplace(text, id); }
        else id = it->second;
        Key k; k.cat = kStr; k.var = id; k.scope = scope();
        map_[k] += n;
    }
    void record_tier(const DispatchRecord& rec) {
        if (!on_) return;
        std::lock_guard<std::mutex> lk(m_);
        DispatchRecord r = rec;
        if (r.model.empty()) r.model = model_;
        if (r.recipe_id.empty()) r.recipe_id = recipe_id_;
        if (r.tier != DispatchTier::T2_MODEL_RECIPE && r.missing_hint.empty()) {
            r.missing_hint = make_missing_tier2_hint(r.model, r.recipe_id, r.quant);
        }
        tier_records_.push_back(std::move(r));
    }
    std::vector<DispatchRecord> tier_records() {
        std::lock_guard<std::mutex> lk(m_);
        return tier_records_;
    }
    void clear_tier_records() {
        std::lock_guard<std::mutex> lk(m_);
        tier_records_.clear();
    }
    void graph_launch(int T, int kind) {   // kind: 0 all-resident graph, 1 doorbell (partial) graph, 2 other
        if (!on_) return;
        if (T < 0 || T > 63) return;
        launches_[T][kind & 3].fetch_add(1, std::memory_order_relaxed);
    }
    void graph_capture(int T, int kind) { note_capture_(T, kind); }

    std::string json() {
        std::lock_guard<std::mutex> lk(m_);
        std::string o = "{\n";
        o += " \"model\": \"" + detail::json_escape(model_) + "\",\n";
        o += " \"recipe_id\": \"" + detail::json_escape(recipe_id_) + "\",\n";
        o += " \"launches\": {";
        bool first = true;
        for (int t = 0; t < 64; ++t)
            for (int k = 0; k < 4; ++k) {
                const uint64_t n = launches_[t][k].load();
                if (n == 0) continue;
                char b[96];
                std::snprintf(b, sizeof b, "%s\"T%d/k%d\": %llu", first ? "" : ", ", t, k, (unsigned long long) n);
                o += b; first = false;
            }
        o += "},\n \"counts\": [\n";
        first = true;
        for (const auto& kv : map_) {
            const Key& k = kv.first;
            const int sc = k.scope == 0 ? -1 : (k.scope - 1) / 4, kd = k.scope == 0 ? -1 : (k.scope - 1) % 4;
            if (k.cat == kStr) {
                const std::string esc = detail::json_escape(k.var < names_.size() ? names_[k.var] : "?");
                char b[128];
                std::snprintf(b, sizeof b, "%s  {\"scope\": [%d, %d], \"cat\": \"str\", \"key\": \"", first ? "" : ",\n", sc, kd);
                o += b;
                o += esc;
                std::snprintf(b, sizeof b, "\", \"n\": %llu}", (unsigned long long) kv.second);
                o += b;
            } else {
                char b[256];
                std::snprintf(b, sizeof b,
                              "%s  {\"scope\": [%d, %d], \"cat\": %u, \"var\": %u, \"type\": %u, \"ncols\": %u, \"n_in\": %u, \"n_out\": %u, \"n\": %llu}",
                              first ? "" : ",\n", sc, kd, k.cat, k.var, k.t, k.ncols, k.n_in, k.n_out, (unsigned long long) kv.second);
                o += b;
            }
            first = false;
        }
        o += "\n ],\n \"tiers\": [\n";
        first = true;
        for (const auto& r : tier_records_) {
            if (!first) o += ",\n";
            char shape[128];
            std::snprintf(shape, sizeof shape, ", \"n\": %u, \"k\": %u, \"t\": %u, \"tier\": %u, \"tier_name\": \"%s\"",
                          r.n, r.k, r.t, (unsigned) static_cast<uint8_t>(r.tier), dispatch_tier_name(r.tier));
            o += "  {\"model\": \"" + detail::json_escape(r.model) +
                 "\", \"recipe_id\": \"" + detail::json_escape(r.recipe_id) +
                 "\", \"quant\": \"" + detail::json_escape(r.quant) +
                 "\", \"op\": \"" + detail::json_escape(r.op) + "\"" +
                 shape +
                 ", \"resolved_path\": \"" + detail::json_escape(r.resolved_path) +
                 "\", \"reason\": \"" + detail::json_escape(r.reason) +
                 "\", \"missing_hint\": \"" + detail::json_escape(r.missing_hint) + "\"}";
            first = false;
        }
        o += "\n ]\n}\n";
        return o;
    }
    void write_report() {
        const char* p = std::getenv("STRATA_DISPATCH_REPORT");
        if (p == nullptr || p[0] == '\0') p = std::getenv("STRATA_DISPATCH_REPORT");
        if (!on_ || p == nullptr || p[0] == '\0') return;
        const std::string j = json();
        if (std::FILE* f = std::fopen(p, "wb")) { std::fwrite(j.data(), 1, j.size(), f); std::fclose(f); }
    }

private:
    Stats() {
        const char* e = std::getenv("STRATA_DISPATCH_STATS");
        on_ = e == nullptr || e[0] != '0';
        for (auto& r : launches_) for (auto& c : r) c.store(0);
        if (on_) std::atexit([] { Stats::get().write_report(); });
    }
    void note_capture_(int T, int kind) { note(("capture T" + std::to_string(T) + "/k" + std::to_string(kind)).c_str()); }
    bool on_ = true;
    std::mutex m_;
    std::string model_;
    std::string recipe_id_;
    std::unordered_map<Key, uint64_t, KeyHash> map_;
    std::unordered_map<std::string, uint16_t> intern_;
    std::vector<std::string> names_;
    std::vector<DispatchRecord> tier_records_;
    std::atomic<uint64_t> launches_[64][4];
};

// RAII: while alive, this thread's counts go to the bin of a T-token graph of the given kind
struct Scope {
    uint16_t prev;
    Scope(int T, int kind) : prev(Stats::scope()) { Stats::scope() = (uint16_t) (1 + T * 4 + (kind & 3)); }
    ~Scope() { Stats::scope() = prev; }
};

// a kernel-level choice: a dense projection / expert / hc / head launch with its shape
inline void kernel(Cat cat, int variant, int type, int n_in, int n_out, int ncols) {
    Stats& s = Stats::get();
    if (!s.on()) return;
    Key k; k.cat = cat; k.var = (uint16_t) variant; k.t = (uint16_t) type; k.ncols = (uint16_t) ncols;
    k.n_in = (uint32_t) n_in; k.n_out = (uint32_t) n_out; k.scope = Stats::scope();
    s.count(k);
}
inline void note(const char* text) { Stats::get().note(text); }
inline void notef(const char* fmt, long a = 0, long b = 0, long c = 0) {
    Stats& s = Stats::get();
    if (!s.on()) return;
    char buf[200];
    std::snprintf(buf, sizeof buf, fmt, a, b, c);
    s.note(buf);
}

inline void set_context(const char* model, const char* recipe_id) {
    Stats::get().set_context(model ? model : "", recipe_id ? recipe_id : "");
}

inline void record_tier(const DispatchRecord& r) { Stats::get().record_tier(r); }

inline void record_tier(const char* model,
                        const char* recipe_id,
                        const char* quant,
                        const char* op,
                        uint32_t n,
                        uint32_t k,
                        uint32_t t,
                        DispatchTier tier,
                        const char* resolved_path = "",
                        const char* reason = "",
                        const char* missing_hint = "") {
    DispatchRecord r;
    r.model = model ? model : "";
    r.recipe_id = recipe_id ? recipe_id : "";
    r.quant = quant ? quant : "";
    r.op = op ? op : "";
    r.n = n;
    r.k = k;
    r.t = t;
    r.tier = tier;
    r.resolved_path = resolved_path ? resolved_path : "";
    r.reason = reason ? reason : "";
    r.missing_hint = missing_hint ? missing_hint : "";
    Stats::get().record_tier(r);
}

}  // namespace strata::dispatch
