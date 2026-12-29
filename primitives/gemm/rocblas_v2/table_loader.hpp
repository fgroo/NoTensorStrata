// primitives/gemm/rocblas_v2/table_loader.hpp - Canonical rocBLAS V2 tuning table parser/validator.
//
// Shared header-only loader in namespace strata::gemm::rocblas_v2 (zero GPU/HIP deps, zero -fgpu-rdc, zero raw heap).
// Covers all four HHS families (prefill, nemochonk, glimmer, inkling2) without model-name branches.
//
// Header formats:
//   STRATA_ROCBLAS_TUNING_V2 <arch> <version> os=<linux|windows|darwin> lib=<sha256_16[,...]> [mp=<N>]
//   STRATA_ROCBLAS_TUNING_V1 <arch> <version> [mp=<N>]   (Linux/Darwin compat; rejected on Windows unless opted in)
//
// Provenance comment (STRATA-HHS-006):
//   # tuned-on: <sha256_16>[,<sha256_16>...]
// A V2 header listing multiple lib= hashes, or any V2 header with a # tuned-on: marker that omits a claimed lib= hash,
// is rejected by default so shifted Tensile solution indices cannot silently misfire on unmeasured rocBLAS builds.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::gemm::rocblas_v2 {

struct Row {
    int n = 0;
    int k = 0;
    int ldy = 0;
    int t_bucket = 0;
    bool tuned = false;   // false: rocBLAS default measured best at this bucket (bounds neighbouring buckets)
    int solution = 0;     // rocBLAS Tensile solution indices can be negative
};

struct LoadOptions {
    std::string expected_arch;
    std::string expected_version;
    std::string expected_os;
    std::string expected_lib_hash;
    bool allow_v1_windows = false;
    bool require_v2 = false;
    bool enforce_tuned_on = true;         // reject STRATA-HHS-006 widened/unproven lib= claims
    bool require_tuned_on_marker = false; // strict mode: require explicit # tuned-on: even for single-hash V2
};

// Pure POD spec for locating family-specific table files across env vars, executable dirs, and repo paths.
struct CandidateSpec {
    const char* family_suffix = "";                // "", "-nemochonk", "-glimmer", "-inkling"
    const char* family_env = nullptr;              // e.g. "STRATA_GLIMMER_ROCBLAS_TUNING"
    const char* shared_env = "STRATA_ROCBLAS_TUNING";
    bool shared_env_allows_file = false;           // prefill/nemochonk: true; glimmer/inkling2: false
    bool include_tensile_dirs = false;             // glimmer/inkling2: true
    int max_parent_levels = 2;                     // prefill/nemochonk/glimmer: 2; inkling2: 3
    bool include_cwd_relative = false;             // glimmer/inkling2: true
    const char* family_name = nullptr;             // optional plugin dir: models/<family_name>/tables/<fname>
};

// Deterministic GEMM accumulation guard (rocblas_atomics_not_allowed = 0).
// Kept header-only and template-parameterized so table_loader.hpp stays zero-GPU-dep;
// callers invoke this on rocBLAS handle init with (&rocblas_set_atomics_mode, rocblas_atomics_not_allowed).
inline constexpr int kAtomicsNotAllowed = 0;

template <typename HandleT, typename SetAtomicsFn, typename ModeT>
inline bool enforce_atomics_not_allowed(HandleT handle, SetAtomicsFn set_atomics_fn,
                                        ModeT not_allowed_mode) noexcept {
    if (!handle) return false;
    return static_cast<int>(set_atomics_fn(handle, not_allowed_mode)) == 0;
}

namespace detail {

inline std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty()) {
        const unsigned char c = static_cast<unsigned char>(sv.front());
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') sv.remove_prefix(1);
        else break;
    }
    while (!sv.empty()) {
        const unsigned char c = static_cast<unsigned char>(sv.back());
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') sv.remove_suffix(1);
        else break;
    }
    return sv;
}

inline bool contains_str(const std::vector<std::string>& vec, std::string_view needle) noexcept {
    for (const auto& item : vec) {
        if (item == needle) return true;
    }
    return false;
}

inline bool parse_strict_int(std::string_view token, int& out, bool positive_only) noexcept {
    if (token.empty()) return false;
    std::string buf(token);
    errno = 0;
    char* end = nullptr;
    const long val = std::strtol(buf.c_str(), &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return false;
    if (positive_only) {
        if (val <= 0 || val > INT_MAX) return false;
    } else {
        if (val < INT_MIN || val > INT_MAX) return false;
    }
    out = static_cast<int>(val);
    return true;
}

inline std::string join_csv(const std::vector<std::string>& items) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(items[i]);
    }
    return out;
}

}  // namespace detail

// Strips ROCm feature suffixes such as ":xnack-" or ":sramecc-".
inline std::string strip_gcn_arch_features(std::string_view gcn_arch) {
    const size_t colon = gcn_arch.find(':');
    return std::string(colon == std::string_view::npos ? gcn_arch : gcn_arch.substr(0, colon));
}

// Splits a comma-separated list of library hashes, trims whitespace, preserves order, and deduplicates.
// When reject_empty_segment is true, malformed values like "aaa,,bbb", ",aaa", or "aaa," return false.
inline bool parse_lib_hash_list(std::string_view raw, std::vector<std::string>& out,
                                bool reject_empty_segment = false) {
    out.clear();
    if (detail::trim_ws(raw).empty()) return false;
    size_t pos = 0;
    while (pos <= raw.size()) {
        const size_t comma = raw.find(',', pos);
        const std::string_view seg =
            raw.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
        const std::string_view tok = detail::trim_ws(seg);
        if (tok.empty()) {
            if (reject_empty_segment) {
                out.clear();
                return false;
            }
        } else if (!detail::contains_str(out, tok)) {
            out.emplace_back(tok);
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

// Convenience wrapper splitting comma-separated lib hashes.
inline std::vector<std::string> split_lib_hashes(std::string_view raw) {
    std::vector<std::string> out;
    (void) parse_lib_hash_list(raw, out, /*reject_empty_segment=*/false);
    return out;
}

// Exact STRATA-HHS-006 check matching analyzer.py: returns sorted unproven hashes if lib= is widened
// (claimed.size() >= 2) or if any # tuned-on: marker is present and omits a claimed hash.
inline std::vector<std::string> find_unproven_lib_hashes(const std::vector<std::string>& claimed,
                                                         const std::vector<std::string>& tuned_on) {
    std::vector<std::string> unproven;
    if (claimed.size() < 2 && tuned_on.empty()) return unproven;
    for (const auto& hash : claimed) {
        if (!detail::contains_str(tuned_on, hash)) unproven.push_back(hash);
    }
    std::sort(unproven.begin(), unproven.end());
    return unproven;
}

inline bool lib_hash_matches(const std::vector<std::string>& claimed, std::string_view expected_lib_hash) noexcept {
    if (expected_lib_hash.empty() || expected_lib_hash == "unknown") return true;
    if (claimed.size() == 1 && claimed[0] == "unknown") return true;
    return detail::contains_str(claimed, expected_lib_hash);
}

// Builds ordered candidate filenames for an architecture, rocBLAS version, OS tag, and optional family suffix.
inline std::vector<std::string> build_table_filenames(std::string_view arch, std::string_view version,
                                                      std::string_view os_tag,
                                                      std::string_view family_suffix = "") {
    std::string tag(version);
    while (!tag.empty() && tag.back() == '.') tag.pop_back();
    const std::string base = std::string(arch) + "-rocblas-" + tag;
    std::vector<std::string> fnames;
    if (os_tag == "windows") {
        fnames.push_back(base + "-windows" + std::string(family_suffix) + ".txt");
    }
    fnames.push_back(base + std::string(family_suffix) + ".txt");
    return fnames;
}

// Resolves ordered candidate table paths according to CandidateSpec (env vars, exe_dir parents, cwd-relative).
// Walks models/<family_name>/tables/<fn> across 0..max_parent_levels before terminal/tools/hip/<fn> and
// tools/hip/<fn>, stopping cleanly at the filesystem root via parent_path().
inline std::vector<std::filesystem::path> collect_candidate_paths(const CandidateSpec& spec,
                                                                  std::string_view arch,
                                                                  std::string_view version,
                                                                  std::string_view os_tag,
                                                                  const std::filesystem::path& exe_dir = {}) {
    namespace fs = std::filesystem;
    const std::vector<std::string> fnames =
        build_table_filenames(arch, version, os_tag, spec.family_suffix ? spec.family_suffix : "");
    std::vector<fs::path> candidates;
    auto push_unique = [&](const fs::path& p) {
        if (p.empty()) return;
        for (const auto& existing : candidates) {
            if (existing == p) return;
        }
        candidates.push_back(p);
    };
    auto push_env = [&](const char* env_name, bool allow_file) {
        if (!env_name || !*env_name) return;
        const char* val = std::getenv(env_name);
        if (!val || !*val) return;
        const fs::path p(val);
        std::error_code ec;
        if (allow_file && fs::is_regular_file(p, ec)) {
            push_unique(p);
        } else {
            for (const auto& fn : fnames) push_unique(p / fn);
        }
    };
    auto walk_parents = [&](int start_lvl, auto&& emit) {
        fs::path up = exe_dir;
        for (int lvl = 0; lvl <= spec.max_parent_levels; ++lvl) {
            if (lvl > 0) {
                const fs::path parent = up.parent_path();
                if (parent.empty() || parent == up) break;
                up = parent;
            }
            if (lvl >= start_lvl) emit(up, lvl);
        }
    };
    push_env(spec.family_env, /*allow_file=*/true);
    push_env(spec.shared_env, spec.shared_env_allows_file);
    const bool has_family_name = spec.family_name && spec.family_name[0] != '\0';
    for (const auto& fn : fnames) {
        if (!exe_dir.empty()) {
            push_unique(exe_dir / fn);
            if (has_family_name) {
                walk_parents(0, [&](const fs::path& up, int) {
                    push_unique(up / "models" / spec.family_name / "tables" / fn);
                });
            }
            walk_parents(0, [&](const fs::path& up, int lvl) {
                push_unique(up / "terminal" / "tools" / "hip" / fn);
                if (lvl > 0) {
                    push_unique(up / "tools" / "hip" / fn);
                }
            });
            if (spec.include_tensile_dirs) {
                walk_parents(1, [&](const fs::path& up, int) {
                    push_unique(up / "tools" / "tensile" / fn);
                });
            }
        }
        if (spec.include_cwd_relative) {
            if (has_family_name) {
                push_unique(fs::path("models") / spec.family_name / "tables" / fn);
                push_unique(fs::path("..") / "models" / spec.family_name / "tables" / fn);
            }
            push_unique(fs::path("terminal") / "tools" / "hip" / fn);
            push_unique(fs::path("tools") / "hip" / fn);
            if (spec.include_tensile_dirs) {
                push_unique(fs::path("tools") / "tensile" / fn);
            }
        }
    }
    return candidates;
}

class Table {
public:
    void clear() noexcept {
        arch_.clear();
        version_.clear();
        os_.clear();
        lib_hash_.clear();
        claimed_lib_hashes_.clear();
        tuned_on_hashes_.clear();
        unproven_lib_hashes_.clear();
        header_version_ = 0;
        mp_ = 0;
        hhs006_violation_ = false;
        rows_.clear();
    }

    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              std::string& err) {
        LoadOptions opts;
        opts.expected_arch = expected_arch;
        opts.expected_version = expected_version;
        opts.allow_v1_windows = true;
        return load(path, opts, err);
    }

    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              const std::string& expected_os, const std::string& expected_lib_hash, bool allow_v1_windows,
              std::string& err) {
        LoadOptions opts;
        opts.expected_arch = expected_arch;
        opts.expected_version = expected_version;
        opts.expected_os = expected_os;
        opts.expected_lib_hash = expected_lib_hash;
        opts.allow_v1_windows = allow_v1_windows;
        return load(path, opts, err);
    }

    bool load(const std::string& path, const LoadOptions& opts, std::string& err) {
        clear();
        std::ifstream input(path);
        if (!input) {
            err = "cannot open rocBLAS tuning file";
            return false;
        }
        return load_from_stream(input, opts, err);
    }

    bool load_from_stream(std::istream& input, const LoadOptions& opts, std::string& err) {
        clear();
        bool saw_header = false;
        std::string line;
        size_t line_number = 0;

        std::string arch, version, parsed_os, parsed_lib;
        std::vector<std::string> parsed_claimed, parsed_tuned_on;
        int hdr_ver = 0;
        int parsed_mp = 0;

        auto fail = [&](std::string msg) {
            clear();
            err = std::move(msg);
            return false;
        };

        while (std::getline(input, line)) {
            ++line_number;

            // Collect `# tuned-on: <sha256_16>[,<sha256_16>...]` provenance comments before stripping `#`.
            const std::string_view full_trimmed = detail::trim_ws(line);
            if (!full_trimmed.empty() && full_trimmed.front() == '#') {
                const size_t marker = full_trimmed.find("tuned-on:");
                if (marker != std::string_view::npos) {
                    std::string_view rhs = full_trimmed.substr(marker + 9);
                    if (const size_t inline_hash = rhs.find('#'); inline_hash != std::string_view::npos) {
                        rhs = rhs.substr(0, inline_hash);
                    }
                    std::vector<std::string> hashes;
                    if (parse_lib_hash_list(rhs, hashes, /*reject_empty_segment=*/false)) {
                        for (auto& h : hashes) {
                            if (!detail::contains_str(parsed_tuned_on, h)) {
                                parsed_tuned_on.push_back(std::move(h));
                            }
                        }
                    }
                }
                continue;
            }

            if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            std::istringstream row(line.substr(first));

            if (!saw_header) {
                std::string magic;
                if (!(row >> magic >> arch >> version) ||
                    (magic != "STRATA_ROCBLAS_TUNING_V1" && magic != "STRATA_ROCBLAS_TUNING_V2")) {
                    return fail("invalid rocBLAS tuning header at line " + std::to_string(line_number));
                }
                hdr_ver = (magic == "STRATA_ROCBLAS_TUNING_V2") ? 2 : 1;
                std::string extra;
                while (row >> extra) {
                    if (extra.rfind("mp=", 0) == 0 && parsed_mp == 0) {
                        if (!detail::parse_strict_int(std::string_view(extra).substr(3), parsed_mp, true)) {
                            return fail("invalid rocBLAS tuning header at line " + std::to_string(line_number));
                        }
                    } else if (hdr_ver == 2 && extra.rfind("os=", 0) == 0 && parsed_os.empty()) {
                        parsed_os = extra.substr(3);
                        if (parsed_os.empty()) {
                            return fail("invalid rocBLAS tuning os= tag at line " + std::to_string(line_number));
                        }
                    } else if (hdr_ver == 2 && extra.rfind("lib=", 0) == 0 && parsed_lib.empty()) {
                        parsed_lib = extra.substr(4);
                        if (parsed_lib.empty() ||
                            !parse_lib_hash_list(parsed_lib, parsed_claimed, /*reject_empty_segment=*/true)) {
                            return fail("invalid rocBLAS tuning lib= tag at line " + std::to_string(line_number));
                        }
                    } else {
                        return fail("invalid rocBLAS tuning header at line " + std::to_string(line_number));
                    }
                }
                if (hdr_ver == 2 && (parsed_os.empty() || parsed_lib.empty())) {
                    return fail("rocBLAS tuning V2 header requires os= and lib= tags at line " +
                                std::to_string(line_number));
                }
                if (opts.require_v2 && hdr_ver != 2) {
                    return fail("rocBLAS tuning table requires STRATA_ROCBLAS_TUNING_V2 header");
                }
                if (hdr_ver == 1 && opts.expected_os == "windows" && !opts.allow_v1_windows) {
                    return fail("rocBLAS V1 tuning table lacks os=/lib= fingerprint (Windows solution indices shift "
                                "vs Linux even at the same version); recalibrate to V2 or set "
                                "STRATA_ALLOW_V1_TUNING_WINDOWS=1");
                }
                if (arch != opts.expected_arch) {
                    return fail("rocBLAS tuning architecture mismatch: file=" + arch +
                                " runtime=" + opts.expected_arch);
                }
                if (version != opts.expected_version) {
                    return fail("rocBLAS version mismatch: file=" + version + " runtime=" + opts.expected_version);
                }
                if (hdr_ver == 2 && !opts.expected_os.empty() && parsed_os != opts.expected_os) {
                    return fail("rocBLAS tuning OS mismatch: file=" + parsed_os + " runtime=" + opts.expected_os);
                }
                if (hdr_ver == 2 && !lib_hash_matches(parsed_claimed, opts.expected_lib_hash)) {
                    return fail("rocBLAS tuning library hash mismatch: file=" + parsed_lib +
                                " runtime=" + opts.expected_lib_hash);
                }
                saw_header = true;
                continue;
            }

            std::string type, solution, extra;
            Row parsed;
            if (!(row >> type >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >> solution) || (row >> extra) ||
                type != "f16o" || parsed.n <= 0 || parsed.k <= 0 || parsed.ldy < parsed.n || parsed.t_bucket <= 0) {
                return fail("invalid rocBLAS tuning row at line " + std::to_string(line_number));
            }
            if (solution != "default") {
                if (!detail::parse_strict_int(solution, parsed.solution, false)) {
                    return fail("invalid rocBLAS solution index at line " + std::to_string(line_number));
                }
                parsed.tuned = true;
            }
            for (const auto& existing : rows_) {
                if (existing.n == parsed.n && existing.k == parsed.k && existing.ldy == parsed.ldy &&
                    existing.t_bucket == parsed.t_bucket) {
                    return fail("duplicate rocBLAS tuning key at line " + std::to_string(line_number));
                }
            }
            rows_.push_back(parsed);
        }

        if (!saw_header) {
            return fail("rocBLAS tuning file has no header");
        }

        std::vector<std::string> unproven;
        bool hhs006 = false;
        if (hdr_ver == 2) {
            unproven = find_unproven_lib_hashes(parsed_claimed, parsed_tuned_on);
            hhs006 = !unproven.empty();
            if (opts.enforce_tuned_on && hhs006) {
                return fail("STRATA-HHS-006: rocBLAS tuning table lib=" + parsed_lib +
                            " contains unproven hash(es) not recorded in # tuned-on: (" +
                            detail::join_csv(unproven) + ")");
            }
            if (opts.require_tuned_on_marker && parsed_tuned_on.empty()) {
                return fail("STRATA-HHS-006: rocBLAS V2 tuning table missing required # tuned-on: marker for lib=" +
                            parsed_lib);
            }
        }

        arch_ = std::move(arch);
        version_ = std::move(version);
        os_ = std::move(parsed_os);
        lib_hash_ = std::move(parsed_lib);
        claimed_lib_hashes_ = std::move(parsed_claimed);
        tuned_on_hashes_ = std::move(parsed_tuned_on);
        unproven_lib_hashes_ = std::move(unproven);
        header_version_ = hdr_ver;
        mp_ = parsed_mp;
        hhs006_violation_ = hhs006;
        return true;
    }

    const Row* closest(int n, int k, int ldy, int t) const noexcept {
        const Row* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t distance =
                row.t_bucket >= t ? int64_t(row.t_bucket) - int64_t(t) : int64_t(t) - int64_t(row.t_bucket);
            if (distance < best_distance || (distance == best_distance && row.t_bucket < best->t_bucket)) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    size_t tuned_row_count() const noexcept {
        size_t n = 0;
        for (const auto& r : rows_) n += r.tuned ? 1 : 0;
        return n;
    }

    const std::vector<Row>& rows() const noexcept { return rows_; }
    const std::string& arch() const noexcept { return arch_; }
    const std::string& version() const noexcept { return version_; }
    const std::string& os() const noexcept { return os_; }
    const std::string& lib_hash() const noexcept { return lib_hash_; }
    const std::vector<std::string>& claimed_lib_hashes() const noexcept { return claimed_lib_hashes_; }
    const std::vector<std::string>& tuned_on_hashes() const noexcept { return tuned_on_hashes_; }
    const std::vector<std::string>& unproven_lib_hashes() const noexcept { return unproven_lib_hashes_; }
    bool has_tuned_on() const noexcept { return !tuned_on_hashes_.empty(); }
    bool hhs006_violation() const noexcept { return hhs006_violation_; }
    int header_version() const noexcept { return header_version_; }
    int mp() const noexcept { return mp_; }

private:
    std::string arch_;
    std::string version_;
    std::string os_;
    std::string lib_hash_;
    std::vector<std::string> claimed_lib_hashes_;
    std::vector<std::string> tuned_on_hashes_;
    std::vector<std::string> unproven_lib_hashes_;
    int header_version_ = 0;
    int mp_ = 0;
    bool hhs006_violation_ = false;
    std::vector<Row> rows_;
};

}  // namespace strata::gemm::rocblas_v2
