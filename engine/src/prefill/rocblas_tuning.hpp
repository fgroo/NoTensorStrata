// src/prefill/rocblas_tuning.hpp - the rocBLAS solution table of the prompt path's FP16-out GEMMs (HIP, gfx103x).
//
// Supports:
//   STRATA_ROCBLAS_TUNING_V2 <arch> <version> os=<linux|windows|darwin> lib=<sha256_16> [mp=<N>]
//   STRATA_ROCBLAS_TUNING_V1 <arch> <version> [mp=<N>]   (Linux/Darwin compat; rejected on Windows unless opted in)
//
// Same rocBLAS version strings can shift Tensile solution indices non-uniformly across OSes/builds (observed on
// 5.10.0.cd3e9b12c61-dirty between Linux and Windows: -1962, -2185, -1755, ...).  V2 keys on (os, arch, version,
// loaded-library sha256[:16]) and records mp=<N> so minor CU count changes warn rather than silently misfire.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::rocblas_tuning {

struct Row {
    int n = 0;
    int k = 0;
    int ldy = 0;
    int t_bucket = 0;
    bool tuned = false;   // false: the default kernel measured best at this bucket (the row bounds its neighbours' reach)
    int solution = 0;     // rocBLAS solution indices can be negative
};

class Table {
public:
    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              std::string& err) {
        return load(path, expected_arch, expected_version, "", "", true, err);
    }

    bool load(const std::string& path, const std::string& expected_arch, const std::string& expected_version,
              const std::string& expected_os, const std::string& expected_lib_hash, bool allow_v1_windows,
              std::string& err) {
        arch_.clear();
        version_.clear();
        os_.clear();
        lib_hash_.clear();
        header_version_ = 0;
        mp_ = 0;
        rows_.clear();
        std::ifstream input(path);
        if (!input) {
            err = "cannot open rocBLAS tuning file";
            return false;
        }
        bool saw_header = false;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic, arch, version;
                if (!(row >> magic >> arch >> version) ||
                    (magic != "STRATA_ROCBLAS_TUNING_V1" && magic != "STRATA_ROCBLAS_TUNING_V2")) {
                    err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                    return false;
                }
                const int hdr_ver = (magic == "STRATA_ROCBLAS_TUNING_V2") ? 2 : 1;
                std::string extra, parsed_os, parsed_lib;
                int parsed_mp = 0;
                while (row >> extra) {
                    if (extra.rfind("mp=", 0) == 0 && parsed_mp == 0) {
                        const char* val = extra.c_str() + 3;
                        char* end = nullptr;
                        const long n = *val != '\0' ? std::strtol(val, &end, 10) : 0;
                        if (!end || *end != '\0' || n <= 0 || n > INT_MAX) {
                            err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                            return false;
                        }
                        parsed_mp = (int) n;
                    } else if (hdr_ver == 2 && extra.rfind("os=", 0) == 0 && parsed_os.empty()) {
                        parsed_os = extra.substr(3);
                        if (parsed_os.empty()) {
                            err = "invalid rocBLAS tuning os= tag at line " + std::to_string(line_number);
                            return false;
                        }
                    } else if (hdr_ver == 2 && extra.rfind("lib=", 0) == 0 && parsed_lib.empty()) {
                        parsed_lib = extra.substr(4);
                        if (parsed_lib.empty()) {
                            err = "invalid rocBLAS tuning lib= tag at line " + std::to_string(line_number);
                            return false;
                        }
                    } else {
                        err = "invalid rocBLAS tuning header at line " + std::to_string(line_number);
                        return false;
                    }
                }
                if (hdr_ver == 2 && (parsed_os.empty() || parsed_lib.empty())) {
                    err = "rocBLAS tuning V2 header requires os= and lib= tags at line " + std::to_string(line_number);
                    return false;
                }
                if (hdr_ver == 1 && expected_os == "windows" && !allow_v1_windows) {
                    err = "rocBLAS V1 tuning table lacks os=/lib= fingerprint (Windows solution indices shift vs Linux even at the same version); recalibrate to V2 or set STRATA_ALLOW_V1_TUNING_WINDOWS=1";
                    return false;
                }
                if (arch != expected_arch) {
                    err = "rocBLAS tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                if (version != expected_version) {
                    err = "rocBLAS version mismatch: file=" + version + " runtime=" + expected_version;
                    return false;
                }
                if (hdr_ver == 2 && !expected_os.empty() && parsed_os != expected_os) {
                    err = "rocBLAS tuning OS mismatch: file=" + parsed_os + " runtime=" + expected_os;
                    return false;
                }
                if (hdr_ver == 2 && !expected_lib_hash.empty() && expected_lib_hash != "unknown" &&
                    parsed_lib != "unknown") {
                    bool hash_ok = false;
                    size_t hp = 0;
                    while (hp <= parsed_lib.size()) {
                        const size_t comma = parsed_lib.find(',', hp);
                        const std::string tok = parsed_lib.substr(hp, comma == std::string::npos ? std::string::npos : comma - hp);
                        if (!tok.empty() && tok == expected_lib_hash) {
                            hash_ok = true;
                            break;
                        }
                        if (comma == std::string::npos) break;
                        hp = comma + 1;
                    }
                    if (!hash_ok) {
                        err = "rocBLAS tuning library hash mismatch: file=" + parsed_lib + " runtime=" + expected_lib_hash;
                        return false;
                    }
                }
                arch_ = std::move(arch);
                version_ = std::move(version);
                os_ = std::move(parsed_os);
                lib_hash_ = std::move(parsed_lib);
                header_version_ = hdr_ver;
                mp_ = parsed_mp;
                saw_header = true;
                continue;
            }
            std::string type, solution, extra;
            Row parsed;
            if (!(row >> type >> parsed.n >> parsed.k >> parsed.ldy >> parsed.t_bucket >> solution) || (row >> extra) ||
                type != "f16o" || parsed.n <= 0 || parsed.k <= 0 || parsed.ldy < parsed.n || parsed.t_bucket <= 0) {
                err = "invalid rocBLAS tuning row at line " + std::to_string(line_number);
                return false;
            }
            if (solution != "default") {
                char* end = nullptr;
                const long value = std::strtol(solution.c_str(), &end, 10);
                if (!end || *end || value < INT_MIN || value > INT_MAX) {
                    err = "invalid rocBLAS solution index at line " + std::to_string(line_number);
                    return false;
                }
                parsed.tuned = true;
                parsed.solution = (int) value;
            }
            for (const auto& existing : rows_) {
                if (existing.n == parsed.n && existing.k == parsed.k && existing.ldy == parsed.ldy &&
                    existing.t_bucket == parsed.t_bucket) {
                    err = "duplicate rocBLAS tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            rows_.push_back(parsed);
        }
        if (!saw_header) {
            err = "rocBLAS tuning file has no header";
            return false;
        }
        return true;
    }

    const Row* closest(int n, int k, int ldy, int t) const {
        const Row* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t distance = row.t_bucket >= t ? int64_t(row.t_bucket) - t : int64_t(t) - row.t_bucket;
            if (distance < best_distance || (distance == best_distance && row.t_bucket < best->t_bucket)) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    const std::vector<Row>& rows() const { return rows_; }
    const std::string& arch() const { return arch_; }
    const std::string& version() const { return version_; }
    const std::string& os() const { return os_; }
    const std::string& lib_hash() const { return lib_hash_; }
    int header_version() const { return header_version_; }
    int mp() const { return mp_; }

private:
    std::string arch_;
    std::string version_;
    std::string os_;
    std::string lib_hash_;
    int header_version_ = 0;
    int mp_ = 0;
    std::vector<Row> rows_;
};

}  // namespace strata::prefill::rocblas_tuning
