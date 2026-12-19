// include/strata/core/rocblas_lib_hash.hpp - OS tag + zero-dep SHA-256 fingerprint for loaded rocBLAS library.
// Matches Python's `hashlib.sha256(path.read_bytes()).hexdigest()[:16]` bit-for-bit.
// Header format: STRATA_ROCBLAS_TUNING_V2 <arch> <version> os=<os> lib=<sha256_16> [mp=<N>]
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

namespace strata::core::rocblas_fp {

inline std::string current_os_tag() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "darwin";
#else
    return "linux";
#endif
}

namespace detail {
inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
                   (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += uint64_t(len) * 8u;
        while (len > 0) {
            const size_t take = (64u - buf_len < len) ? (64u - buf_len) : len;
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64u) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    std::string hex16() {
        const uint64_t bits = total_bits;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            while (buf_len < 64u) buf[buf_len++] = 0;
            block(buf);
            buf_len = 0;
        }
        while (buf_len < 56u) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) buf[buf_len++] = uint8_t((bits >> (i * 8)) & 0xffu);
        block(buf);
        char out[17];
        std::snprintf(out, sizeof out, "%08x%08x", h[0], h[1]);
        return std::string(out, 16);
    }
};
}  // namespace detail

inline std::string file_sha256_16(const std::string& path) {
    if (path.empty()) return "unknown";
    std::ifstream in(path, std::ios::binary);
    if (!in) return "unknown";
    detail::Sha256 sha;
    uint8_t chunk[65536];
    while (in) {
        in.read(reinterpret_cast<char*>(chunk), sizeof chunk);
        const std::streamsize got = in.gcount();
        if (got > 0) sha.update(chunk, size_t(got));
    }
    return sha.hex16();
}

inline std::string loaded_module_path(const void* sym_addr) {
    if (!sym_addr) return "";
#if defined(_WIN32)
    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(sym_addr), &mod) || !mod) {
        return "";
    }
    char path[MAX_PATH * 4]{};
    const DWORD n = GetModuleFileNameA(mod, path, DWORD(sizeof path - 1));
    return n > 0 ? std::string(path, n) : "";
#elif defined(__linux__) || defined(__APPLE__)
    Dl_info info{};
    if (dladdr(sym_addr, &info) != 0 && info.dli_fname) {
        return std::string(info.dli_fname);
    }
    return "";
#else
    return "";
#endif
}

inline std::string rocblas_lib_sha256_16(const void* rocblas_sym_addr) {
    const std::string p = loaded_module_path(rocblas_sym_addr);
    return p.empty() ? "unknown" : file_sha256_16(p);
}

}  // namespace strata::core::rocblas_fp
