// Qwen3-VL / Qwen4 (qwen4exp / q4_lite) visual prompt positions and span validation.
// A video temporal patch uses [1, H, W] M-RoPE coordinates identically to a still image;
// its timestamp precedes it as ordinary text, and every <|video_pad|> (248057) token ID
// remains untouched in `ids` so PLE n-gram lookups hash the video token rather than image_pad.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace strata::program {

inline constexpr int64_t image_pad_token = 248056;
inline constexpr int64_t video_pad_token = 248057;

struct VisualGrid {
    int64_t n = 0;
    int64_t nx = 0;
    int64_t ny = 0;
};

struct VisualSpan {
    int64_t start = 0;
    int64_t pad = 0;
};

inline bool visual_pad(int64_t token, bool native_video) {
    return token == image_pad_token || (native_video && token == video_pad_token);
}

/// Fill `positions[0..cells*3)` with interleaved M-RoPE (t, h, w) coordinates for `ids` and any trailing decode cells.
/// Token IDs in `ids` are never mutated. On failure, `error` is set and partial output must be discarded by caller.
inline bool visual_prompt_positions(const std::vector<int64_t>& ids,
                                    const std::vector<VisualGrid>& grids,
                                    bool native_video,
                                    int32_t* positions,
                                    size_t cells,
                                    std::vector<VisualSpan>& spans,
                                    std::string& error) {
    spans.clear();
    if (ids.size() > cells || cells > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        error = "visual prompt exceeds the rotary position table";
        return false;
    }
    auto put = [&](size_t cell, int64_t t, int64_t h, int64_t w) {
        positions[cell * 3 + 0] = static_cast<int32_t>(t);
        positions[cell * 3 + 1] = static_cast<int32_t>(h);
        positions[cell * 3 + 2] = static_cast<int32_t>(w);
    };
    int64_t p = 0;
    size_t i = 0;
    size_t k = 0;
    while (i < ids.size()) {
        const int64_t pad = ids[i];
        if (!visual_pad(pad, native_video)) {
            put(i++, p, p, p);
            ++p;
            continue;
        }
        if (k == grids.size()) {
            error = "the prompt has more visual groups than the embeddings file";
            return false;
        }
        const VisualGrid& grid = grids[k++];
        if (grid.n < 1 || grid.nx < 1 || grid.ny < 1 ||
            grid.nx > grid.n / grid.ny || grid.nx * grid.ny != grid.n ||
            static_cast<uint64_t>(grid.n) > ids.size() - i) {
            error = "invalid or incomplete visual grid";
            return false;
        }
        for (int64_t j = 0; j < grid.n; ++j) {
            if (ids[i + static_cast<size_t>(j)] != pad) {
                error = "visual group " + std::to_string(k) +
                        " must contain exactly its grid's homogeneous image_pad or video_pad tokens";
                return false;
            }
            put(i + static_cast<size_t>(j), p, p + j / grid.nx, p + j % grid.nx);
        }
        spans.push_back({static_cast<int64_t>(i), pad});
        i += static_cast<size_t>(grid.n);
        p += std::max(grid.nx, grid.ny);
    }
    if (k != grids.size()) {
        error = "the embeddings file has more visual groups than the prompt";
        return false;
    }
    if (!ids.empty() && visual_pad(ids.back(), native_video)) {
        error = "the prompt cannot end inside a visual group";
        return false;
    }
    for (size_t cell = ids.size(); cell < cells; ++cell) {
        const int64_t tail = p + static_cast<int64_t>(cell - ids.size());
        put(cell, tail, tail, tail);
    }
    return true;
}

}  // namespace strata::program

