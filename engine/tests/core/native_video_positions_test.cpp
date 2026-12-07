// Standalone unit test for visual_prompt_positions: text identity, image_pad, video_pad preservation, mixed spans, malformed grids (no GPU).
#include "strata/program/visual_prompt.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::program;

int main() {
    constexpr int64_t I = image_pad_token;
    constexpr int64_t V = video_pad_token;
    std::vector<int32_t> positions(32 * 3, -1);
    std::vector<VisualSpan> spans;
    std::string error;

    auto run = [&](const std::vector<int64_t>& ids, const std::vector<VisualGrid>& grids, bool enabled) {
        error.clear();
        return visual_prompt_positions(ids, grids, enabled, positions.data(), 32, spans, error);
    };
    auto cell = [&](size_t i, int t, int h, int w) {
        assert(positions[i * 3 + 0] == t);
        assert(positions[i * 3 + 1] == h);
        assert(positions[i * 3 + 2] == w);
    };

    // Pure text and image-only prompts retain legacy M-RoPE positions.
    assert(run({10, 11, 12}, {}, false));
    for (size_t i = 0; i < 32; ++i) cell(i, static_cast<int>(i), static_cast<int>(i), static_cast<int>(i));

    assert(run({10, I, I, I, I, 20}, {{4, 2, 2}}, false));
    assert(spans.size() == 1 && spans[0].start == 1 && spans[0].pad == I);
    cell(1, 1, 1, 1); cell(2, 1, 1, 2); cell(3, 1, 2, 1); cell(4, 1, 2, 2);
    cell(5, 3, 3, 3); cell(6, 4, 4, 4);

    // Temporal pairs keep video_pad unchanged for PLE n-grams; timestamps live in text tokens around them.
    const std::vector<int64_t> video_ids = {10, 248053, V, V, V, V, 248054, 11, 248053, V, V, V, V, 248054, 20};
    const auto original = video_ids;
    assert(run(video_ids, {{4, 2, 2}, {4, 2, 2}}, true));
    assert(video_ids == original);
    assert(spans.size() == 2 && spans[0].start == 2 && spans[1].start == 9);
    assert(spans[0].pad == V && spans[1].pad == V);
    cell(2, 2, 2, 2); cell(5, 2, 3, 3); cell(6, 4, 4, 4);
    cell(9, 7, 7, 7); cell(12, 7, 8, 8); cell(13, 9, 9, 9); cell(15, 11, 11, 11);

    // Mixed image + video spans in prompt order.
    assert(run({10, I, I, 20, V, V, 30}, {{2, 2, 1}, {2, 1, 2}}, true));
    assert(spans.size() == 2 && spans[0].pad == I && spans[1].pad == V);
    cell(1, 1, 1, 1); cell(2, 1, 1, 2);
    cell(4, 4, 4, 4); cell(5, 4, 5, 4); cell(6, 6, 6, 6);

    // Disabled flag must reject video_pad spans cleanly; malformed/mixed/trailing spans must reject cleanly.
    assert(!run(video_ids, {{4, 2, 2}, {4, 2, 2}}, false));
    assert(!run({10, V, I, 20}, {{2, 2, 1}}, true));
    assert(!run({10, V, 20}, {{2, 2, 1}}, true));
    assert(!run({10, V, V, 20}, {}, true));
    assert(!run({10, 20}, {{2, 2, 1}}, true));
    assert(!run({10, V, V}, {{2, 2, 1}}, true));
    assert(!run({10, V, V, 20}, {{2, 3, 1}}, true));
    assert(!visual_prompt_positions(video_ids, {}, true, positions.data(), 1, spans, error));

    std::puts("native_video_positions_test: OK");
    return 0;
}

