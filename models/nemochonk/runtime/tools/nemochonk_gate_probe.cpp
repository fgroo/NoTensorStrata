// ncx_gate_probe.cpp - feasibility-gate probe: dump Ultra pack expert codec stats (read-only)
// build: g++ -O2 -std=c++17 -I engine/src/nemochonk/ncx -I engine/include -I engine/third_party/zstd-dec ncx_gate_probe.cpp ncx/nemochonk_pack.cpp -lzstd-dec? (or the static lib)
#include "nemochonk_pack.hpp"
#include <cstdio>
#include <map>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s pack\n", argv[0]); return 2; }
    nemochonk::Pack p;
    std::string err;
    if (!p.open(argv[1], err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
    std::printf("path=%s size=%.2f GiB profile=%u gguf=%d n_experts=%d moe_layers=%zu tensors=%zu\n",
                p.path.c_str(), (double)p.size / 1073741824.0, p.profile, (int)p.is_gguf, p.n_experts, p.moe_ids.size(), p.tensors.size());
    std::printf("sec_lens: ");
    for (int i = 0; i < 6; ++i) std::printf("[%d]=%.3f GiB ", i, (double)p.sec_len[i] / 1073741824.0);
    std::printf("\n");
    std::map<std::pair<int, int>, int> codec;  // (c1,c2) -> count
    std::map<unsigned, int> flg;
    uint64_t bytes_min = ~0ull, bytes_max = 0, bytes_sum = 0;
    for (auto& x : p.experts) {
        codec[{x.c1, x.c2}]++;
        flg[x.flags]++;
        bytes_min = std::min<uint64_t>(bytes_min, x.bytes);
        bytes_max = std::max<uint64_t>(bytes_max, x.bytes);
        bytes_sum += x.bytes;
    }
    for (auto& kv : codec) std::printf("codec c1=%u c2=%u: %d experts\n", kv.first.first, kv.first.second, kv.second);
    for (auto& kv : flg) std::printf("flags=0x%x: %d\n", kv.first, kv.second);
    std::printf("slab bytes min=%llu max=%llu avg=%.1f MiB total=%.2f GiB over %zu experts\n",
                (unsigned long long)bytes_min, (unsigned long long)bytes_max, (double)bytes_sum / p.experts.size() / 1048576.0,
                (double)bytes_sum / 1073741824.0, p.experts.size());
    // first expert example
    if (!p.experts.empty()) {
        auto& x = p.experts[0];
        std::printf("expert[0]: c1=%u c2=%u flags=0x%x off=%llu bytes=%u w2off=%u lid=%u\n",
                    x.c1, x.c2, x.flags, (unsigned long long)x.off, x.bytes, x.w2off, x.lid);
    }
    // w1 [4096,768] sb check: bytes/w1 must equal rows*cols/256*sb_bytes(c1)
    if (!p.experts.empty()) {
        auto& x = p.experts[0];
        auto mb = [&](int c, uint64_t r, uint64_t c2) { return nemochonk::matrix_bytes(c, r, c2); };
        std::printf("check w1 S3=%llu actual w2off=%u ; w2 S3=%llu actual bytes=%u\n",
                    (unsigned long long)mb(x.c1, 4096, 768), x.w2off, (unsigned long long)mb(x.c2, 768, 4096), x.bytes);
    }
    return 0;
}
