// bench/hip_meminfo_idle.hip - the reading of hipMemGetInfo in an idle context, watched (the 08.12. finding behind
// conversation_snapshot_test's allocation check, e81432248): on the RX 6800 under ROCm 7.2.53211 a context that does
// nothing - one hipMalloc freed, then a sample every 500 ms - reports 10,240 KiB less free VRAM for about 1.5 s every 8 s,
// while the card's /sys/class/drm/card*/device/mem_info_vram_used is flat while no HIP process exists. The runtime's
// own periodic block, inside the process; not an allocation of the program's.
//
// build by hand: /opt/rocm/lib/llvm/bin/clang++ -O2 --offload-arch=gfx1030 bench/hip_meminfo_idle.hip -o <out> -lamdhip64
// run:            <out>            (prints every change of the reading over 60 s)
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <thread>
int main() {
    char* d = nullptr;
    if (hipMalloc(&d, 1 << 20) != hipSuccess) { std::printf("no GPU\n"); return 77; }
    (void) hipFree(d);
    size_t f = 0, t = 0;
    if (hipMemGetInfo(&f, &t) != hipSuccess) return 2;
    long long prev = (long long) (f >> 10);
    std::printf("start free %lld KiB\n", prev);
    for (int i = 0; i < 120; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        if (hipMemGetInfo(&f, &t) != hipSuccess) return 2;
        const long long cur = (long long) (f >> 10);
        if (cur != prev) { std::printf("  t=%.1f s: %+lld KiB\n", (i + 1) * 0.5, cur - prev); prev = cur; }
    }
    std::printf("end free %lld KiB\n", prev);
    return 0;
}
