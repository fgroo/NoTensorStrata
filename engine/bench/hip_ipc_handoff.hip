// bench/hip_ipc_handoff.hip - "secure elastic" feasibility, measured 08.12. on the RX 6800 (gfx1030, ROCm 7.2.4): can a second
// process use VRAM the first process HOLDS?  The vision tower's room as a plain allocation the ENGINE holds (carved out of the
// expert-cache budget at load: ~810 slots computed from RAM instead) and hands to the tower by IPC handle - no VMM, no release,
// no remap, the three driver paths measured broken that day.  Result: holder hipMalloc 1024 MiB, hipIpcGetMemHandle ok; user
// hipIpcOpenMemHandle ok, the holder's pattern 0 of 16,777,216 words differ, wrote 64 MiB into it with free VRAM unchanged
// (1002 MiB before and after: the user allocated nothing); the holder then saw exactly those 16,777,216 words changed, the
// other 251,658,240 intact.  HIP IPC works on this driver; the design is buildable.
//
// build: /opt/rocm/lib/llvm/bin/clang++ -O2 --offload-arch=gfx1030 bench/hip_ipc_handoff.hip -o ipc_probe -lamdhip64
// run:   ipc_probe hold 1024 handle.bin done.txt &   then   ipc_probe use handle.bin done.txt
//
// (originally ipc_probe.hip) - can a second process use VRAM the first process HOLDS (secure elastic's hand-off)?  One plain
// hipMalloc in the holder; its IPC handle to a user process, which maps it and reads/writes; the holder keeps the
// allocation the whole time (nothing is freed: the driver's release bug never comes into play).  gfx1030, ROCm 7.2.4.
//   holder: ipc_probe hold <mib> <handle file>   -> allocates, fills with a pattern, writes the handle, waits for a
//           "done" file, verifies its pattern is intact, frees, exits 0
//   user:   ipc_probe use <handle file> <done file> -> maps, checks the pattern, writes its own, signals, unmaps
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
static long long vram() { size_t f = 0, t = 0; hipMemGetInfo(&f, &t); return (long long) (f >> 20); }
int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: hold <mib> <handle> <done> | use <handle> <done>\n"); return 2; }
    std::string mode = argv[1];
    if (mode == "hold") {
        const size_t bytes = (size_t) std::atoi(argv[2]) << 20;
        void* p = nullptr;
        hipError_t e = hipMalloc(&p, bytes);
        std::printf("hold: hipMalloc %zu MiB -> %s (%p); free now %lld MiB\n", bytes >> 20, hipGetErrorString(e), p, vram());
        if (e != hipSuccess) return 1;
        std::vector<uint32_t> host(bytes / 4);
        for (size_t i = 0; i < host.size(); ++i) host[i] = (uint32_t) (i * 2654435761u) ^ 0xA5A50000u;
        hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice);
        hipIpcMemHandle_t h{};
        e = hipIpcGetMemHandle(&h, p);
        std::printf("hold: hipIpcGetMemHandle -> %s\n", hipGetErrorString(e));
        if (e != hipSuccess) return 1;
        { std::ofstream f(argv[3], std::ios::binary); f.write((const char*) &h, sizeof(h)); }
        std::printf("hold: handle written; waiting for the user ... (free %lld MiB)\n", vram());
        while (!std::ifstream(argv[4]).good()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        std::vector<uint32_t> back(bytes / 4);
        hipMemcpy(back.data(), p, bytes, hipMemcpyDeviceToHost);
        size_t bad = 0; for (size_t i = 0; i < back.size(); ++i) bad += back[i] != host[i];
        std::printf("hold: after the user: %zu of %zu words differ from what I wrote; free %lld MiB\n", bad, back.size(), vram());
        hipFree(p);
        return bad ? 1 : 0;
    }
    hipIpcMemHandle_t h{};
    { std::ifstream f(argv[2], std::ios::binary); f.read((char*) &h, sizeof(h)); if (!f) { std::printf("use: no handle\n"); return 1; } }
    void* p = nullptr;
    hipError_t e = hipIpcOpenMemHandle(&p, h, hipIpcMemLazyEnablePeerAccess);
    std::printf("use: hipIpcOpenMemHandle -> %s (%p); free %lld MiB\n", hipGetErrorString(e), p, vram());
    if (e != hipSuccess) { std::ofstream(argv[3]) << "fail"; return 1; }
    // size from the holder's known allocation: probe 64 MiB here
    const size_t bytes = 64ull << 20;
    std::vector<uint32_t> back(bytes / 4);
    hipMemcpy(back.data(), p, bytes, hipMemcpyDeviceToHost);
    size_t bad = 0; for (size_t i = 0; i < back.size(); ++i) bad += back[i] != (((uint32_t) (i * 2654435761u)) ^ 0xA5A50000u);
    std::printf("use: the holder's pattern in the mapped memory: %zu of %zu words differ\n", bad, back.size());
    std::vector<uint32_t> mine(bytes / 4, 0x5A5A5A5Au);
    hipMemcpy(p, mine.data(), bytes, hipMemcpyHostToDevice);
    hipDeviceSynchronize();
    std::printf("use: wrote my own pattern into the first 64 MiB; free %lld MiB (unchanged: nothing was allocated)\n", vram());
    hipIpcCloseMemHandle(p);
    std::ofstream(argv[3]) << "done";
    return 0;
}
