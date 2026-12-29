// strata_s1_uds_mock_server_main.cpp — standalone mock ForkUdsServer for the Bun client
// tests (terminal/tools/system_one/forkUdsClient.test.ts). Spawns the exact production
// ForkUdsServer + ForkSessionManager on a caller-chosen AF_UNIX path with the deterministic
// MockForkBackend, prints READY on stdout when listening, and runs until SIGTERM.
//
// Usage: strata_s1_uds_mock_server <socket-path> [--rewind-fail-every N] [--trim-fail-every N] [--script tok=score]...
//   --rewind-fail-every N : fail every Nth rewind_to_pin (exercises REWIND_FAILED recovery)
//   --trim-fail-every N   : fail every Nth trim_to_sub_pin (exercises EXCURSION_FAILED recovery)
//   --script tok=score    : pre-seed scripted_tops so the branch whose first suffix token is
//                           `tok` reads `score` (e.g. --script 61=3.0 fires that option via raw_affirm)

#include "mock_fork_backend.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    std::string sock_path;
    int rewind_fail_every = 0;
    int trim_fail_every = 0;
    std::vector<std::pair<int32_t, double>> script;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rewind-fail-every" && i + 1 < argc) {
            rewind_fail_every = std::atoi(argv[++i]);
        } else if (a == "--trim-fail-every" && i + 1 < argc) {
            trim_fail_every = std::atoi(argv[++i]);
        } else if (a == "--script" && i + 1 < argc) {
            const std::string kv = argv[++i];
            const auto eq = kv.find('=');
            if (eq == std::string::npos) {
                std::fprintf(stderr, "bad --script (want tok=score): %s\n", kv.c_str());
                return 2;
            }
            script.emplace_back(static_cast<int32_t>(std::atoi(kv.substr(0, eq).c_str())),
                                std::atof(kv.substr(eq + 1).c_str()));
        } else if (sock_path.empty()) {
            sock_path = a;
        } else {
            std::fprintf(stderr, "usage: %s <socket-path> [--rewind-fail-every N] [--trim-fail-every N] [--script tok=score]...\n", argv[0]);
            return 2;
        }
    }

    if (sock_path.empty()) {
        std::fprintf(stderr, "usage: %s <socket-path> [--rewind-fail-every N] [--trim-fail-every N] [--script tok=score]...\n", argv[0]);
        return 2;
    }

    MockForkBackend backend;
    backend.rewind_fail_every = rewind_fail_every;
    backend.trim_fail_every = trim_fail_every;
    {
        std::lock_guard<std::mutex> lk(backend.mu_);
        for (const auto& [tok, score] : script) {
            backend.scripted_tops[tok] = make_binary_top(score);
        }
    }

    strata::serve::ForkSessionManager mgr(backend, /*img_lru_cap=*/8);
    strata::serve::ForkUdsServer server(sock_path, mgr);
    if (!server.start()) {
        std::fprintf(stderr, "FATAL: failed to start ForkUdsServer on %s\n", sock_path.c_str());
        return 1;
    }
    std::printf("READY\n");
    std::fflush(stdout);
    for (;;) {
        std::this_thread::sleep_for(std::chrono::minutes(1));  // SIGTERM terminates us
    }
}
