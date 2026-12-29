// include/strata/inkling2/main.hpp - the Inkling-2-Mini engine path as a library, the same shape as
// qwen35's: `strata` hands an inkling2/inkling2_loop model to it at the family switch, and the unified
// strata-inkling2mini binary dispatches `--pack DIR` to run_pack() when built with STRATA_INKLING2_PACK=1
// (strata-inkling2 stays as a 1-release compat symlink/wrapper).  v1 pack backend: single session
// (hold=0), full reprocess per request (no prefix cache), greedy or temp/top_p/top_k/min_p/seed sampling,
// EOS 200006.
#pragma once

namespace strata::inkling2 {

inline constexpr int kPackChunkMin = 1;
inline constexpr int kPackChunkMax = 4096;
inline constexpr int kPackCtxMin = 256;

/// Pack-backend entry point invoked by strata-inkling2mini when `--pack DIR` is passed and
/// STRATA_INKLING2_PACK=1, and by the legacy strata-inkling2 wrapper / `strata` family switch.
/// Accepts `--pack DIR`, legacy discarded `--native`/`--model PATH`, `--max-context`/`--ctx N` (>= 256),
/// `--prefill`/`--chunk N` (1..4096, default 1024), `--serve`, `--vision [PATH]` (bare boolean deprecated),
/// `--dflash2-*`, and ignored `--n`/`--max-new`/`--tokens`/`--force`. Unknown `--flags` are skipped.
int run_pack(int argc, char** argv);

/// Backwards-compatible alias of run_pack() used by `strata` (generate.cpp) and strata-inkling2.
int run(int argc, char** argv);

}  // namespace strata::inkling2
