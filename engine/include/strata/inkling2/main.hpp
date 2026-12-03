// include/strata/inkling2/main.hpp - the Inkling-2-Mini engine path as a library, the same shape as
// qwen35's: `strata` hands an inkling2/inkling2_loop model to it at the family switch, and the thin
// strata-inkling2 binary wraps the same entry.  v1: single session, full reprocess per request (no
// prefix cache), greedy or temp/top_p/top_k/min_p/seed sampling, EOS 200006.
#pragma once

namespace strata::inkling2 {

/// The engine's command line: --pack/--model/--native DIR (the raw-layout pack), --max-context/--ctx N,
/// --serve, --prefill/--chunk N (the prompt chunk, default 1024), --n/--max-new N and --force IDS for
/// the one-shot form.  Unknown --flags are skipped (with their value), as qwen35 does for serve's extras.
/// Returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::inkling2
