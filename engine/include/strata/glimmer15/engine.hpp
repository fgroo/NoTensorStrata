// include/strata/glimmer15/engine.hpp - the Muse Glimmer 30B / 1.5-30B (GGUF architecture muse-glimmer) engine:
// the exactness reference path and the serve engine (strata-muse).  Checked against llama.cpp's
// src/models/muse-glimmer.cpp (greedy tokens).  See src/glimmer15/muse_ref.cu and src/glimmer15/muse_engine.cu.
#pragma once

namespace strata::museglimmer {

/// strata-muse-ref --model FILE [--tokens IDS] [--n N] [--ctx N].  Returns the process exit code.
int ref_main(int argc, char** argv);

/// strata-muse: the serve engine (and the one-shot runner) this family is served from.
int run(int argc, char** argv);

}  // namespace strata::museglimmer
