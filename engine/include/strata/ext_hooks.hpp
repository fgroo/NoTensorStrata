// FILE: engine/include/strata/ext_hooks.hpp  (core; the design copy lives at ext/system-one/design/)
// The thin, typed hook seams that let an ext/<feature>/ plugin (ext/system-one today) attach to the engine with
// no line of plugin code, no plugin type and no plugin string in core (ext/README.md rule 4: "thin hooks, not
// inline forks"; one copy only).
//
// THE ZERO-OVERHEAD CONTRACT
//   OFF  (-DSTRATA_EXT_SYSTEM_ONE unset: the release default; engine/cmake/strata_extensions.cmake sets it only
//         when the option is ON): every entry point below is an empty `inline` function with the SAME signature as
//         ON. At -O2 each call folds to nothing - zero instructions, zero symbols, zero strings - and there is NO
//         hook table at all. The call sites in core are identical OFF and ON (no #if at a call site; the only #if
//         in core is around the ON-only deps assembly in generate.cpp, which names main()'s locals).
//   ON   (-DSTRATA_EXT_SYSTEM_ONE=1): a process-wide `Hooks` table of plain function pointers plus the plugin's
//         opaque `void* state`. The plugin fills it (a static initializer in its own TU; the plugin's CMakeLists
//         links that TU whole, or the linker drops an unreferenced object). Every entry point is then one load and
//         one null test when the plugin left that hook unset, one indirect call when it is set.
//
// WHAT CORE NEVER DOES HERE: include a plugin header, name a plugin type, spell a plugin flag. The plugin's side
// (ext/system-one/hooks/) casts the opaque pointers back to its own types; the engine operations it drives
// between its requests arrive as typed refs + the two operations that close over generate.cpp's private
// locals (run_head, lend) in EngineDeps. Core builds NONE of the fork's closures: the 6 adapters the plugin
// drives are thin compositions of core's own public primitives and live in the plugin (hooks/engine_ops.hpp).
//
// RULES THE PLUGIN'S SIDE KEEPS (ext/README.md, RULES.md law 9): no -fgpu-rdc; GPU helpers are
// `__device__ __forceinline__` headers under ext/system-one/include/; every plugin env var is
// STRATA_EXT_SYSTEM_ONE_*; terminal/serve/system_one.py is never touched (the release stub, gate-v2 §3).
#pragma once

#include <cstdint>
#include <string>
#if defined(STRATA_EXT_SYSTEM_ONE)
#include <functional>   // EngineDeps only: the OFF build pulls nothing beyond <cstdint> and <string>
#include <vector>
#endif

namespace strata::ext {

// ---- S1. the prefill LoRA seam ------------------------------------------------------------------
//
// WHERE: engine/src/prefill/prefill_attn.cpp, right after each of the three projections the fork's m5 FWSP
//        table modifies (run_gdn_layer: attn_qkv and attn_gate; run_qsa_layer: attn_output). The fork had the
//        same three sites inline in its monolithic prefill.cpp.
// WHAT: the plugin adds its low-rank delta INTO d_y in place (Y += B @ A(x)); false + err aborts the run.
//        Applied on every walk (a run_fork branch walk included, as the fork did: the table is a model edit).
// OFF:  nothing. ON + unset: one null test per projection.

enum class LoraTarget : int32_t { kGdnQkv = 0, kGdnGate = 1, kQsaOut = 2 };

struct LoraAddArgs {
    int64_t     layer = 0;       // the GLOBAL trunk layer (l)
    int64_t     pos0 = 0;        // the chunk's first position (p0): the fork's chunk_start_pos
    int64_t     T = 0;           // rows of this chunk
    const void* d_x = nullptr;   // [T x ld_x] the projection's INPUT rows, FP16 (m.mixed_h; m.attn_h at kQsaOut)
    int64_t     ld_x = 0;
    float*      d_y = nullptr;   // [T x ld_y] the projection's OUTPUT the delta is added INTO (m.qkv / m.z / m.bo)
    int64_t     ld_y = 0;
    bool        y_f16 = false;   // the GEMM produced raw FP16 rows (take_raw_f16; false at kQsaOut)
    int64_t     in_dim = 0;      // A(x): x is [T x in_dim]
    int64_t     out_dim = 0;     // B(A(x)): y is [T x out_dim]
};

bool lora_add(LoraTarget target, const LoraAddArgs& a, void* stream, std::string& err) noexcept;

// ---- S2. the prefill layer-input seam ------------------------------------------------------------
//
// WHERE: engine/src/prefill/prefill.cpp, run_impl's trunk layer loop, right before the layer reads m.R (the
//        stable anchor is the STRATA_KVA capture line). ONE seam carries what the fork did with two: its
//        `on_layer_input` std::function (BRIEF-46/47) AND its Stage-A capture tap (the FP16 pack of R_in at
//        one layer) - both read exactly these arguments, so the plugin does the packing in its own callback.
// WHAT: the multi-stream residual ENTERING `layer`: m.R is [T x hc x n_embd] FP32, device, readable until the
//        stream syncs. `in_fork_walk`: true inside a run_fork branch walk - the plugin skips (scoring is not a
//        tick), exactly the fork's `fork_ == nullptr` guard, moved to where it costs nothing when OFF.
// OFF:  nothing. ON + unset: one null test per trunk layer.

bool on_layer_input(int64_t layer, const float* d_R, int64_t T, int64_t hc, int64_t n_embd, void* stream,
                    bool in_fork_walk, std::string& err) noexcept;

// ---- S3. the CLI seam -------------------------------------------------------------------------------
//
// WHERE: engine/src/program/generate_cli_config.cpp, parse_cli_options's unknown-flag branch (the `else` that
//        prints `unknown argument`). The plugin's flags never enter `struct Options` (generate_internal.hpp
//        stays untouched): the plugin keeps them in its own `state`.
// WHAT: argv[index] is a flag core does not know. Returns how many argv slots the plugin consumed (1 for a
//        switch, 2 for `--flag value`); 0 = not mine, and core errors exactly as before. argc/argv are main's.
// OFF:  nothing (an unknown flag is still an error - no behaviour change). ON: one null test per UNKNOWN flag
//       only; the known-flag chain never reaches it.

int32_t parse_args(int argc, const char* const* argv, int32_t index) noexcept;

#if defined(STRATA_EXT_SYSTEM_ONE)
// ---- what the engine hands the plugin at boot (ON only) ------------------------------------------------
//
// generate.cpp fills this from main()'s own locals right before S4; every pointer is non-owning and valid until
// the Scope's destructor has run. RULE (ext/README.md rule 4 - thin hooks, not inline forks): core passes
// REFERENCES and the two operations that touch generate.cpp's private locals (run_head, lend). It does NOT
// build the fork's closures. Everything the fork's binding drove between requests (reset_session,
// capture_h_last, upload_*_mrope, stage_qsa_mirrors, restore_identity_mrope, mark_borrowed_not_resident) is a
// thin composition of core's OWN public primitives (strata::core::lm_head_mix, visual_prompt_positions,
// QsaState, kernels::qsa_step_bytes, the GDN slab memset) over these refs - so the plugin owns those ~8
// adapters in ext/system-one/hooks/engine_ops.hpp, verbatim from the fork's generate.cpp:11037+, and ZERO
// fork logic stays under #if in core. Each pointer is non-null when the build is ON.
struct EngineDeps {
    void*        prefill = nullptr;         // strata::prefill::Prefill*: the serve's prompt path, attached
    void*        session = nullptr;         // core::SessionState*  (ss: the GDN/Conv1D/QSA/PLE state + block.R scratch)
    void*        geometry = nullptr;        // const core::ModelGeometry*
    void*        weights = nullptr;         // const core::WeightTable*
    void*        stream = nullptr;          // the main compute stream (main_cs)
    float*       d_logits = nullptr;        // [n_vocab] FP32: where run_head writes
    const int32_t* host_res = nullptr;      // the expert cache's resident map (>= 0: slot); diagnostics only
    // OPTIONAL - null at boot unless the plugin fills it. `id_to_piece` is not a core local in main() (the fork
    // built its own `fork_id_to_piece`); the plugin may point this at its own table. (There is deliberately NO
    // `native_video` field: on the fork it is a `bool` on Options - core's own `--native-video` flag, which the
    // plugin's CLI seam never sees because core parses it first. A plugin that needs it reads `Options` via its
    // attach() argument, not EngineDeps.)
    const std::vector<std::string>* id_to_piece = nullptr;
    // The M-RoPE table (m4a): main()'s `d_mrope` (device, [cells*3] int32, L4210) + the cell count, which on
    // core is `o.max_context + 64` (the fork had a `mrope_cells` local; core derives it). The fork's
    // upload_tick_mrope closure captured them because the fork built it inside main(); core does not build that
    // closure, so it hands the plugin the table instead. Both null/0 when booted without --vision - the plugin
    // refuses an image tick exactly as the fork's lambda did ("M-RoPE table absent").
    const int32_t* d_mrope = nullptr;      // device pointer; the plugin enqueues its own H2D on the stream above
    int32_t       mrope_cells = 0;
    void*         graphs = nullptr;         // core::SessionGraphs* (ss companion for runtime adapters)
    std::vector<int32_t>* mrope_host = nullptr;   // shared with core's vision path (never shadow-copied)
    bool          native_video = false;     // Options::native_video
    const char*   pack_path = nullptr;      // Options::pack (process lifetime)
    const char*   native_preset = nullptr;  // Options::native_preset (process lifetime)
    const char*   ple_gguf = nullptr;       // Options::ple_gguf (process lifetime)
    int64_t       prefill_chunk = 0;        // Options::prefill_chunk

    // run_head closes over main()'s resident head state - the ONE operation the plugin cannot derive from the
    // refs. `lend` (the multi-GPU chunk loan, defined 10k lines into the serve loop) is NOT available at boot and
    // the fork's own binding left it unset ("single-tenant m2: sp's init-time loan covers the ticks"); it stays
    // null and a plugin that needs a loan asks at attach (S4b), never here.
    std::function<bool(void* stream, std::string& err)> run_head;                    // the head -> d_logits
    std::function<bool(int64_t want_chunk, std::string& err)> lend;                  // null at boot (see above)
};
#else
struct EngineDeps {};                                   // OFF: an empty aggregate, so `EngineDeps deps;` still compiles
#endif

// ---- S4. the engine boot seam and its scope -------------------------------------------------------------
//
// WHERE: engine/src/program/generate.cpp, right after the prompt paths are attached (the anchor is the
//        `vh.n_slots = xcache.slots();` line) - sp exists, the head is resident, no request has run. The
//        Scope is declared on the line ABOVE the deps so its destructor runs on every later exit path while
//        the engine's locals are still alive: the fork's ForkTeardown RAII, without the fork.
// WHAT: TWO call sites, because sp is not alive at the first. boot (L8769, right after the run_head lambda)
//        builds the plugin's world behind `state` (its UDS boundary, coordinator, LoRA runtime, vision reader)
//        from the refs it already has; attach (L11419, after init_prompt_paths) hands it the now-attached
//        prompt path and arms the binding. Either returning false + err exits the engine with that message. shutdown (called by ~Scope, if set) stops and
//        frees it. Core never sees either object.
// OFF:  an empty Scope, an empty EngineDeps and a boot that returns true - all three fold to nothing.
//        (Declare the Scope `[[maybe_unused]]`: an unused guard with a trivial destructor is a -Wunused-variable
//        in the OFF build, and that attribute is the idiom for exactly this.)

bool boot(const EngineDeps& deps, std::string& err) noexcept;

class Scope {
public:
    constexpr Scope() noexcept = default;
#if defined(STRATA_EXT_SYSTEM_ONE)
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() noexcept;
#endif
};

// ---- S5. the FORK evaluation seam ------------------------------------------------------------------------
//
// WHERE: engine/src/program/generate.cpp, the serve loop's request path - five sites (line numbers as at
//        bbbc621ff, before S5). Four are on the line a FORK/FORKI request takes (N1's `is_fork` predicate,
//        L17073; a non-FORK line touches none of them); the fifth is on every request line, with its old arms
//        for a non-FORK one:
//        (0) the request's `endp` / `max_new` (L17089-17090; the fork's 19852-19855): a FORK line has no
//            max_new - its ids start after the verb (`FORK{keys} <prefix>|<b0>...`) and max_new is 0. N1 alone
//            left max_new = strtoll(" 1,2,3|...") = 1 and endp at ",2,3|...": the first prefix token eaten.
//        (1) READY (L14592): the capability word `fork` is appended iff fork_ready() - the server reads it
//            before it sends a FORK line (the fork's own READY said `stop hold holdb fork`).
//        (2) the request parse, beside `std::vector<int64_t> ids;` (L17242): core's OWN grammar splits
//            `<prefix>|<b0>|<b1>...` on `|` into the prefix `ids` and the branch suffixes, sizes fork_max_len
//            (N1's expressions below it) and refuses the malformed cases with the fork's four ERR lines. Then
//            the GUARD: `if (!fork_ready())` the request is refused right there - before any N1 sizing
//            expression, any state or any allocation is touched - else ForkCtx is filled from the request's
//            own locals. A FORK line is otherwise the ordinary prompt read: the prefix `ids` fall through.
//        (3) the fork-in-the-road, right before `if (!refill(err))` (L19891): core lends the chunk for the
//            branches (`lend(want_chunk, err, 0)`; the loan `refill` returns below) and calls fork_pass.
//        (4) after `head_restore()`, before `REUSED` (L19910): fork_score runs the per-branch head; core
//            then applies the live-prefix update, prints the DONE line and `continue`s - a FORK request
//            never reaches the decode windows.
// WHAT: the plugin owns the branch-residual device buffer (its ONE cudaMalloc/cudaFree growth, freed at
//        shutdown) and the fork's 79-line per-branch loop (the head run through run_head into d_logits, the
//        argmax, the `FORKT <bi> <tok>` line and the LP row); core owns the grammar, the loan pair
//        (lend ... refill), the live-prefix update and the reply format. TWO calls, not one: the fork pass
//        runs BEFORE the loan is refilled and the head must be RESTORED before it scores - core's refill /
//        room_close / head_restore sit between them, exactly as in the fork.
// OFF:  fork_ready() is `false`: a FORK line is parsed and refused with ONE ERR line (its grammar errors
//        come first); fork_pass / fork_score are never reached and fold to `false`.
struct ForkCtx {
    // in - core's request parse fills these; the plugin casts `branches` to
    //      const std::vector<strata::prefill::Prefill::ForkBranch>* (core's own type, prefill.hpp)
    const void*   branches = nullptr;    // [n_br] {const int64_t* tokens; int64_t n}: the suffixes after the prefix
    int64_t       n = 0;                 // the prefix length: run_fork's prefix_pos0 (the session holds [0, n))
    const float*  bias = nullptr;        // this request's logit_bias= rows, [n_bias]; added to the head logits
    int64_t       n_bias = 0;
    int32_t       logprobs = -1;         // the request's logprobs= (the parse's default 20 applied); <0: no LP row
    const int32_t* allowed = nullptr;    // this request's allowed= ids, [n_allowed]; the LP row prints only these
    int64_t       n_allowed = 0;
    // out - fork_score writes, core reads after it
    int64_t       emitted = 0;           // the FORKT lines printed
    bool          nonfinite = false;     // a branch's head logits were not finite: core ends the request as #879
};

#if defined(STRATA_EXT_SYSTEM_ONE)
// ---- the table (ON only) -----------------------------------------------------------------------------------
//
// Process-wide: one engine per process (the serve spawns one process per model), and the plugin's binding is
// process-wide too. The reference-counting alternative (a per-Prefill member) cannot reach the peeled attention
// slices (prefill_attn.cpp's Impl methods carry no Prefill back-pointer) without threading a field through the
// *LayerCtx structs; a table reaches every site with one line each.
//
// Constant-initialized (every member null) so a plugin's static initializer may write into it at load with no
// static-init-order hazard; the plugin never reads another plugin's entries.
struct Hooks {
    void* state = nullptr;   // the plugin's opaque state: parse_args may allocate it, boot fills it, shutdown frees it

    bool (*lora_add)(void* state, LoraTarget target, const LoraAddArgs& a, void* stream, std::string& err) noexcept = nullptr;
    bool (*on_layer_input)(void* state, int64_t layer, const float* d_R, int64_t T, int64_t hc, int64_t n_embd,
                           void* stream, std::string& err) noexcept = nullptr;
    int32_t (*parse_args)(void* state, int argc, const char* const* argv, int32_t index) noexcept = nullptr;
    bool (*boot)(void* state, const EngineDeps& deps, std::string& err) noexcept = nullptr;
    bool (*attach)(void* state, void* prefill, std::string& err) noexcept = nullptr;   // sp is real only after init_prompt_paths
    void (*shutdown)(void* state) noexcept = nullptr;
    bool (*fork_pass)(void* state, ForkCtx& ctx, std::string& err) noexcept = nullptr;   // S5: grow d_R, run_fork
    bool (*fork_score)(void* state, ForkCtx& ctx, std::string& err) noexcept = nullptr;  // S5: per-branch head + FORKT/LP
};

inline Hooks g_hooks{};                       // C++17 inline variable: one entity across every TU, zero-initialized
inline Hooks& hooks() noexcept { return g_hooks; }

// ---- ON: the entry points (one load + one null test each) ------------------------------------------------

inline bool lora_add(LoraTarget target, const LoraAddArgs& a, void* stream, std::string& err) noexcept {
    const auto fn = g_hooks.lora_add;
    return fn == nullptr || fn(g_hooks.state, target, a, stream, err);
}

inline bool on_layer_input(int64_t layer, const float* d_R, int64_t T, int64_t hc, int64_t n_embd, void* stream,
                           bool in_fork_walk, std::string& err) noexcept {
    const auto fn = g_hooks.on_layer_input;
    return fn == nullptr || in_fork_walk || fn(g_hooks.state, layer, d_R, T, hc, n_embd, stream, err);
}

inline int32_t parse_args(int argc, const char* const* argv, int32_t index) noexcept {
    const auto fn = g_hooks.parse_args;
    return fn == nullptr ? 0 : fn(g_hooks.state, argc, argv, index);
}

inline bool boot(const EngineDeps& deps, std::string& err) noexcept {
    const auto fn = g_hooks.boot;
    return fn == nullptr || fn(g_hooks.state, deps, err);
}

// L11419 `vh.n_slots = xcache.slots();` - the init_prompt_paths aftermath: sp now exists. The binding is
// armed HERE, not at boot (the fork's binding.init() needs the attached prompt path).
inline bool attach(void* prefill, std::string& err) noexcept {
    const auto fn = g_hooks.attach;
    return fn == nullptr || fn(g_hooks.state, prefill, err);
}

// S5. The guard (site 2) and the two calls (sites 3, 4). A null hook is "no evaluator": fork_ready says so
// and a call through one reports it in `err` - the guard makes that unreachable; it is here so an ERR line
// is never empty. Both hooks are noexcept; false + err aborts the request (the fork's discipline).
inline bool fork_ready() noexcept { return g_hooks.fork_pass != nullptr && g_hooks.fork_score != nullptr; }

inline bool fork_pass(ForkCtx& ctx, std::string& err) noexcept {
    const auto fn = g_hooks.fork_pass;
    if (fn == nullptr) { err = "FORK: no fork evaluator is attached"; return false; }
    return fn(g_hooks.state, ctx, err);
}

inline bool fork_score(ForkCtx& ctx, std::string& err) noexcept {
    const auto fn = g_hooks.fork_score;
    if (fn == nullptr) { err = "FORK: no fork evaluator is attached"; return false; }
    return fn(g_hooks.state, ctx, err);
}

inline Scope::~Scope() noexcept {
    if (g_hooks.shutdown != nullptr) g_hooks.shutdown(g_hooks.state);
}

#else
// ---- OFF: the same signatures, empty (unnamed parameters: no warning, no code) ------------------------------
//
// A call site reads `if (!strata::ext::on_layer_input(l, m.R, T, g.hc, g.n_embd, m.cs, fork_ != nullptr, err))
// return false;` and at -O2 the inlined `true` folds the branch away, the argument expressions are dead and
// go with it (the `fork_ != nullptr` load included). Proven under ext/system-one/design/PROOF.txt.

inline bool lora_add(LoraTarget, const LoraAddArgs&, void*, std::string&) noexcept { return true; }
inline bool on_layer_input(int64_t, const float*, int64_t, int64_t, int64_t, void*, bool, std::string&) noexcept { return true; }
inline int32_t parse_args(int, const char* const*, int32_t) noexcept { return 0; }

inline bool boot(const EngineDeps&, std::string&) noexcept { return true; }
inline bool attach(void*, std::string&) noexcept { return true; }

inline bool fork_ready() noexcept { return false; }           // S5: a FORK line is parsed, then refused
inline bool fork_pass(ForkCtx&, std::string&) noexcept { return false; }
inline bool fork_score(ForkCtx&, std::string&) noexcept { return false; }

#endif
}  // namespace strata::ext
