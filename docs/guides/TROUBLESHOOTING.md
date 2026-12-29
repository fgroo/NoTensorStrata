# Troubleshooting

This page is for anyone whose setup or startup fails, or whose answers go wrong. Find your symptom below. Each entry gives one fix.
The fork installs from a [source checkout](SOURCE_INSTALL.md): `./setup.sh`, then the `notstrata` launcher; there are no
installers, no desktop app and no `.bat` files in this fork. Detailed engine errors are in the
[engine reference](../arch/DETAILS.md#troubleshooting).

**Quick check.** Run these and keep the output for a bug report:

```sh
./setup.sh --check        # ROCm/HIP packages - names what is missing, with install hints
notstrata doctor          # every path and tool the launch needs
notstrata doctor q40      # per model: what is on disk and what is missing
```

## Checking what is here

**`notstrata doctor`.**
A read-only check (it changes nothing): which paths and tools the launch needs, and, per model, what is on
disk and what is missing. `notstrata setup q40 --plan` prints the download and disk estimate for the machine
without changing anything. Put their output into a bug report.

**A new engine build misbehaves.**
Source-checkout engines keep the replaced one in `engine/.previous`: `python terminal/setup.py --rollback-engine`
puts the old one back and keeps the newer one there, so run it again to go forward (#670). Rebuild with
`./setup.sh` after fixing the problem.

## While setting up or starting

**My PC froze, or got very slow, the first time the engine started.**
That is normal while it starts, most of all the first time. The engine loads tens of GB into your RAM, locks
part of it for the graphics card, and works out how much of the model fits in VRAM. The mouse can freeze for a
few minutes. **Wait, and don't close the window.** The next starts are much faster. Still frozen after 10
minutes? Restart the PC, close other programs (browsers use a lot of RAM) and try again. If it keeps happening,
pick a smaller quant or context.

**A download stopped.**
Rerun the same setup command (for example `notstrata setup q40`). Completed model-download steps are reused.
Check free space and the error message.

**Setup says a file does not match its checksum.**
Setup checks every downloaded model file's SHA-256 against the pinned commit. On a mismatch the file is
reported and the install stops; a file in your own folder is never deleted. Check the disk and network and run
setup again. (`STRATA_ALLOW_UNPINNED=1` takes a repository's current file without the check; it is off by
default and setup says so when it is set.)

**The engine stops at the start with no line in its log, and the error says `the engine process ended: ...`.**
The error names how the system ended the engine process, because the engine log is silent then: for example `killed by signal 4 (SIGILL, Illegal
instruction)` on Linux. An illegal instruction means the engine ran an instruction
the CPU cannot execute; the error lists the AVX, AVX2, FMA and F16C flags the CPU lacks, or says the CPU has them all, which is a bug in the engine.
Report it with the CPU model.

**Startup takes a long time or the computer becomes slow.**
Large models need time to check files, prepare packs and fill memory. A first start can take many minutes; there is
no fixed startup time. The engine reads tens of GB into RAM, and the second start is faster while the files are in the OS
cache. Watch progress and the engine log. If memory pressure is high, close memory-heavy programs and try a
smaller model or context.
On Linux the engine asks the kernel to read the model files ahead (a cold start went from ~920 s to 70 s on one PC);
`STRATA_READ_AHEAD=0` turns that off. With transparent huge pages on `always`, the arena does not ask for `MADV_HUGEPAGE`
on top (a fragmented machine spent minutes compacting memory, #771); `STRATA_NO_ARENA_THP=1` skips that request on any setting.

**Port 23420 (or 8080) is already in use, or I changed a running model's settings.**
A serve may already be running: `notstrata stop` stops this repo's engine/server/vision processes, and
`notstrata heal` stops, frees the port and prints state. To run beside it, start the launcher with another
port, for example `notstrata -p 23421`. Only an address that is really taken says "already in use"; any other
reason (the config's `"host"` is not an address of this PC, or the OS reserved the port) is printed as what
the OS said, with what to change (#769). Do not stop an unrelated program just because it holds the port.

**The engine stops on a small GPU or low-memory computer. Can I turn the draft layer off?**
Yes. The draft layer (MTP) is what makes answers faster, and it takes about 1 GB of graphics memory (plus some RAM and a
memory copy that grows with the context). Without it the expert cache gets that memory back and answers are slower. Turn
it off for one serve with `--drafter none` (`notstrata --drafter none q40`), or by hand: add `"mtp": false` (or remove the
drafter's flags) from the model's `strata-<model>.json` args. Also try a smaller quant or context. Keep some VRAM
free for the display; setting the reserve to zero is not a general speed fix.

**I changed `strata-<model>.json` by hand and the change came back.**
Engine options you add to `args` by hand are kept: the file has two helper keys for this. `user_args` lists your
options; every start and every setup run puts them over the ones setup generates, and for the same option your
value wins. `args_written` is a copy of `args` as setup last wrote it, so an option you added or changed in
`args` is noticed and moved into `user_args` the next time setup touches the file. To undo one, delete it from
both `args` and `user_args`. Setup keeps the earlier file as `strata-<model>.json.bak`. Inspect the effective
config rather than assuming a saved preference was applied.

**Pictures are refused, or slow.**
"this server was started without the vision encoder": the model was set up for text only (or the engine build
has no picture reader). Run setup again and answer the vision question (or start the launcher with the `video`
/ `no-vision` modifiers). Pictures are on by default wherever a model can read them. The reader runs on the
CPU under 24 GB of graphics memory and on the card from 24 GB (the fork's HIP build puts it on the GPU where
ROCm's build packages built it). Pictures that take several seconds (about 3 s at 300 image tokens on 8 cores,
more with more tokens) are read by the CPU reader. On AMD the card's reader is `strata-vision-hip`; if it
cannot start, the server prints "the GPU picture reader did not start (...); pictures are read on the CPU" and
goes on with the CPU reader.

**Python or the build tools could not be installed.**
Install what it names (links are printed), then run it again. Everything already done is kept.

## While it answers

**It is slow and the disk light keeps blinking.**
Your PC is out of free RAM, or the chosen model exceeds the available RAM/VRAM and is using the file tier. Close other
programs, check memory in the monitor, and pick a smaller model, quant or context. Compare performance
only with the same hardware and workload.

**An answer stopped with "the engine stopped unexpectedly".**
Usually not enough RAM (on Linux the system then stops the engine). Just send your message again: Strata starts the
engine by itself. If it keeps happening, close other programs or pick a smaller size.

**On Linux the engine stops with "exit code -9", but nothing ran out of RAM.**
Check system logs for an out-of-memory kill first. Then check `ulimit -R`. If it prints 0 (or any number), the desktop
session sets a real-time CPU limit: the audio system (PipeWire) does that when rtkit is not installed, and every program
started from the desktop inherits it. The kernel can then end a program with signal 9 and no message. Install `rtkit`, or
start Strata outside the session's limits, for example `systemd-run --user --collect -p LimitRTTIME=infinity -- strata serve ...`.
Strata prints a warning at start when it sees this limit.

**The prompt exceeds the context.**
The conversation is longer than the context you chose. Start a new chat, shorten the input. A larger context
needs more memory: run setup again and pick a bigger context; for q40 the launcher presets `q40-512k` /
`q40-1m` serve the bigger contexts directly.

**It is slower than the tables.**
The monitor plugged into the graphics card and other GPU programs take VRAM from the expert cache; RAM running below its
rated speed (enable EXPO/XMP in the BIOS) slows the CPU half.

**An earlier reply that came back empty is gone from the chat history (0.1.40, #843).**
The server leaves out finished assistant turns that have no text, so the next reply does not copy the empty ones.
`STRATA_KEEP_EMPTY_TURNS=1` in the server's environment renders them as before.

**Decode is several times slower with `--expert-cache N` than with `auto` (#781, #831).**
An explicit N is a byte budget that is not checked against the free VRAM once the slots are written. On a card it
fills (the log says `0 MiB of VRAM free with everything loaded - LOW`), the driver pages the GPU's memory and decode drops
from 100 to 14 tok/s with only a few hundred slots too many. Use `--expert-cache auto`, or a smaller N.

**A low-RAM PC (about 32 GB) stalls with `--resident-budget-gib N` (#649).**
The budget is pinned (locked) in RAM, which leaves the OS and the CPU workers little room. `STRATA_RESIDENT_PIN=0` keeps
it pageable (also the RAM copy the engine makes on its own when the expert arena does not fit); a smaller budget works too.

**Decode got slower in 0.1.40 on a 32 GB PC with `--resident-budget-gib N`, and the drive is read hard (#1194, #1116, #1085).**
The start line "the file tier reads unbuffered" means the experts outside the RAM copy are read straight from the drive.
0.1.40 chose that whenever the free RAM could not hold all of them; but the same few come back token after token, and
a cache a twentieth of their size serves most of the repeats. 0.1.40.2 asks for that much (at least 1.5 GiB beside the
4 GiB headroom) and reads through the cache otherwise, which measured 7% to 118% faster decode with a third to a sixth of
the drive traffic on a 20 to 32 GB box. On 0.1.40 / 0.1.40.1: `STRATA_UNBUFFERED_LOAD=0` does the same, `=1` forces the
unbuffered reads.

**Linux: the start is OOM-killed while the engine allocates the page-locked expert copy (#1250).**
Page-locked pages come from the driver in one go and cannot wait for the kernel to give back file cache, so with the
model files' cache in the way (little really free RAM, much "available") the host could run out. Since 0.1.40.2 the engine
gives back the cached pages of the model files it mapped before it page-locks the copy; when the really free RAM still
does not cover it, it takes the pages in 1 GiB steps while the RAM available (cgroup limits included) stays above the
headroom, page-locks what it has, and keeps the rest resident but pageable with a warning ("only N of M GiB could be
page-locked"): the answers are the same, only the copies of the pageable part to the GPU go through the CPU.
`STRATA_PIN_GUARD=0` turns this off, `STRATA_PIN_RESERVE_GIB=N` sets the RAM that must stay free (default:
`STRATA_RESIDENT_HEADROOM_GIB`, 4 GiB).

**A Turing card (RTX 20) reads prompts above ~90K tokens differently (0.1.40, #743).**
The prompt's top-k selection takes a wider kernel there, with the same ids. `STRATA_TOPK_STREAM=0` restores the old one.

## AMD cards

**"No AMD GPU found (the amdgpu driver's KFD topology is empty)" on Linux.**
The kernel's amdgpu driver is not loaded for the card. Integrated Radeon GPUs are listed as not supported; setup
lists every card it found and whether Strata can use it.

**The engine stops at start with the card's name, its architecture and the build's list.**
The engine was compiled for another card (for example after moving the checkout to another PC). Run `./setup.sh`
again: it compiles the engine for this card's architecture.

**Large pinned host allocations fail on ROCm although RAM is free.**
See [AMD_HIP.md](../arch/AMD_HIP.md#model-and-serving-configuration): the mapped expert mode avoids the full pinned arena.

**"verify: timed out at layer N" or "no progress for 60 s" on AMD (Linux), mostly with `--mmap-experts`.**
Two reports fixed it with `"GPU_PINNED_MIN_XFER_SIZE": "1048576"` (RX 6800) or `"HSA_USERPTR_FOR_PAGED_MEM": "0"` (two
R9700) in the `env` block of the server JSON, then a restart. Experimental, one machine each; on a systemd unit use
`MemoryMax`, not `MemoryHigh`. Details: [AMD_HIP.md](../arch/AMD_HIP.md#linux-verify-timeouts-while-the-kernel-reclaims-host-memory).

**The GPU driver resets or the engine dies mid-answer on a long prompt with KV streaming (a TDR on some cards; #613, #579, #541).**
Strata says "the GPU stopped responding" in the log. It was seen with KV streaming on (`--kv-resident 32768`, which
setup turns on from 64K context) while reading a long prompt. Try these in order, one at a time, and note what changed:
1. **Keep the evidence.** The last ~80 lines of the engine log (`strata-<model>.log` in the checkout; the server window
   shows the same lines), your AMD driver version, your card, the Strata version, and the exact steps (context size,
   how long the prompt was, which app sent it).
2. **Find the step that hangs:** add `"STRATA_PF_STEP_SYNC": "1"` to the `"env"` block of the model's run config
   (`strata-<model>.json`) and restart. The prompt path then waits for the GPU after each step and logs any step over
   250 ms, so the log names the step. It is slower; use it to diagnose, then take it out.
3. **`"STRATA_KV_HOST_DMA": "1"`** in the same `"env"` block: no GPU kernel writes the RAM copy of the K/V during a
   prompt, it is copied by DMA instead. Same answers. On AMD this is off until you set it.
4. **No KV streaming:** run setup again and pick a smaller context (or remove `--kv-resident` and its number from
   `"args"` in the JSON, with a context that fits the VRAM).
5. **A smaller prompt chunk:** change `--prefill` in `"args"` (for example `--prefill 512`). Prompts are read more slowly.
6. **Driver:** use the newest AMD Software release for your card (Adrenalin, not a distribution's placeholder driver) and
   restart after installing. If it started after a driver update, test going back one version.

## Source-checkout problems

Python/venv, build prerequisites and generated `run-<model>` scripts belong to [SOURCE_INSTALL.md](SOURCE_INSTALL.md);
the entries above marked "source checkout" are the common ones. Use the backend guide ([AMD_HIP.md](../arch/AMD_HIP.md)) for
build prerequisites. If `git pull` fails in an old clone, back up local work before recovering the checkout; do not
overwrite local branches or edits just to make `git pull` succeed.

## Logs and bug reports

**Sending logs for a bug report.**
- The engine log is `strata-<model>.log` in the checkout folder.
- Include the output of `./setup.sh --check`, `notstrata doctor` and, for a running serve, the server's `/health` answer.

Look through a log before you send it, and never send an API key. Include model and quantization, OS, GPU/VRAM, RAM,
driver, Strata and engine versions, exact command, expected result and actual error. The full table of error messages,
with the older engine fixes, is in the [details](../arch/DETAILS.md#troubleshooting).
