# Host memory: give the expert arena hugepages

The engines pin their expert arena in host RAM: ~31 GiB for Qwen3.8-Flash-Next (15,951 pages of 2 MiB),
~13.2 GiB for Qwen4-35B-A3B (6,761 pages). On the Linux default (`vm.nr_hugepages=0`, transparent huge
pages `always`) the arena sits on THP pages, and every engine start/stop plus a busy desktop scatters the
zone's free 2 MiB blocks; page faults then trigger memory compaction, and while the kernel moves pages the
AMD KFD **evicts the engine's GPU work**. The symptom is bimodal decode on the same conversation — one
request fast, the next slow, at the same expert-cache hit rate — and the engine log names it:
`MAP_HUGETLB unavailable (needed 15951 2 MiB pages, vm.nr_hugepages=0)`.

Reserve the pool at boot, before the desktop starts:

```
# /etc/sysctl.d/90-strata-hugepages.conf   (then reboot)
vm.nr_hugepages = 16000      # Flash-Next's arena needs 15,951 pages of 2 MiB = 31 GiB, all or nothing
vm.swappiness = 60
```

Qwen4-35B-A3B alone needs ~7,000 pages for its 13.2 GiB arena — reserve what your RAM allows; the pool
must be free at boot, so this is for 64 GB boxes. On 32 GB the arena stays on THP pages: reboot before
long sessions, avoid repeated engine restarts, keep the desktop's memory use low.

On the reference box this moved the kernel's eviction counter at engine load from 33–72 s to 21 ms, and a
real agent workload (7–26K context, browser running) from 26–39 to 42–46 tok/s with the counter flat.
The gate runs' 0 ms eviction figure holds **with the reservation in place**; without it a busy desktop can
silently land the box in the slow mode.

The pool is reserved, not used: `free(1)` counts its pages as "used" even with no engine running
(`MemAvailable` and `grep HugePages_ /proc/meminfo` show the truth). `notstrata ram status` explains it;
`notstrata ram free` releases the pool while the engine is stopped when you need the RAM for something
else, and `notstrata ram reserve` puts it back before the next serve. `notstrata doctor` reports the
reservation's state; `STRATA_NO_LARGEPAGES=1` returns the engine to THP pages.
