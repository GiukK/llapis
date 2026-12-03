# Performance

[← back to the README](../README.md)

On the reference machine, against llama.cpp **tuned for that same machine**, with the
same model file and the same drafter: **1.83× the generation speed with no VRAM limit
set, and 2.05× with the budget capped at 6000 MiB**. A conversation turn finishes in
3.9 s instead of 6.1.

| budget | system | config | VRAM MiB | chat tok/s | TTFT ms | turn s | long prompt, prefill tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| max | llama.cpp, tuned | `--n-cpu-moe 13 -ub 512`, KV f16 | 7707 | 61.1 | 1031 | 6.14 | 905 |
| max | llama.cpp, `--fit` | out of the box | 6613 | 52.5 | 1189 | 6.95 | 790 |
| max | **LLapis** | K 57 | 6986 | **111.9** | 1095 | **3.85** | **1620** |
| 6000 | llama.cpp, tuned | `--n-cpu-moe 19 -ub 512`, KV q8_0 | 5919 | 49.0 | 1251 | 7.35 | 690 |
| 6000 | **LLapis** | K 42 | 6057 | **100.5** | 1233 | **4.39** | **1634** |

**How this was measured.** RTX 4070 Laptop 8 GB, Ryzen 9 7845HX, 16 GB RAM, driver
592.00, fresh reboot with 78 MiB of VRAM held by other applications. llama.cpp build
12182 against LLapis 2026.11.07. `speed` mode, so both runtimes read the same
`UD-IQ2_M` file, and both run the same MTP drafter at depth 3. The workload is 6
conversations × 4 turns (code, prose and reasoning, 320 tokens each, temperature 0), 6
fixed 256-token coding prompts, and one 11 200-token prompt; every figure is the median
over an arm's turns, then over 2 repetitions, which agreed within 1–2%.

**llama.cpp was not left on its defaults.** For each budget it was swept over
`--n-cpu-moe` (keeping the smallest N whose VRAM really fits), batch size `-ub`
512/2048/4096 and KV cache f16/q8_0, and the best combination was kept. `--fit` is
listed separately as the arm you get without tuning.

**What these numbers do not claim:**

- **Time to first token is a tie**, about 1.0–1.25 s for both. Per turn LLapis
  re-reads more of the conversation than llama.cpp does; that is the part of the
  measurement where it has nothing to show.
- **If the whole model fits in your VRAM, this is the wrong tool** — see
  [Known limits](LIMITS.md). On an RTX 3090 with every
  expert resident, generation is on par with tuned llama.cpp and the prompt is read
  more slowly.
- **A second card, by someone else.** An external tester ran the same script on an
  RTX 3090 24 GB (Ryzen 7 5800X, 32 GB) with the budget capped to 6000 and 8000 MiB,
  and measured the same direction by a wider margin. llama.cpp was not tuned there with
  these settings, so the honest reading of that run is "at least 2×", not the larger
  ratio it printed.
- **Tuned llama.cpp is fragile on this box in a way LLapis is not.** `--n-cpu-moe 13`
  only fits on a freshly rebooted machine; one layer lower, WDDM starts spilling into
  shared memory and generation collapses to 15–23 tok/s. LLapis fits itself to the VRAM
  that is actually free, at every prompt.
