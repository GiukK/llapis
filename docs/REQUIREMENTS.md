# Requirements

[← back to the README](../README.md)

Verified on the reference machine. Anything materially different is untested, not
unsupported — but you are the first to try it. This is all the release zip needs;
[building from source](BUILD.md) needs more, listed there.

| | Reference machine | Notes |
|---|---|---|
| OS | Windows 11, Windows PowerShell 5.1 | PowerShell 7 also works |
| GPU | NVIDIA RTX 4070 Laptop, 8 GB | **compute capability 7.5 or newer** — see below |
| Driver | 592.00 | one that supports CUDA 13: the R580 family or newer |
| RAM | 16 GB (15.2 GiB usable) | this is the binding constraint, see below |
| Disk | ~20 GB for `speed`, ~47 GB for `quality` | see the breakdown below |

**On RAM.** The IQ2 cold tier is a ~9.3 GiB file and the runtime keeps the routed
working set resident in RAM. On a 16 GB machine that fits with the arena partly
paged — which is by design and measured, not an accident — but 16 GB is the floor,
not a comfortable margin. Close what you can before a long session. The server
refuses to load (with a message saying why) on a machine with less installed RAM
than the expert pack plus 4 GiB, or when RAM plus page file cannot hold what it
would commit; free RAM at launch is not the test, because Windows makes room by
paging other applications out. `LLAPIS_PREFLIGHT_RAM=0` skips the check.

**On which GPUs work.** CUDA 13 dropped Maxwell, Pascal and Volta, so the pinned
toolkit cannot generate code for anything below compute capability **7.5**
(Turing, the RTX 20 series). A GTX 10-series card cannot run LLapis: the release has
no code for it and the toolkit cannot build any — the toolkit's limit, not LLapis's. Check yours
first, before downloading anything:

```powershell
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

**On VRAM.** 8 GB is what the expert-cache sizing was designed and measured
against. More VRAM means more resident experts and a higher hit rate; the runtime
fits itself to whatever it measures at runtime, so there is nothing to configure.
The smallest launch — non-expert weights, drafter, KV at the minimum context and a
minimal expert cache — is computed from the models you installed (`llapis setup`
shows it: ~5.1 GB for `quality` and ~4.1 GB for `speed` with the files below). Any
VRAM limit is accepted: under that floor LLapis starts at the floor anyway, over your
limit, and says so; it refuses only a card that cannot hold the floor at all. Below
8 GB the cache shrinks and the cold path dominates — but VRAM is not what stops a
small machine. RAM is: see above.

**On disk.** The model files you download are 10.5 GB for `speed` (IQ2 + drafter) or 27.5 GB
for `quality` (those plus the Q4 source); the vision projector adds 1.2 GB. On top of that,
`prepare` derives 8.8 GB of artifacts for `speed` or 19.6 GB for `quality` (see the table in
[Models](MODELS.md)). Add the program — about 45 MB extracted from a 33 MB zip; a source build's tree and
repository are about 1 GB — and you get the figures above. All sizes here are measured, in GB of 10⁹ bytes.

**Install path.** Any folder works for the release zip, including one with spaces in
its name: every command in this file was run from one. A source build has one limit,
under [Build from source](BUILD.md).

## Which GPUs

The release is compiled for every consumer generation CUDA 13 supports, and
`build-check` (and the server, at launch) tells you whether your card is covered:

| GPU | Code in the release | Tested |
|---|---|---|
| RTX 40 series (Ada, sm_89) | machine code | **yes** — the reference machine, RTX 4070 Laptop 8 GB |
| RTX 30 series (Ampere, sm_86) | machine code | **yes** — RTX 3090 24 GB, by an external tester |
| RTX 20 / GTX 16 series (Turing, sm_75) | machine code | not yet |
| RTX 50 series (Blackwell, sm_120) | machine code | not yet |
| a later NVIDIA GPU | none yet: it needs a new release (or a source build) | — |
| GTX 10 series and older | none: CUDA 13 does not support them | — |

"Not yet" means compiled for and expected to work, but not run by us. If you run it
on one of those, the most useful report you can send is an issue saying whether it
worked, with the output of `.\build-check.cmd` attached.
