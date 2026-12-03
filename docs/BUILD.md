# Build from source

[← back to the README](../README.md)

For development, or to run binaries you compiled yourself. Everyone else: the release zip
(see [Quick start](../README.md#quick-start)) is the same program, already built. Building needs the CUDA Toolkit, Visual Studio 2022
and CMake (listed below); `.\build-check.cmd -Build` checks for them
and does the steps below in one go.

## What it needs

| | Reference machine | Notes |
|---|---|---|
| CUDA | Toolkit 13.3 (`nvcc` 13.3.33) | `CUDA_PATH` must be set. Install it **after** Visual Studio, so that it adds its Visual Studio integration; in a custom install, untick the driver if you want to keep yours |
| Compiler | Visual Studio 2022 (v17), C++ toolset | the Build Tools with "Desktop development with C++" are enough |
| CMake | 3.24+ | Visual Studio 2022's bundled CMake qualifies |
| Git | Git for Windows | to clone this repository |
| Node / npm | **not required** | the web UI is prebuilt, in `third_party/llama/tools/ui/dist` |

## 1. Clone

```powershell
git clone https://github.com/GiukK/llapis
```

**Folder depth.** Keep the checkout path within about 110 characters, as `C:\llapis`
or `%USERPROFILE%\llapis` easily are; `build-check` warns above that. From about 115
characters the build fails, because the CUDA and MSVC compilers do not support
long paths: enabling Windows long paths does not help.

## 2. Configure

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON
```

The GPU's architecture is detected (see below); pass
`-DCMAKE_CUDA_ARCHITECTURES` only to build for a different card than this machine's.

Not sure the machine has everything? Run `.\build-check.cmd` first: it checks the GPU
and its driver, the CUDA toolkit, Visual Studio's C++ tools and CUDA integration,
CMake, the CPU, RAM, disk and the folder depth, and says what is missing and where to get
it. `.\build-check.cmd -Build` then configures, builds and runs the tests, and checks
that the CUDA code was compiled for this GPU; once the models are in place and
`llapis setup` has run, `.\build-check.cmd -Smoke` starts the server and asks it one
question.

If CMake cannot find the CUDA toolkit, add
`-DCUDAToolkit_ROOT="$env:CUDA_PATH"` — with **forward slashes**: backslashes in a
`-D` value are escape sequences to CMake, and `...\v13.3` in particular is not a
valid one.

There is no fetch step and no patch step. llama.cpp is already here, in
`third_party/llama`, with the LLapis changes applied as ordinary source — see
[`third_party/llama/PROVENANCE.md`](../third_party/llama/PROVENANCE.md) for the
upstream commit it came from and the list of what we changed.

**The architecture of your card is detected.** Without `-DCMAKE_CUDA_ARCHITECTURES`
the build compiles for the GPU in the machine it runs on (CMake's `native`), whatever
its generation, the CUDA kernels of the runtime and of llama.cpp alike. Pass the
architecture only to build here for a *different* machine's GPU — the number is its
compute capability without the dot:

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
```

75 = Turing (RTX 20), 86 = Ampere (RTX 30), 89 = Ada (RTX 40), 120 = Blackwell
(RTX 50). Getting the number wrong does not fail the build; it produces a binary
that refuses to run on your device. A build meant to run on other machines also wants
`-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`: the CPU code is
otherwise compiled for the build machine's processor, and one with AVX-512 makes a
binary that crashes on a CPU without it.

**When you pass an architecture, the `-real` suffix is deliberate.** Without it, nvcc embeds PTX alongside the
machine code — an intermediate form kept so that a *future* GPU, one whose
machine code is not in the binary, can JIT-compile the kernels at load time. You
are compiling for the card in front of you, so that never happens here, and it is
not free: measured, the PTX is **34.7% of `ggml-cuda.dll`** — 29.2 MB down to
19.1 MB — for **no change in build time** (4.2 → 4.1 min, within noise) and **no
change in output** (the golden transcript reproduces character for character).

Drop the suffix if you intend to build here and run the binaries on a machine
with a different GPU without rebuilding. That is the only thing it buys.

## 3. Build — offline, no npm, no node

```powershell
cmake --build build-cuda --config Release
```

If that says `cmake` is not recognised, you are not missing anything: Visual
Studio installs its own CMake with "Desktop development with C++" and does not
put it on the PATH. Look under
`C:\Program Files\Microsoft Visual Studio\2022\<edition>\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin`,
or run from "x64 Native Tools Command Prompt for VS 2022".

No `--target`: the build produces `moert-server.exe` and the unit tests (14, run
with `ctest -C Release` from `build-cuda`) together, and restricting it to one target
has been observed not to rebuild the backend DLLs after their sources changed. The
DLLs the server needs (llama.cpp's and the CUDA runtime's) are copied next to
`build-cuda\Release\moert-server.exe` at the end of the build, so it runs on its own.

Nothing in this step reaches the network. The web UI is not compiled: it is a
prebuilt bundle in `third_party/llama/tools/ui/dist`, which upstream's
`ui-assets.cmake` takes with priority over its npm and Hugging Face download
paths, so those paths are unreachable rather than merely switched off. Because
the UI source is never compiled here, the diff that produced the bundle is kept
separately in `provenance/`, which no script applies. See
[`provenance/README.md`](../provenance/README.md).

## 4. Models and setup

The same as for the release: [Models](MODELS.md), then [Setup](USAGE.md#setup). Every command in
this file works from the repository folder; the server is `build-cuda\Release\moert-server.exe`
where the release has `bin\moert-server.exe`.
