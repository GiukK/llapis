# LLapis

Run **Gemma 4 26B-A4B** on a laptop with an 8 GB GPU and 16 GB of RAM, about twice as fast
as a tuned llama.cpp on the same machine.

Gemma 4 26B-A4B is a mixture-of-experts model: every token uses only a few of its experts.
LLapis keeps the experts your conversation actually uses in VRAM and computes the rest on
the CPU from system RAM, re-fitting that split to the VRAM you really have at every prompt.
It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp), serves an
OpenAI-compatible API and a browser UI on `127.0.0.1`, and sends nothing off the machine.

Windows 10/11 and NVIDIA only (RTX 20 series or newer).

## Quick start

You need Windows 10/11, an NVIDIA RTX 20-series card or newer with a current driver, and
16 GB of RAM. Nothing else to install: no compiler, no CUDA Toolkit, no Git.

**1. Get LLapis.** Download `llapis-<version>-win-x64.zip` from the
[Releases](https://github.com/GiukK/llapis/releases) page and extract it, for example to
`C:\llapis`. Then, in PowerShell:

```powershell
cd C:\llapis
.\build-check.cmd          # checks the GPU, the driver, RAM and disk
```

Windows may warn that it "protected your PC" the first time: the binaries are not
code-signed. **More info → Run anyway** lets them run.

**2. Download the model** (about 10 GB; the Q4 file for `quality` mode adds 16 GB). From the
LLapis folder:

```powershell
$hf = 'https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841'
curl.exe -L -C - -o models\low\gemma-4-26B-A4B-it-UD-IQ2_M.gguf      "$hf/gemma-4-26B-A4B-it-UD-IQ2_M.gguf"
curl.exe -L -C - -o models\mtp\mtp-gemma-4-26B-A4B-it-Q8_0.gguf      "$hf/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
# optional, for quality mode:
curl.exe -L -C - -o models\high\gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf   "$hf/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
```

An interrupted download resumes when you run the same line again. The checksums, the
vision projector and the licence of the files are in [docs/MODELS.md](docs/MODELS.md).

**3. Set it up and start it.**

```powershell
.\llapis.cmd setup         # two questions; then it builds its own files from the model, once (~1 min)
.\llapis.cmd serve -Open   # the web UI opens at http://127.0.0.1:8077
```

## Everyday use

| | |
|---|---|
| `llapis serve` | start the server and the web UI on `http://127.0.0.1:8077` |
| `llapis chat` | chat in the terminal (starts the server, or uses the running one) |
| `llapis setup` | choose `quality` or `speed` and how much VRAM LLapis may use |
| `llapis status` | what the running server is doing: expert cache, VRAM, speed |
| `llapis stop` | stop the server |
| `llapis agents` | print the provider settings for an agent harness |

`llapis` is short for `.\llapis.cmd`, run from the LLapis folder. `llapis help` lists
everything else.

**`speed` or `quality`?** `speed` runs the IQ2 model you downloaded first. `quality` also
needs the Q4 file, and keeps the experts in VRAM at Q4 precision: better answers, somewhat
slower. `llapis setup` lets you switch at any time.

**The API** is OpenAI-compatible at `http://127.0.0.1:8077/v1`, model id `llapis`. Settings for
agent harnesses and other clients: [docs/USAGE.md](docs/USAGE.md#agent-harnesses-and-other-clients).

## Performance

On an RTX 4070 Laptop (8 GB) with 16 GB of RAM, against llama.cpp **tuned for that same
machine**, same model file, same speculative drafter:

| VRAM | llama.cpp, tuned | LLapis | |
|---|---:|---:|---|
| all of it | 61.1 tok/s | **111.9 tok/s** | 1.83× |
| capped at 6000 MiB | 49.0 tok/s | **100.5 tok/s** | 2.05× |

Time to first token is a tie, about 1 s for both. How it was measured, and what it does not
claim: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Known limits

- **Windows and NVIDIA only**, one model family (Gemma 4 26B-A4B), one conversation at a time.
- **16 GB of RAM is the floor.** While it runs, LLapis keeps about 8 GB of the model in RAM,
  and other applications get paged out. If Windows has been up for days, restart it first.
- **If the whole model fits in your VRAM** (a 24 GB card), LLapis is not faster than
  llama.cpp: it saves you VRAM instead.
- **Images** (`-Vision`) take 5 to 25 seconds each.
- **No password, no TLS.** It is meant for `127.0.0.1` only.

All of them, with the numbers: [docs/LIMITS.md](docs/LIMITS.md).

## Documentation

| | |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | setup, commands and flags, `quality` vs `speed`, API and agents, where files live, uninstall |
| [docs/MODELS.md](docs/MODELS.md) | the model files, checksums, other quantizations, what `setup` builds from them |
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | which GPUs, RAM, VRAM and disk |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | the measurement against llama.cpp |
| [docs/SECURITY.md](docs/SECURITY.md) | network, tools, MCP: what LLapis can reach, and how to change it |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | error messages and what to do |
| [docs/LIMITS.md](docs/LIMITS.md) | known limits of this release |
| [docs/BUILD.md](docs/BUILD.md) | building from source (not needed to use LLapis) |

## Licence

LLapis is MIT ([LICENSE](LICENSE)). llama.cpp, in `third_party/llama`, keeps its own MIT
licence, and the libraries it vendors keep theirs: [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)
lists every component. What LLapis changed inside llama.cpp is listed in
[third_party/llama/PROVENANCE.md](third_party/llama/PROVENANCE.md).

The release zip also carries the NVIDIA CUDA runtime (`cudart64_13`, under the
[NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/)) and the Microsoft Visual C++
runtime (under the Visual Studio redistribution terms); they are not covered by the MIT
licence. Model weights are not part of this repository and are not distributed by it.
