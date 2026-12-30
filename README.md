# LLapis

![LLapis: speculative caching for Qwen4-35B-A3B](docs/banner.png)

LLapis is, before anything, an experiment to try and build an inference engine around the concept of "speculative caching" in the context of MoE LLMs.
That is, speculating on which experts the model will choose in the future and prefetching and unloading them accordingly.

This is done in two ways in LLapis:

1. A look-ahead run uses only the experts at quick disposal (those already in VRAM) at layer X to estimate which experts will be used by the model in layer X+1, X+2 ... X+Y.
    This is currently done by actually computing each layer, seeing which of the experts the model chooses and counting as 0 the contribution of those which are not available.

2. An eviction net trained on the routing choices of the specific LLM estimates which experts are turning cold and can therefore be evicted from RAM.

Together, they are used by a single orchestrator to manage the cache efficiently and prefetch the experts that are likely to be chosen next.

Although the combination of both has surprisingly good performance, there is great room for improvement.
[Open an issue](../../issues) if you have any idea you want to discuss regarding better engine architecture or ML for improving speculative caching.
Contributions are welcome and will be credited in any research that will come out of this project.

Thank you for your time.
GiuK

## Product

LLapis is a single program: a chat in your browser, and an OpenAI-compatible API for agents and
other software. Everything stays on your PC. It is built on
[Strata](https://github.com/Niko1221/Strata), whose kernels compute the model; LLapis decides which
parts of the model are in memory, and when ([credits](#credits)).

## Quick start

You need Windows 10 or 11, 16 GB of RAM, a processor with AVX2 and at least six cores, an NVIDIA
card (RTX 20 series or later) with 8 GB and driver 580 or later, and an NVMe drive inside the PC.

1. **Download LLapis** from the [latest release](../../releases/latest) and unpack it anywhere.
   There is nothing to install.
2. **Download the model**, the two files in the
   [Q8_0 folder of unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0)
   (60 GB), and put them in the [`models`](models) folder. If you already have them, leave them where
   they are and choose their folder in the page.
3. **Double-click `llapis.exe`.** Your browser opens, shows the model it found or asks where it is,
   and suggests how much memory to use. After the first time it goes straight to the chat.

The program is not signed, so Windows may warn you: choose "More info", then "Run anyway".

[Using LLapis](docs/USING.md) covers memory, agents, settings, and how to save 10 GB of the download.

## How it works

[How it works](docs/HOW-IT-WORKS.md) explains it with diagrams.

## Building and contributing

LLapis builds with Visual Studio 2022, the CUDA Toolkit 13, CMake and Ninja: see
[Building](docs/BUILDING.md). Our code is in [`src`](src), with one file per subject, and
[CONTRIBUTING.md](CONTRIBUTING.md) has a map of it.

The most useful contribution is to report how it runs on your setup.

I am actively looking for improvements on the engine's architecture and on ML techniques to optimize the speculative caching process.

## Credits

- **[Strata](https://github.com/Niko1221/Strata)**, by Niko1221 and the Strata contributors, does all
  the computing: the GPU and CPU kernels, the drafter, the reading of prompts. The files we use are
  in [`third_party/strata`](third_party/strata/PROVENANCE.md), with every change listed.
  This project would not be possible without it.
- **[llama.cpp and GGML](https://github.com/ggml-org/llama.cpp)**, by Georgi Gerganov and the ggml
  authors, gave the file format and its arithmetic, the chat template engine, and the
  [page of the chat](ui/PROVENANCE.md).
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** is the work of the Qwen team, and
  [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) made the files of it that LLapis reads.
- **The ideas came from others first.**
  - Predicting experts in order to load them early: [Pre-gated MoE](https://arxiv.org/abs/2308.12066)
    and [Fate](https://arxiv.org/abs/2502.12224).
  - Running the model ahead to see which experts it will pick:
    [OD-MoE](https://arxiv.org/abs/2512.03927), with a compressed copy of the model, and
    [CCAMoE](https://arxiv.org/abs/2611.28550), with only the experts already on the card.
  - Learning what to evict from the best possible choice:
    [LRB](https://www.usenix.org/conference/nsdi20/presentation/song) and
    [Parrot](https://arxiv.org/abs/2006.16239) in other caches,
    [FlashMoE](https://arxiv.org/abs/2601.17063) and [CECAR](https://arxiv.org/abs/2611.20119) with
    experts.

This project is written and maintained with the assistance of LLMs.

## Licence

[MIT](LICENSE), like [Strata](third_party/strata/LICENSE).
[THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) lists everything else that is included. The model
is not part of this repository: its licence is Apache 2.0.
