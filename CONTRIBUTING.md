# Contributing

**The most useful thing you can do is report how LLapis runs on your PC.** Open an issue with your
processor, card and drive, the RAM and VRAM you gave it, and the speed shown in the chat. Reports from
RTX 20, 30 and 50 cards and from Intel processors are especially welcome, because they have been
tried little or not at all.

If something goes wrong, add the last lines of `%LOCALAPPDATA%\llapis\engine.log`. It never contains
your conversations.

## Changing the code

- Start from [How it works](docs/HOW-IT-WORKS.md). Every header in `src` opens with what its part does.
- Our code is in `src`. Files in `third_party` stay as their authors wrote them, so problems there are
  best reported to them. If a change is unavoidable, list it in that folder's `PROVENANCE.md`.
- Run the [tests](docs/BUILDING.md#tests). If you change the engine, also run `model_test`, once with
  `"check": true` in the settings: every expert that moves is then compared with the model file.
- If you make something faster, show it: the PC, the memory sizes, the prompts, and at least two
  alternating runs of each version. Two runs of the same program can differ by a few per cent.
- If you change what the model writes (the arithmetic, or which experts are computed), measure the
  quality of the answers too, not only the speed.
- Keep pull requests small, one topic each. Code is formatted with `.clang-format`.

## A map of `src`

One file per subject, with its header beside it. Each file uses the ones below it in this list, and
rarely one above.

| | |
|---|---|
| `llapis.cpp` | the program: its options, and starting the engine |
| `server`, `chat`, `text` | the HTTP endpoints and the first start; the answers and their queue; words to tokens and back |
| `engine` | the engine: a request in, tokens out |
| `process` | the engine as a separate process: the lines exchanged with it, and the guard that restarts it |
| `context` | the VRAM that a conversation takes from the experts as it grows, and gives back |
| `prompt`, `window` | reading a prompt in one pass; writing the answer, a few tokens at a time |
| `lookahead` | which experts the next layers will need |
| `ssd` | reading experts from the drive |
| `evict`, `evict_gpu` | which expert leaves the RAM |
| `forecast` | what the look-ahead predicted, for the parts that use it |
| `experts` | how much memory the experts get, and moving them between RAM and VRAM |
| `residency` | where every expert is |
| `pc`, `settings` | what this PC has and whether it can run the model; the settings file and the suggested sizes |
| `system` | threads, cores, and exiting on an error |
| `models/qwen4` | what is specific to Qwen4: names and sizes (`qwen4.hpp`), loading (`model`), preparing its files (`prepare`), the state of a conversation (`session`), its format for thoughts and calls (`answer`) |

## Supporting another model

LLapis runs one model today, and has no general interface for others: one designed from a single
example would be wrong. There is a boundary, though. Everything specific to Qwen4 is in
`src/models/qwen4`, in the namespace `qwen4`, so searching for `qwen4::` in the rest of `src` shows what
another model would have to provide. Four more things depend on the model:

- Strata's kernels are compiled for one shape
  (`third_party/strata/include/strata/core/geometry_selected.hpp`);
- every slot for an expert has the same size (`Residency`), so a model whose layers have experts of
  different sizes needs more than one kind of slot;
- the eviction net (`data/evnet.bin`) and the usage counts (`data/expert_profile.bin`) were made for
  this model;
- the tokenizer (`Tokenizer`) and the levels of thinking (`PromptMaker`) are Qwen's.

If you want to add a model, open an issue first, saying which one and which of these it changes.

I am currently working on Mistral 5 Nano.
Collecting routing data, training the eviction net and optimizing the engine can take time.
The eviction nets are specific to the model and, to a lesser extent, to the quantization.
The current one, for Qwen4-35B-A3B, is trained on Q8_0's routing choices.

## Supporting another system or card

Windows is used mainly for unbuffered reads (`ssd`), locked memory (`experts`), threads (`system`),
processes and pipes (`process`), and for inspecting the PC (`pc`). CUDA is used by Strata's kernels, and
by every file that includes `cuda_runtime.h`.