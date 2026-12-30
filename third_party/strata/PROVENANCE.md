# Where this folder comes from, and what was changed in it

| | |
|---|---|
| Project | [Strata](https://github.com/Niko1221/Strata), by Niko1221 and the Strata contributors |
| Commit | [`84b1e8307f5447a2f4a86113b9dedf1556db9506`](https://github.com/Niko1221/Strata/tree/84b1e8307f5447a2f4a86113b9dedf1556db9506), 7 December 2026 |
| Folder there | `engine/` |
| Licence | MIT, [LICENSE](LICENSE) |

Strata is much larger than this folder: it runs other models, on other cards and systems, and has its
own chat. Here are only the files that LLapis compiles or includes, whole and where Strata has them:
**361 unchanged, 10 changed, 3 added**, with Strata's licence and this page. The list of what is compiled
is in [cmake/strata.cmake](../../cmake/strata.cmake).

## Changed

| File | Lines | What for |
|---|---|---|
| `src/core/verify.cpp` | +272 -9 | the look-ahead run: its own buffers and graphs, on a stream of the lowest priority. The window leaves its state for it after each layer. The window's streams can have the highest priority |
| `include/strata/core/verify.hpp` | +61 | its interface |
| `src/prefill/prefill.cpp` | +70 -13 | reading a prompt layer by layer can take its experts from outside (`LmFeed`), and use buffers lent to it |
| `include/strata/prefill/prefill.hpp` | +34 | their interface |
| `src/core/native_dense.cpp`, `include/strata/core/native_dense.hpp` | +48 -6 | the projections share one block of VRAM. With one allocation each, rounded to 2 MiB by the driver, 0.56 GiB were lost. Strata has had this since 9 December, as an option (`STRATA_NATIVE_DENSE_ARENA`) |
| `src/core/mtp.cpp` | +8 -1 | the drafter's reduced output head frees the rest of its 8-bit buffer once it is converted to 4 bits |
| `src/kernels/cuda/verify_kernels.cu` | +50 -12 | the GPU can stop waiting for the CPU after a time limit, so that an engine whose CPU side has stopped exits instead of holding the card |
| `include/strata/kernels/verify_kernels.hpp` | +6 | its interface |
| `include/strata/artifact/gguf_reader.hpp` | +5 | a model file can be presented to Strata with other names, or without some of its tensors, so that the published file is used as it is, with no converted copy |

## Added

| File | What it is |
|---|---|
| `src/core/look.cu`, `include/strata/core/look_kernels.hpp` | the kernels of the look-ahead run |
| `include/strata/core/geometry_selected.hpp` | the shape of the model, which Strata's build generates: here Qwen4-35B-A3B |

## Checking it

In Git Bash, beside a copy of this repository:

```
git clone https://github.com/Niko1221/Strata
git -C Strata checkout 84b1e8307f5447a2f4a86113b9dedf1556db9506
diff -r --strip-trailing-cr Strata/engine third_party/strata | grep -v "^Only in Strata"
```

This prints the changes and the added files listed above, and nothing else.
