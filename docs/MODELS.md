# Models

[← back to the README](../README.md)

**LLapis does not distribute model weights and does not download them for you.**
The files below are published by third parties under their own terms. Verify
those terms at the source before you rely on them.

Everything comes from one repository:

> **`unsloth/gemma-4-26B-A4B-it-GGUF`**
> <https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF>
> Revision `c099eb48e663fd284577b04978a94ffccb261841`, licence Apache-2.0, not gated
> (checked 2026-08-06). Quantized from `google/gemma-4-26b-a4b-it`, also Apache-2.0.

Download by revision, not from the branch tip — a branch moves and these SHA-256
values are for this revision.

| Put it in | File | Size | SHA-256 |
|---|---|---|---|
| `models/low/` **(required)** | `gemma-4-26B-A4B-it-UD-IQ2_M.gguf` | 9.33 GiB | `3fe245f4436ab44c103291222e81c514e53ca382871b555df24fea11e36b3c3a` |
| `models/mtp/` **(required)** | `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` | 440 MiB | `6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b` |
| `models/high/` (quality mode only) | `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | 15.8 GiB | `ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c` |
| `models/mmproj/` (only for `-Vision`) | `mmproj-F16.gguf` | 1.11 GiB | `418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f` |

To download them, from the LLapis folder (`curl.exe` ships with Windows 10 and 11;
`-C -` resumes an interrupted download when you run the same line again):

```powershell
$hf = 'https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841'
curl.exe -L -C - -o models\low\gemma-4-26B-A4B-it-UD-IQ2_M.gguf      "$hf/gemma-4-26B-A4B-it-UD-IQ2_M.gguf"
curl.exe -L -C - -o models\mtp\mtp-gemma-4-26B-A4B-it-Q8_0.gguf      "$hf/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
# quality mode only:
curl.exe -L -C - -o models\high\gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf   "$hf/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
# -Vision only:
curl.exe -L -C - -o models\mmproj\mmproj-F16.gguf                    "$hf/mmproj-F16.gguf"
```

The drafter sits in the repository's `MTP/` subfolder, but it goes directly in `models\mtp\`,
not in `models\mtp\MTP\`: each folder is read one level deep.

**Other quants.** These files are the reference pair, and the only one measured. Any
other pair of the same model works the same way — one `.gguf` in `models/low/`, a
higher-precision one in `models/high/` (Q4 + Q8 on a 24 GB card, say): the launcher
reads the sizes it plans with from the files' own headers (`moert-server plan --terms`),
so nothing is tuned to these two.

Check a download before trusting it:

```powershell
Get-FileHash .\models\low\gemma-4-26B-A4B-it-UD-IQ2_M.gguf -Algorithm SHA256
```

A folder resolves whatever single `.gguf` it contains, so the filename does not
have to match — only the folder does. (The drafter head `prepare` writes next to the
drafter in `models/mtp/` is not counted.) Two or more `.gguf` in one folder without a
recognised name is reported rather than guessed at.

`models/cache/` holds artifacts LLapis derives from the files above. Deleting any
of them is safe — each one rebuilds itself:

| artifact | size | needed by | rebuilt by |
|---|---|---|---|
| `base_neq4.gguf` — experts from the IQ2 file, everything else from the Q4 one | 10.1 GiB | quality (**required**) | `prepare` |
| `low.experts.{index,pack}` — the IQ2 experts repacked into the runtime's own cold store, one dense run per layer and matrix so the runtime can map it read-only | 7.7 GiB | both (optional, see below) | `prepare` (a pack built before 2026-10-08 still works but is copied into RAM, and the startup says so: run `prepare` once and it rebuilds it) |
| `models/mtp/<drafter>.draft-head-r192.gguf` — the drafter with a two-stage vocabulary head (an approximate head from the basis shipped in `assets/mtp/`, then the exact logits of 2048 candidates): ~2.6 ms less per decode step, the text is unchanged (the target verifies every draft) | 492 MiB | both (optional: without it the plain drafter runs) | `prepare` (a few seconds; skipped with a message if your drafter is not the one in the table above) |

**`llapis setup` builds them**, the first time and whenever one is missing (after you add the
Q4 file for quality, say, or delete the cache): it says what it is about to write and how
large, checks the free disk, and refuses while a server is running, which holds the pack
open. `serve` never does this — it only tells you to run `setup`. It is a pure offline file
transform — no GPU, no model load, nothing downloaded — and its time is mostly disk: on the
reference laptop's SSD, 20-30 s for speed and about 45 s for quality (the base model is
spliced past the file cache: through it, the same 10 GB took over three minutes).

To rebuild them by hand:

```powershell
.\llapis.cmd prepare            # builds what is missing
.\llapis.cmd prepare --force    # rebuilds everything
```

(It runs `moert-server.exe prepare`, from `bin\` in the release zip or `build-cuda\Release\`
in a source build.)

Quality mode cannot start without `base_neq4.gguf`: that splice *is* the quality
runtime's base model. Speed mode does not use it at all.

The expert store is optional in both modes. With it, the runtime owns its cold
tier and the loader cut saves ~584 MiB of VRAM; without it, you get a yellow
warning at startup and the older borrowed path, which works but costs that VRAM
back. A speed-only install (nothing in `models/high`) gets the store alone:
`prepare` says it skipped `base_neq4.gguf` and builds that too once the Q4 file
is in `models/high`. Rebuilt files are written under temporary names and renamed
over the old ones, so a hard-linked model store is never rewritten in place;
stop the server first (`llapis stop`), it holds the pack open.

Nothing is remembered between sessions. Only a fraction of the experts fit in
VRAM, and which fraction is right depends on what you ask: every session starts
with an empty expert cache and fills it from the first prompt; by the end of that
prompt the cache is full, so the first answer runs at about the speed of the rest.
