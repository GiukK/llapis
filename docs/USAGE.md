# Using LLapis

[← back to the README](../README.md)

In this file `llapis <verb>` is short for `.\llapis.cmd <verb>`, run from the LLapis folder.

## Setup

```powershell
.\llapis.cmd setup
```

Asks two things: `quality` or `speed`, and a VRAM budget. Writes one file,
`llapis-user.json`. That is the whole configuration. Then, if the files LLapis derives
from the models are not there yet, it builds them (see [Models](MODELS.md)): once, a few
minutes. Without a console to answer in
(a script, an agent), give the two answers as flags:
`.\llapis.cmd setup -Runtime quality -VramBudget 0` (`0` = Max, all free VRAM).

The VRAM budget is what LLapis itself may occupy, out of what is free when the
server starts: VRAM other applications hold is not charged to it.

`.\llapis.cmd`, not `llapis.ps1`, for every command in this file. The `.cmd` is
not decoration: a fresh Windows account runs PowerShell under the `Restricted`
policy, where invoking a `.ps1` directly fails with "running scripts is disabled
on this system" — and a `.ps1` extracted from a downloaded zip is blocked even
under `RemoteSigned`. The wrapper runs the same script with
`-ExecutionPolicy Bypass` for that one call, so installing LLapis never asks you
to change a system-wide setting.

## The commands

`llapis` is the only command. Eight verbs, and none of them takes a tuning knob.

| | |
|---|---|
| `llapis serve` | start the server + web UI on `http://127.0.0.1:8077` |
| `llapis chat` | terminal chat against that same server (starts it if needed) |
| `llapis setup` | choose the runtime (`quality` \| `speed`) and the VRAM budget; builds LLapis' own files from the models when they are missing |
| `llapis agents` | print the provider JSON for an agent harness |
| `llapis status` | what is the running server actually running? |
| `llapis reset` | clear the cached conversation on the server |
| `llapis stop` | shut the running server down |
| `llapis prepare` | rebuild by hand the files `setup` derives from the models (`--force`) |

`llapis help` prints the long version of this; `llapis` alone prints the short one.

Two things worth knowing:

- **You do not need `prepare` on a normal install**: `setup` runs it when the derived
  files are missing. `serve` never does.
- **`quality` and `speed` are not verbs.** They are the two runtimes, and
  `llapis setup` is where you pick one.

## The flags

Fourteen parameters, and that is deliberately all of them. Everything else the
runtime needs, it measures: the expert cache size is fitted to VRAM and re-fitted
at every context change, the context grows on demand, the prefill mode follows
from the drafter, the cache policy is the measured one.

| Flag | Default | What it does |
|---|---|---|
| `serve` \| `chat` \| `setup` \| `agents` \| `status` \| `reset` \| `stop` \| `help` | — | the verb (positional) |
| `-Host <addr>` | `127.0.0.1` | bind address. Anything else is LAN mode — read the warning below |
| `-Port <n>` | `8077` | HTTP port |
| `-Ctx <n>` | grows on demand | cap the context ceiling (model maximum 262144) |
| `-VramBudget <MiB>` | `0` | cap the VRAM LLapis occupies this session, out of what is free at start; 0 = all of it |
| `-Vision` | off | load the vision projector (needs `models/mmproj/`) |
| `-Open` | off | open the browser once the server is ready; without it, `serve` in a console asks `Open browser? [y/N]` |
| `-DryRun` | off | resolve everything, print the plan, start nothing |
| `-Trace` | off | raw runtime logs |
| `-Tools <list>` | **off** | let the *web UI* run tools on this machine — see below |
| `-McpProxy` | **off** | let the *web UI* reach MCP servers through this server — see below |
| `-NoVariableKv` | off | pin the context at `-Ctx` instead of growing it |
| `-NoLoaderCut` | off | load expert tensors the stock way instead of moert owning them |
| `-NoMtp` | off | decode without the MTP drafter (a measurement lever; see `llapis help`) |

Plus `-Verbose` and `-Debug` from PowerShell itself. `-Debug` is the useful one:
it shows the runtime's phases (pinning, prefill, cache refreshes) as they happen.

`-NoVariableKv` and `-NoLoaderCut` are escape hatches, not tuning. Both defaults were measured on one
GPU, so both need a way back to the conservative path that does not involve
editing the source:

- **`-NoVariableKv`** stops the context from growing. Normally LLapis boots small
  and rebuilds the KV cache larger on demand, re-fitting the expert cache to the
  measured free VRAM each time — which is what lets a short chat keep a big cache
  instead of paying up front for a context it never reaches. That rebuild is a
  live reallocation. If a session misbehaves around a context change, pin it.
- **`-NoLoaderCut`** goes back to letting llama.cpp own the expert tensors. The
  default has moert own the cold tier out of its own store, which is worth about
  584 MiB of VRAM but needs `models/cache/low.experts.index` — without that file
  the cut disables itself anyway, and says so.

## quality vs speed

Same runtime, same code path. The only difference is which file each precision
tier reads from.

**`quality`** — the base is a spliced non-expert-Q4 model, and hot experts are
promoted from the Q4_K_XL source. Hot experts are Q4 in VRAM over an IQ2 cold tier
in RAM: the experts you use most are at the higher precision. Needs
`models/high/`, so it costs an extra ~16 GB of disk.

**`speed`** — the base is the IQ2 file and promotions come from that same file, so
hot and cold hold identical bytes: the same weights, at the same precision, as stock IQ2.
Answers are not bit-identical from one run to the next — an expert is computed on the GPU
when it is cached and on the CPU when it is cold, which sums in a different order, and
which experts are cached depends on timing. The dual
machinery still runs, which is the point: it is what keeps the streamed prefill
instead of the token-by-token one, and that prefill is the whole speed edge.

Pick `speed` if you have not downloaded the Q4 file. Pick `quality` if you have.

## The web UI and the API

`llapis serve` gives you both on the same port:

- **UI**: <http://127.0.0.1:8077>
- **API**: `http://127.0.0.1:8077/v1` — OpenAI-compatible (`/v1/chat/completions`, `/v1/models`, streaming)

```powershell
curl.exe http://127.0.0.1:8077/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"llapis\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
```

## Agent harnesses and other clients

The model id is **`llapis`**. It is deliberately flat and constant: it does not
encode the runtime, the cache size or the context, so a harness configured once
never has to be reconfigured when any of those change.

Do not invent a model name. Either read it from `/v1/models`:

```powershell
curl.exe http://127.0.0.1:8077/v1/models
```

`curl.exe`, with the extension, in both examples above. Windows PowerShell aliases
the bare word `curl` to `Invoke-WebRequest`, which does not take `-H` or `-d` and
fails with a parameter-binding error that names neither the cause nor the fix.

or take the generated provider block:

```powershell
.\llapis.cmd agents
```

which emits, verbatim:

```json
{
  "providers": {
    "llapis": {
      "baseUrl": "http://127.0.0.1:8077/v1",
      "api": "openai-completions",
      "apiKey": "llapis-local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "supportsUsageInStreaming": false,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "llapis",
          "name": "LLapis - Gemma 4 26B-A4B (local)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 65536,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

The API key is a placeholder — the server does not check it, because it only
listens on loopback. Clients that insist on a key will accept this one.

A harness on the API brings its **own** tools and runs them in its **own**
process. It does not need `-Tools` and it does not need `-McpProxy`; those two
flags only ever grant capability to the browser UI.

## Where things live

```
models/high/      Q4_K_XL source        (you download; quality mode only)
models/low/       IQ2 base              (you download; required)
models/mtp/       MTP drafter           (you download; required)
models/mmproj/    vision projector      (you download; only for -Vision)
models/cache/     derived artifacts     (`setup` builds them and caches the models' sizes here)
logs/             one log per run       <timestamp>_<mode>.log
llapis-user.json  your setup choice     (regenerate with `llapis setup`)
bin/              server, DLLs, CUDA runtime   (the release zip)
build-cuda/       build tree                   (a source build)
third_party/llama llama.cpp, absorbed, LLapis changes applied (source only; see its PROVENANCE.md)
provenance/       how the web UI bundle was built — nothing applies or reads it (source only)
```

Everything is inside the LLapis folder. LLapis writes nothing to `%APPDATA%`, the
registry, or anywhere else on the system.

## Uninstall

There is no installer, so there is nothing to uninstall. Delete the folder.

To free space without losing the setup:

```powershell
.\llapis.cmd stop
Remove-Item -Recurse -Force .\models\cache\*      # derived artifacts, ~8 GB (speed) or ~19 GB (quality); `llapis setup` rebuilds them
Remove-Item -Recurse -Force .\build-cuda          # build tree (a source build only)
Remove-Item -Recurse -Force .\logs\*
```

`build-cuda/` comes back with a configure and a rebuild. Do not delete
`third_party/llama` — that is source, not a fetched artifact. The model files in
`models/high|low|mtp|mmproj` are yours; LLapis never deletes them.
