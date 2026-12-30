# Using LLapis

Double-click `llapis.exe`. The browser opens at `http://127.0.0.1:8077`, which only this PC can
reach. The first time, the page tells you if something on the PC is in the way, and asks where the
model is and how much memory LLapis may use. After that it loads the model, in about ten seconds, and
goes to the chat.

LLapis runs in its terminal window: close it, or press Ctrl+C, to quit. Conversations are stored in
the browser; Settings, Import/Export saves them to a file.

Everything can also be set from a terminal, for that run only:

```
llapis -m D:\models --ram 8 --vram 6.5 -c 65536
```

`llapis --help` lists the options. With `--no-browser` LLapis opens nothing and asks nothing: if
something is missing it exits and says why.

## The model

LLapis runs one model, Qwen4-35B-A3B in Q8_0, as published by
[unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0):

- `Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`, 38.2 GB, the model itself;
- `Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, 21.8 GB, a table of word sequences.

Put them in the `models` folder of LLapis, where the page finds them, or leave them where they are
and choose their folder in the page, at the first start or later in Settings, Engine; subfolders are
searched too. LLapis looks nowhere else. The files are only read. LLapis writes nothing next to
them, and downloads nothing.

**To save 10 GB**, replace the second file with the one from the 4-bit version,
`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11.5 GB). It is the same table in 4 bits, and we
found no difference in the answers.

The model is read from the drive all the time, so the drive must be an NVMe one inside the PC.

## Memory

You decide how much RAM and VRAM LLapis takes. The sizes cover everything it uses, and it never
changes them by itself: if the PC cannot provide them, it stops and tells you how much is free.

- The minimum is about 3.3 GiB of RAM and 4.5 GiB of VRAM (4.9 with a context of 65,536 tokens).
- More memory means more speed. Below 5.5 GiB of VRAM, long prompts are read slowly.
- Above about 7 GiB of VRAM on an 8 GB card, another program that needs the card can push part of
  LLapis into RAM, and it may stay slow until you restart it.

A long context costs almost nothing until you use it: its memory is taken from the experts only as
the conversation grows.

You set both sizes in the page: at the first start, and later with the button Memory at the top of
the chat, or in Settings, Engine. The engine restarts in about ten seconds; if it cannot start with
the new sizes, it goes back to the old ones and says why. If the memory is not free when LLapis
starts, the page says how much is, and you can use that much just this once, or choose other sizes.

## Agents and other programs

Programs that use the OpenAI API can connect to `http://127.0.0.1:8077/v1`, with any key and any
model name. Function calls are supported. For [Pi](https://pi.dev), Settings, Agents shows the
configuration to copy into `~/.pi/agent/models.json`. Agents work best with a context of 65,536
tokens. All the endpoints are listed in [`src/server.hpp`](../src/server.hpp).

What is not supported is refused with an explanation: images (the model can read them, LLapis
cannot), `response_format` for JSON, `grammar`, `n` above 1 and `logprobs`. A `tool_choice` that
forces a call is treated as `auto`.

LLapis answers one request at a time, and the others wait in order. It remembers only the last
conversation: if two take turns, each is read again from the start.

## Settings and files

| In `%LOCALAPPDATA%\llapis` | |
|---|---|
| `settings.json` | the settings, kept when you install a new version. [`src/settings.hpp`](../src/settings.hpp) describes them all |
| `cache` | 0.6 GB made from the model at the first start. If you delete it, it is made again |
| `engine.log` | the engine's messages, useful when something goes wrong. It never contains your conversations |

To remove LLapis, delete its folder and this one. **If the model is in the `models` folder of
LLapis, move it out first**, also when you replace LLapis with a new version.

`llapis engine --config settings.json` runs the engine alone, with requests on stdin and answers on
stdout. [`src/engine.hpp`](../src/engine.hpp) describes the protocol, which extends Strata's.
