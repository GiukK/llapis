# How it works

What the engine does, step by step, and why. The names in parentheses are the files in `src` where each
part lives; every header opens with the details.

## The problem

Qwen4-35B-A3B is a *mixture of experts*. It has 40 layers, each with 256 small networks, the experts,
and a *router* that picks 8 of them for every token. In 8 bits an expert takes 3.3 MB, and all 10,240
take 34 GB: nearly the whole model. The rest, which every token goes through, fits on an 8 GB card.

So a token needs only 320 experts, but which ones is known one layer at a time, as each router speaks.
On a PC with 16 GB of RAM most of them are on the drive. A fast NVMe drive reads one in about a
millisecond, so a token that waited for all 320 would take a third of a second. The whole engine is
about not waiting: having the right experts in memory already, and reading the missing ones before they
are needed.

```mermaid
flowchart LR
  D[("Drive<br/>all 10,240 experts")] -- "read" --> R["RAM<br/>computed by the CPU"]
  R -- "used often: swap" --> V["VRAM<br/>computed by the GPU"]
  V -- "used less" --> R
  R -- "least likely to be used again" --> X(["dropped: still on the drive"])
```

## Writing: one window at a time

The model writes in *windows*. A small drafter, which is part of the model file, guesses the next one or
two tokens. The model then computes the last token and the guesses together, and keeps the guesses that
match what it would have written. A wrong guess costs time but never changes the text. The windows and
the kernels that compute them are Strata's.

The GPU runs a window as a single graph, which pauses at each layer once the router has picked its
experts. Four things then happen (`window.hpp`):

1. **Locate.** Is each expert in VRAM, in RAM, on its way from the drive, or only on the drive?
2. **Read.** The ones on the drive are requested at once, straight into their place in RAM.
3. **Compute.** The GPU computes the experts in VRAM. Meanwhile the CPU computes those in RAM, then the
   others as they arrive. None is sent to the GPU at this point: the copy would take longer than
   computing it where it is.
4. **Look ahead** to the next layers, as described below.

## RAM and VRAM share the experts

An expert is in VRAM or in RAM, not in both (`experts.hpp`): with so little memory, a duplicate would
waste a place. The only exception is a few short-lived copies, described below. When an expert in RAM is
used more often than one of the same layer in VRAM, the two swap. The copies run while the CPU is
waiting for the drive, so that they do not compete with it for the RAM's bandwidth.

You decide the sizes. `ram_gib` and `vram_gib` are everything the engine occupies, and it never changes
them by itself.

## The context grows when needed

A conversation needs VRAM too: the attention layers keep something for every token read or written. For
32,768 tokens this takes the place of 110 experts, for 131,072 tokens of 440, and most conversations are
much shorter. So this memory is given out 4,096 tokens at a time (`context.hpp`). When a conversation
needs more, the 14 least used experts in VRAM make room for it. When a shorter conversation begins, the
experts get the space back.

Only the physical memory changes hands, while its addresses on the card stay the same, so the graph of
the window does not have to be rebuilt. It takes a few milliseconds. A long context therefore slows down
only the conversations that use it.

## Looking ahead

How can an expert be read before the router picks it, if each layer needs the result of the previous
one? By asking the model itself for a rough answer.

While a window computes one layer, a second run of the same model starts from the latest state and goes
through the next three layers, *with only the experts that are in VRAM* (`lookahead.hpp`). Whatever the
others would have added counts as zero, so it never waits for the CPU or the drive. The result is not
exact, but it is close enough for the routers to show which experts they would pick, and by what margin.
A table, updated while the engine runs, turns the margin into a probability.

The experts in VRAM are few, but they are the ones picked most often: about half of all the picks. That
is what makes it work. In our simulations a look-ahead with them named 69% of the missing experts three
layers ahead, with one wrong name in five; without any expert it named 34%.

```mermaid
sequenceDiagram
  participant G as Window (GPU)
  participant L as Look-ahead (GPU)
  participant S as Scheduler
  participant D as Drive
  G->>G: layer 10, with its experts
  G->>L: the state after layer 9
  L->>L: layers 10, 11, 12, with the experts in VRAM only
  L->>S: layer 12 will probably want expert 87
  S->>D: read it now
  G->>G: layer 11
  D-->>S: it has arrived
  G->>S: layer 12 wants expert 87
  Note over S: it is in RAM: nobody waits
```

This does not guess future *words*. The token is already known; what is predicted is only its path
through the remaining layers. Three layers are enough: we measured longer look-aheads, and they gain
nothing, because the drive is busy with closer reads.

An expert is read early only if its probability is at least 0.7, and higher than that of the expert it
would replace (`window.hpp`, `ssd.hpp`). A wrong prediction costs a read, but cannot change the text.

The predictions have a second use. While the CPU waits for the drive, the bus to the GPU is free, so
predicted experts that are already in RAM are copied to 16 spare places in VRAM. The GPU computes them
instead of the CPU, and the copies are then dropped.

## Choosing what leaves the RAM

Every read needs a place, so another expert has to go. The usual rule, dropping the one unused for
longest, works badly here, because experts come back after irregular pauses. The perfect rule would
know the future.

The **eviction net** estimates it (`evict.hpp`). For each of the 10,240 experts, it gives the probability
of being used within the next 32 tokens, from two things:

- **what the model is working on:** the input of eight of its routers for the last token;
- **the history of the expert:** how long ago it was used, the pauses before that, and how often it was
  used lately and in this conversation.

It learned from recordings of the model answering about a thousand prompts (code, reasoning, prose, work
with tools), three quarters in English and the rest in Italian. In other languages it may choose worse,
which costs speed but never changes the text. It takes about 45 MB of VRAM and runs on the GPU once per
window.

How good is it? This was measured on recorded answers to 90 prompts kept out of its training, without
the look-ahead. There was room for 3,200 experts, about as many as the recommended sizes hold on a PC
with 16 GB of RAM and 8 GB of VRAM:

| Which expert leaves | Experts read from the drive, per window |
|---|---:|
| the one unused for longest (LRU) | 72 |
| **the one chosen by the eviction net** | **57** |
| the perfect choice, knowing the future (Belady) | 32 |

An expert that the look-ahead expects in a later layer is kept as well.

## Reading a prompt

A long prompt is not read window by window. All its tokens go through the model together, one layer at a
time, so each expert is read at most once for all of them (`prompt.hpp`). This is Strata's
method. What LLapis adds is the choice of what stays in memory afterwards: the experts that the prompt
used most, with its last part counting most. The answer then starts with its own experts at hand.

## Keeping the conversation

A chat program sends the whole conversation with every message. The engine keeps its state and reads
only what is new (`models/qwen4/session.hpp`). If the program sends the last answer back in another
form, for example without the thoughts, that exchange is read again. You can stop an answer at any time
without losing it. If the engine fails, it is restarted automatically (`process.hpp`) and the chat goes
on.

## The two processes

`llapis` is a small server that starts the engine as a separate process and talks to it through a pipe
(`process.hpp`). The server is ready immediately, so the page can ask for the model and the memory, and
show the progress of the start. It then turns the conversation into tokens with the template in the model
file (`text.hpp`), and the tokens that come back into text, thoughts and function calls
(`models/qwen4/answer.hpp`). It only accepts connections from this PC, and answers one request at a time
(`chat.hpp`, `server.hpp`).

## What never changes

The engine moves experts, but does not approximate them. Every expert that a router picks is computed,
with the weights of the published file.

The CPU and the GPU round differently in the last digits, as in any engine, so the same question can get
a slightly different answer each time, even without sampling. With `"deterministic": true` in the
settings, experts do not change place during an answer, unless the context needs the room: the text is
then the same at every start, but slower to write.
