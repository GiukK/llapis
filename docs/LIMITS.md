# Known limits of this first release

[← back to the README](../README.md)

- **Windows + NVIDIA only.** The memory management is written against WDDM and
  CUDA. There is no CPU-only, ROCm, Metal or Linux path.
- **One model family.** Gemma 4 26B-A4B. Other architectures fall back to stock
  llama.cpp behaviour at best, and are not tested.
- **One slot.** One conversation at a time; concurrent requests queue.
- **No authentication, no TLS.** Safe on loopback, and only on loopback. LAN mode
  exposes the model and the conversation to anyone who can reach the port.
- **The UI's tool prompt is a UI feature.** Once `-Tools` is on, the endpoint is
  open to every local program, prompt or no prompt.
- **HEIC images are refused** in the UI. Decoding them upstream requires fetching
  a decoder from a CDN at runtime, which would break the offline guarantee, so it
  was removed rather than kept as a quiet exception.
- **A first turn is slow.** The model streams from disk; steady-state speed
  arrives once the expert cache is warm.
- **An image takes 5 to 25 seconds to read** (`-Vision`), against about a second for a text
  prompt of the same length. Encoding the image is fast (~0.25 s); the time goes to reading
  its tokens with the experts on the CPU, and it grows when RAM is tight.
- **Restart Windows if it has been up for days.** LLapis runs close to the RAM limit of a
  16 GB machine, and Windows itself holds more memory the longer it is up. With too little
  left, answers slow down, images most of all, and in the worst case measured (about 200 MB
  available in the middle of a 12 000-token first prompt) the model process stopped; the
  server then reports it and can load it again. A restart, not a shutdown with Fast Startup.
- **Every prompt pays a fixed cost before the first token**, about 0.6–1 s on the
  reference machine: the experts the prompt needs are staged into VRAM from the
  RAM copy, however short the prompt. That is most of LLapis' time to first token.
- **If the whole model fits in your VRAM, LLapis does not buy you speed — it buys
  you VRAM back.** It is built for the case where the model does not fit. Measured on
  an RTX 3090 (24 GB) with every expert resident: generation on par with tuned
  llama.cpp, but the prompt read at about half the speed and the first token about
  twice as late, because the prompt still takes the staged path above. What LLapis can
  do on a card that large is run at a **budget**: capped to 8 GB it still generates at
  about 94% of its uncapped speed, and the other 16 GB stay free for everything else on
  the machine. If you want the fastest answer and do not care about the rest of the
  card, use llama.cpp directly there.
- **16 GB of RAM is the floor, and LLapis keeps its 7.7 GiB expert arena in RAM
  while it runs.** The arena is the expert store mapped read-only, so it lives in
  Windows' file cache, not in LLapis' own committed memory. It asks Windows for a minimum working set of arena + 0.5 GiB,
  because an arena that Windows trims away costs millions of page faults and
  roughly halves the first answer's speed. The price is paid by everything else:
  while the server is up, other applications are the ones pushed to the page
  file. Set `LLAPIS_ARENA_RESIDENT=0` before launching to give that RAM back.
  The exclusive arena (on by default; `MOE_DUAL_ARENA_EXCLUSIVE=0` turns it off) gives part of it back without that cost: the
  pages of the experts currently held in VRAM are dropped from RAM (~1.1 GiB in
  `speed` at a 5 GiB budget, ~0.25 GiB in `quality`) and faulted back in on a
  worker thread when those experts go cold again.
