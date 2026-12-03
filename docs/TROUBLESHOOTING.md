# Troubleshooting

[← back to the README](../README.md)

**CMake cannot find CUDA** — install the CUDA Toolkit, make sure `CUDA_PATH` is
set, and pass `-DCUDAToolkit_ROOT="$env:CUDA_PATH"` with forward slashes. Do not
configure without CUDA: it produces a CPU-only build that looks fine and runs at a
tenth of the speed.

**`Looking for a CUDA compiler - NOTFOUND` although the CUDA Toolkit is installed, or
`'cl.exe' died with status 0xC0000409`** — the checkout folder is too deep. Move it
to a shorter path such as `C:\llapis`, delete `build-cuda`, and build again: see
[Build from source](BUILD.md), step 1.

**`FATAL: the low model (models\low, the fast one) is required and was not found`** —
`models/low/` has no `.gguf` in it, or more than one and none with the expected name.
The lines under it say which.

**`moert-server.exe` exits at once, printing nothing** (exit code `-1073741515`,
`0xC0000135`: a DLL was not found) — the DLLs next to it are missing. From the
release zip: extract the whole zip again, into an empty folder. From a source build: a
build copies them there; rebuild (`cmake --build build-cuda --config Release`), or start
it once through `llapis serve`, which copies them too.

**`FATAL: ... this package has no GPU code it can run`** — your GPU is older than the
RTX 20 series (or not one the release was built for); `build-check` names it. CUDA 13
cannot run on GTX 10 series and older at all.

**`FATAL: the NVIDIA driver supports CUDA 12.x; this package needs a driver for CUDA 13`**
— update the driver from <https://www.nvidia.com/Download/index.aspx> (the R580 family
or newer) and start again.

**`quality needs models/high`** — you chose quality without the Q4 file. Download
it, or run `llapis setup` again and choose speed.

**`FATAL: the MTP drafter is required and was not found`** — `models/mtp/` is
empty. This one refuses to start rather than degrade: without the drafter the
prompt is prefilled token by token instead of streamed, measured at 74.5 against
1275 tok/s on a 4752-token prompt. That is roughly a minute of extra TTFT, and
applying it silently would look like the product is simply slow.

**`model is not loaded` after the model process crashed** — the server stays up and
reports the crash (`llapis status` says `unloaded`). Load the model again from the
web UI, or from PowerShell:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8077/models/load -ContentType application/json -Body '{"model":"llapis"}'
```

Right after a crash the load is refused for about 15 s, and the error says when to
retry. Please open an issue with the log from `logs\`.

**Port 8077 already in use** — `llapis stop`, or `llapis serve -Port 8078`.

**Closing the window** that runs `llapis serve` stops the server with it: the
server processes are tied to that window, so nothing is left holding RAM or VRAM.
`llapis stop` does the same from another terminal.

**`Port N is held by PID X, which is not an LLapis server from this checkout`** —
exactly what it says. `llapis stop` verifies the process identity before it kills
anything, and refuses when it does not recognise the owner.

**It is slow, or slower than it was** — check `llapis status` for the live hit
rate and expert-cache size. The number that matters is the hit rate: only a
fraction of the experts fit in VRAM, and everything else is computed on the CPU,
so a run at 96% and a run at 67% are not the same product. If you are comparing two builds, compare them alternately in one session —
on a machine this close to its memory limit, the same binaries can span a wide
range of tok/s over an hour, and a measurement taken now against one taken
earlier says nothing.

**Where are the logs** — `logs/<timestamp>_<mode>.log`, one per run. `-Debug`
adds the runtime's phases; `-Trace` adds everything.
