# Where the page comes from

| | |
|---|---|
| Project | the web page of [llama.cpp](https://github.com/ggml-org/llama.cpp), by the ggml authors |
| Commit | [`050ee92d04c2e1f639025786dea701c70e7d4204`](https://github.com/ggml-org/llama.cpp/tree/050ee92d04c2e1f639025786dea701c70e7d4204) (b9821) |
| Folder there | `tools/ui` |
| Licence | MIT, [LICENSE](LICENSE) |

The original sources are not copied here. [page.patch](page.patch) holds our changes, which add about
1,500 lines, and [build.sh](build.sh) downloads the originals, applies the patch and builds
[`page`](../page). The built page is in the repository, so that LLapis can be compiled without Node.

## Changed

- **Look and name:** `src/app.css`, the dialogs and menus in `src/lib/components/ui`, `Logo.svelte`,
  `Mascot.svelte`, and the icons.
- **The first start** (`EngineStart.svelte`, `EngineSizes.svelte`, `EngineSize.svelte`, new): the model, the memory, the
  progress of the start, and why it failed. `+layout.svelte` shows it until the engine is ready, then the
  original layout, now in `AppLayout.svelte`.
- **The strip at the top** (`EngineStrip.svelte`, new): the memory in use, what the engine is doing, and
  its speed, from `GET /engine` (`stores/engine.svelte.ts`, new).
- **Two tabs in the settings** (`SettingsEngineTab.svelte`, `SettingsAgentsTab.svelte`, new): the
  folder of the model with the engine's memory and context, and the configuration for agents. The
  settings open on the first one.
- **Errors:** when an answer stops because of an error, the page says why (`chat.service.ts`).
- **Texts** that named the options of llama-server: LLapis has no tools of its own, and no proxy for MCP
  servers.
- **No installable app and no offline copy** (`vite.config.ts`, `+layout.svelte`, `app.html`): a browser
  that keeps the page would go on showing an old one.
- **No other sites:** the original downloads a decoder for HEIC pictures from another site
  (`heic-to-jpeg.ts`); this page contacts none.
- **Licences** (`scripts/licences.js`, new): lists those of the packages in the built page, in
  [page/LICENSES.txt](../page/LICENSES.txt).
