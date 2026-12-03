# What LLapis can reach, and how to change it

[← back to the README](../README.md)

The defaults are the conservative ones. All three of the following are **off**
until you turn them on, and each one is off because turning it on gives something
access it did not have.

## Network exposure

LLapis binds `127.0.0.1`. That is a local server: anything running on this machine
can reach it, the network cannot.

`-Host <addr>` binds somewhere else — and then anything that can reach this
machine on that port can use the model and read the conversation. **There is no
password and no TLS.** In that mode the shutdown route is not registered at all,
so the UI's power button disappears; stop the server from this machine with
`llapis stop`, which identifies the process holding the port rather than asking
the server to exit.

Only use it on a network you control, and prefer an SSH tunnel if you have one.

## Tools

`-Tools` lets the **web UI** run tools on this machine: `read_file`,
`write_file`, `exec_shell_command`, `web_fetch`, `web_search`.

```powershell
.\llapis.cmd serve -Tools all                    # all five
.\llapis.cmd serve -Tools read_file,web_fetch    # just these two
```

`write_file` and `exec_shell_command` mean the model can change files and run
commands with your user's permissions. `web_fetch` and `web_search` mean the
server makes outbound requests.

The UI asks before each new tool and remembers an "always". **That prompt lives in
the browser.** The endpoint itself is not gated by it, so any program on this
machine can call it directly and never see a prompt. Granting a tool grants it to
everything local, not just to the page you are looking at.

## MCP proxy

`-McpProxy` lets the UI reach MCP servers by fetching them **through** the LLapis
server, which makes those outbound requests on the page's behalf. Off by default;
without it the MCP panel in the UI can only reach servers the browser itself can
reach directly.

## Outbound connections

With none of the above, a running LLapis starts no outgoing connections. It does
open a local listening socket — that is what a server is — but nothing leaves the
machine. The web UI is served from the bundle embedded at build time, with no CDN
and no external fonts: the KaTeX fonts, for instance, are embedded in the bundle's
CSS as data URIs precisely so the page never fetches anything.

The build reaches the network zero times. There is nothing to fetch: llama.cpp is
in the repository.
