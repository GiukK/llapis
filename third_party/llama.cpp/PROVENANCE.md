# Where this folder comes from

| | |
|---|---|
| Project | [llama.cpp](https://github.com/ggml-org/llama.cpp), by the ggml authors |
| Commit | [`4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009`](https://github.com/ggml-org/llama.cpp/tree/4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009) (b13709), 25 December 2026 |
| Licence | MIT, [LICENSE](LICENSE) |

The chat uses four parts of llama.cpp. The files are whole, unchanged, and where llama.cpp has them:

| Files | What for |
|---|---|
| `common/jinja` | runs the model's own chat template. It keeps the template's words apart from the client's, so that a message cannot contain a control token |
| `common/json.*`, `vendor/nlohmann` | JSON (nlohmann/json, by Niels Lohmann, MIT) |
| `common/unicode.*`, `src/unicode*` | splits text into words for the tokenizer |
| `vendor/cpp-httplib` | the HTTP server (cpp-httplib, by Yuji Hirose, MIT) |

`ggml/include/ggml.h` is ours: it only defines the one macro that these files need. The list of what is
compiled is in [cmake/llama.cmake](../../cmake/llama.cmake).

The page of the chat is also llama.cpp's, from an earlier commit and with changes: see
[ui/PROVENANCE.md](../../ui/PROVENANCE.md).

## Checking it

In Git Bash, beside a copy of this repository:

```
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009
diff -r --strip-trailing-cr llama.cpp third_party/llama.cpp | grep -v "^Only in llama.cpp"
```
