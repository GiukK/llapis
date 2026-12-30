# data

Small files that the engine needs besides the model. The build copies them next to the program.

| File | What it is | From |
|---|---|---|
| `evnet.bin` | the weights of the eviction net, described in [`src/evict.hpp`](../src/evict.hpp) | this project |
| `expert_profile.bin` | how often each expert is used in general, to choose which ones to load at the start | this project, in Strata's format |
| `draft_vocab.bin` | the tokens that the drafter can choose from | [Strata](../third_party/strata/PROVENANCE.md), MIT |
