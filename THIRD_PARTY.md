# Code the licence does not cover

The [MIT licence](LICENSE) covers the parts of this repository written by Dylan Nguyen. It does
not cover the two files below. They are ports of someone else's code, and the original had no
licence when this was last checked (24 December 2026). No rights to them are granted here.

| File | Ported from |
|---|---|
| `engine/src/kv.hpp` | [kv1514/fish-researchp12](https://github.com/kv1514/fish-researchp12) at `0676737`: `fish/agents.py`, `fish/belief.py` |
| `lib/kv-search-agent.ts` | the same |

The engine and the browser lab both build with these files. To reuse the code under MIT alone,
leave them out along with the `kv` and `kv_search` players that need them.

npm packages keep their own licences.
