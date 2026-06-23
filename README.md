# bilevel-aula

A [marimo](https://marimo.io) notebook that walks through
**Bilevel Autoresearch: Meta-Autoresearching Itself** (Qu & Lu, 2026 —
[arXiv:2603.23420](https://arxiv.org/abs/2603.23420)).

Built as a study notebook: the paper's mechanisms are reproduced in code
so you can scrub sliders and watch *why* a greedy autoresearch loop gets
stuck and how each proposed mechanism escapes the trap. The intended
audience is someone who wants to understand the algorithm well enough to
implement it, not just cite it.

The paper's thesis, taken literally:

> *If autoresearch is itself a form of research, then autoresearch can be
> applied to research itself.*

## What's in the notebook

1. **What is autoresearch?** Karpathy's loop — an LLM tunes a neural net
   by proposing a change → training → evaluating → keeping or discarding.
2. **The bilevel idea — three nested levels.** Research, autoresearch, and
   meta-autoresearch as a nested optimization.
3. **Why greedy search gets stuck.** The blind-spot move the LLM's prior
   systematically avoids, even though it was always legal.
4. **Mechanism 1 — Tabu Search.** Short-term memory that forbids recently
   visited moves so the loop is forced off its preferred ranking.
5. **Mechanism 2 — Multi-Armed Bandit proposer.** Reframing move selection
   as exploration vs. exploitation over arms with pseudo-count priors.
6. **Mechanism 3 — Orthogonal Exploration.** A screening design that probes
   each factor in both directions instead of following the prior's order.
7. **The four-group ablation.** Comparing the mechanisms head-to-head and
   showing where an enriched trace beats the bare baseline.

## Quickstart

```bash
# install deps
uv sync

# edit interactively in the browser (with file-watch on)
uv run marimo edit --watch bilevel.py

# or run as a script (non-interactive, for testing)
uv run bilevel.py
```

The notebook has interactive sliders driving the autoresearch sandbox.
Edit the file externally (vim, VS Code, another agent) and marimo will
stream the changes into the running browser session as stale cells. To
auto-re-execute on save, the `pyproject.toml` has
`watcher_on_save = "autorun"` already.

`bilevel.py` also carries an inline [PEP 723](https://peps.python.org/pep-0723/)
script header, so if you prefer not to use the project setup you can run it
standalone with `uv run bilevel.py` and uv will resolve the deps on the fly.

## Project layout

```
bilevel.py            # the marimo notebook
pyproject.toml        # uv-managed project + marimo runtime config
uv.lock               # pinned dependencies
.agents/skills/       # marimo skill plugins used while authoring
skills-lock.json      # marimo skill versions
```

## Credits

- Paper: Qu & Lu —
  [arXiv:2603.23420](https://arxiv.org/abs/2603.23420).
- Notebook: written with [Claude Code](https://www.claude.com/product/claude-code)
  and the [marimo-team/skills](https://github.com/marimo-team/skills)
  skill pack.

## License

MIT.
