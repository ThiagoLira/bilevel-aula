# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.9",
#     "numpy==2.4.6",
# ]
# ///

import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    return FancyArrowPatch, FancyBboxPatch, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Bilevel Autoresearch

    Notebook companion to **Bilevel Autoresearch: Meta-Autoresearching Itself**
    (Qu & Lu, 2026, [arXiv:2603.23420](https://arxiv.org/abs/2603.23420)).

    The paper's thesis is a single sentence taken literally:

    > *If autoresearch is itself a form of research, then autoresearch can be
    > applied to research itself.*

    "Autoresearch" is Karpathy's loop where an LLM tunes a neural net by
    **proposing a change → training → evaluating → keeping or discarding**.
    The paper wraps an *outer* LLM loop around that inner loop — one that
    doesn't tune the network, but rewrites **how the inner loop searches**,
    by generating new Python search mechanisms and injecting them at runtime.

    The headline result: on Karpathy's GPT-pretraining benchmark, the outer
    loop delivers a **5× improvement** over the inner loop alone
    ($-0.045$ vs $-0.009$ `val_bpb`) — *without a stronger model*. Both loops
    are the same LLM; the gain comes from the bilevel **architecture**.

    This notebook builds a small **autoresearch sandbox** so you can watch
    that happen. We'll construct a toy search problem with the same trap the
    paper describes — a direction the LLM's prior systematically avoids — and
    then equip the search with the exact mechanisms the paper's outer loop
    invented (Tabu Search, a bandit, orthogonal exploration) and watch the
    curve drop.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. What is autoresearch?

    Before anything *bilevel*, we need the inner loop. Karpathy's
    autoresearch [Karpathy, 2026] is a closed-loop optimizer where the
    "optimizer" is an LLM and the "gradient" is a validation metric.

    One iteration $t$:

    1. **Propose.** The LLM reads the current `train.py` (frozen at the best
       accepted config so far) and proposes a change — a set of
       parameter name–value pairs plus a one-sentence hypothesis. E.g.
       *"lower `WEIGHT_DECAY` to reduce over-regularization."*
    2. **Train.** Apply the change to a working copy and train for a **fixed
       budget** (300 seconds in the paper). No early stopping, no peeking —
       just "what `val_bpb` do you reach in 5 minutes?"
    3. **Evaluate.** Measure `val_bpb` (validation bits-per-byte; lower is
       better).
    4. **Keep / discard.** If the new `val_bpb` beats the current best, the
       change is **kept** (the best config is updated). Otherwise it is
       **discarded** and the next proposal starts again from the best.

    This is **greedy hill-climbing in config space**, where the LLM's world
    knowledge is an implicit prior over which changes are worth trying, and
    training outcomes are gradient-free feedback. The paper fixes the inner
    loop at **30 iterations** per run.

    The key word is *greedy*: every proposal restarts from the same best
    config. As we'll see in §3, that — combined with a deterministic LLM —
    is exactly what gets the search stuck.
    """)
    return


@app.cell(hide_code=True)
def _(FancyArrowPatch, FancyBboxPatch, plt):
    def autoresearch_loop_figure():
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.set_xlim(0, 12)
        ax.set_ylim(-1.6, 2.4)
        ax.set_aspect("equal")
        ax.axis("off")

        BLUE = "#9ecae1"
        boxes = [
            (0.6, "Propose", "LLM reads best\nconfig, suggests\na change"),
            (3.5, "Train", "run for a fixed\n300 s budget"),
            (6.4, "Evaluate", "measure\nval_bpb"),
            (9.3, "Keep /\ndiscard", "beats best?\nupdate : revert"),
        ]
        w, h, y = 2.0, 1.1, 0.6
        centers = []
        for x, title, sub in boxes:
            ax.add_patch(
                FancyBboxPatch(
                    (x, y), w, h,
                    boxstyle="round,pad=0.04,rounding_size=0.12",
                    facecolor=BLUE, edgecolor="black", linewidth=1.2,
                )
            )
            ax.text(x + w / 2, y + h - 0.34, title, ha="center",
                    va="center", fontsize=12, fontweight="bold")
            ax.text(x + w / 2, y + 0.28, sub, ha="center", va="center",
                    fontsize=8, style="italic")
            centers.append((x + w / 2, y + h / 2))

        # forward arrows between boxes
        for (x0, _), (x1, _) in zip(centers[:-1], centers[1:]):
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + w / 2, y + h / 2), (x1 - w / 2, y + h / 2),
                    arrowstyle="-|>", mutation_scale=18,
                    color="black", linewidth=1.4,
                )
            )

        # feedback arrow: keep/discard -> propose (loop back)
        ax.add_patch(
            FancyArrowPatch(
                (centers[3][0], y - 0.05), (centers[0][0], y - 0.05),
                connectionstyle="arc3,rad=-0.35",
                arrowstyle="-|>", mutation_scale=18,
                color="#31a354", linewidth=1.6,
            )
        )
        ax.text(6.0, -1.25, "next iteration  —  always restart from the best config",
                ha="center", va="center", fontsize=9.5, color="#31a354",
                style="italic")

        ax.text(6.0, 2.15, "One autoresearch iteration  (repeat ×30)",
                ha="center", va="bottom", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return fig

    autoresearch_loop_figure()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The bilevel idea — three nested levels

    The inner loop of §1 has a fixed *search procedure*: propose greedily,
    accept on improvement, restart from best. In Karpathy's autoresearch
    that procedure is hand-designed and never changes. The paper's question:

    > *Can an outer loop perform that same design step — reading code,
    > identifying bottlenecks, writing new code — autonomously?*

    Their answer is a stack of **three levels**, all driven by the *same*
    `deepseek-chat` model. Each level operates on a slower clock and a more
    structural target than the one inside it.

    | Level | Clock | What it changes | Can it touch the search *logic*? |
    | --- | --- | --- | --- |
    | **1 — inner loop** | every iteration | the **config** ($\theta$): `LR`, `WEIGHT_DECAY`, `TOTAL_BATCH_SIZE`, … | no — it *is* the search |
    | **1.5 — search strategy** | every 5 iters | **which** params are searched: freeze/unfreeze, inject guidance | no — only redirects diversity |
    | **2 — mechanism research** | every 2 outer cycles | the **mechanism** ($\phi$): generates *new Python search code* | **yes** — rewrites the runner |

    The crucial distinction is the last column. Level 1.5 is the kind of
    outer loop that already exists (curriculum schedulers, adaptive configs):
    it tunes *parameters of the search*. Level 2 is categorically different —
    it **writes code that replaces structural components of the search
    itself**: the proposal logic, the acceptance rule, the loop structure.

    - **Level 1.5** reads the trace and emits a `SearchConfig` update:
      *freeze* params proposed $\geq 3$ times with no net gain, *unfreeze*
      stalled ones when the search moves on, and *inject* a guidance string
      ("prioritize under-explored parameters"). It can redirect *where* the
      search looks but **cannot** change *how* proposals are generated.
    - **Level 2** runs a 4-round LLM dialogue
      (**Explore → Critique → Specify → Generate**, detailed in §9) that
      writes a complete Python mechanism — a Tabu list, a bandit, an
      orthogonal-exploration rule — and hot-patches it into `runner.py` at
      runtime, guarded by import-validation and revert-on-failure.

    Both outer levels cost extra inference and wall-clock, but use **no
    stronger model**. Any gain comes from the *architecture*, not capacity —
    that's the whole claim, and it's what makes the 5× result interesting.
    """)
    return


@app.cell(hide_code=True)
def _(FancyBboxPatch, plt):
    def bilevel_architecture_figure():
        fig, ax = plt.subplots(figsize=(11, 6.0))
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 7)
        ax.set_aspect("auto")
        ax.axis("off")

        GREEN = "#e5f5e0"
        GREEN_E = "#31a354"
        AMBER = "#fee6ce"
        AMBER_E = "#e6550d"
        BLUE = "#deebf7"
        BLUE_E = "#3182bd"

        # ---- Level 2 (outer, green) ----
        ax.add_patch(FancyBboxPatch(
            (0.4, 0.4), 11.2, 6.2,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=GREEN, edgecolor=GREEN_E, linewidth=2.0))
        ax.text(0.75, 6.18, "Level 2 — mechanism research",
                ha="left", va="center", fontsize=12.5, fontweight="bold",
                color=GREEN_E)
        ax.text(0.75, 5.78,
                "every 2 outer cycles:  Explore → Critique → Specify → "
                "Generate  ⇒  inject new Python search code",
                ha="left", va="center", fontsize=9, style="italic",
                color=GREEN_E)

        # ---- Level 1.5 (middle, amber) ----
        ax.add_patch(FancyBboxPatch(
            (0.9, 1.0), 10.2, 4.3,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=AMBER, edgecolor=AMBER_E, linewidth=2.0))
        ax.text(1.25, 4.92, "Level 1.5 — search strategy",
                ha="left", va="center", fontsize=12.5, fontweight="bold",
                color=AMBER_E)
        ax.text(1.25, 4.55,
                "every 5 iterations:  analyze trace → freeze / unfreeze "
                "params → inject guidance",
                ha="left", va="center", fontsize=9, style="italic",
                color=AMBER_E)

        # ---- Level 1 (inner, blue) — the propose/train/eval/keep loop ----
        ax.add_patch(FancyBboxPatch(
            (1.4, 1.5), 9.2, 2.7,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=BLUE, edgecolor=BLUE_E, linewidth=2.0))
        ax.text(1.75, 3.85, "Level 1 — inner loop",
                ha="left", va="center", fontsize=12.5, fontweight="bold",
                color=BLUE_E)

        steps = ["propose", "train", "evaluate", "keep /\ndiscard"]
        sx, sw, sg = 1.9, 1.85, 0.30
        sy, sh = 1.9, 1.0
        for i, label in enumerate(steps):
            x = sx + i * (sw + sg)
            ax.add_patch(FancyBboxPatch(
                (x, sy), sw, sh,
                boxstyle="round,pad=0.03,rounding_size=0.1",
                facecolor="white", edgecolor=BLUE_E, linewidth=1.3))
            ax.text(x + sw / 2, sy + sh / 2, label, ha="center",
                    va="center", fontsize=10, fontweight="bold",
                    color=BLUE_E)
            if i < len(steps) - 1:
                ax.annotate("", xy=(x + sw + sg, sy + sh / 2),
                            xytext=(x + sw, sy + sh / 2),
                            arrowprops=dict(arrowstyle="-|>", color=BLUE_E,
                                            lw=1.4))

        ax.text(6.0, 1.62, "same  deepseek-chat  model at every level — "
                "the gain is architectural, not a bigger model",
                ha="center", va="center", fontsize=8.5, style="italic",
                color="#555555")
        fig.tight_layout()
        return fig

    bilevel_architecture_figure()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Why greedy search gets stuck

    The inner loop of §1 has two properties that look harmless on their own
    and are fatal together:

    1. **Greedy restart.** Every proposal starts from the *best* config so
       far. The loop keeps no memory of the dead ends it already explored —
       each iteration re-derives a move from scratch.
    2. **A deterministic proposer.** Given the same best config, a
       deterministic LLM proposes the same move. The paper's **Group A** (the
       inner loop alone) is exactly this: no Tabu list, no bandit, no forced
       diversity — just the model's prior, applied greedily.

    Together they mean the search can only move along directions the prior
    *already likes*. And the prior has a blind spot. In the paper's trace the
    LLM repeatedly proposes **increasing** `TOTAL_BATCH_SIZE` — the textbook
    folklore that "bigger batches train better" — while the move that actually
    helps on this benchmark is to **shrink** it. That direction contradicts
    the prior, so a greedy deterministic proposer *never even tries it*.

    We reproduce the trap in a small **autoresearch sandbox** — a toy
    `val_bpb(config)` standing in for "train for 300 s and measure the loss":

    ```python
    def val_bpb(config):                 # lower is better
        lr_term = 0.05  * (log10(LR)            - log10(6e-4))**2   # min at 6e-4
        wd_term = 4.0   * (WEIGHT_DECAY         - 0.05)**2          # min at 0.05
        bs_term = 0.015 * max(0, log2(BATCH)    - log2(32))         # min at 32 ↓
        return 0.80 + lr_term + wd_term + bs_term  # HEAD_DIM: no effect
    ```

    The dominant lever is `bs_term`: dropping the batch from the default 256
    down to 32 is worth far more than tuning `LR` or `WEIGHT_DECAY`. But the
    Group-A proposer's move list — ranked by the LLM's prior — only ever
    pushes the batch **up**:

    ```python
    PRIOR_MOVES = [
        ("TOTAL_BATCH_SIZE", "x2"),    # prior bias: "bigger batch is better"  — WRONG
        ("LR",               "x0.6"),  # anneal LR        — a real, small win
        ("HEAD_DIM",         "x2"),    # more capacity    — no effect (red herring)
        ("WEIGHT_DECAY",     "x0.5"),  # less weight decay — a real, small win
    ]   # there is no batch-shrink move — that is the blind spot
    ```

    Run it for 30 iterations and watch what the curve does.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    # ---- The autoresearch sandbox (reused by §§4–6 for the mechanisms) ----
    BASE_CONFIG = {"LR": 1e-3, "WEIGHT_DECAY": 0.10, "TOTAL_BATCH_SIZE": 256,
                   "HEAD_DIM": 64}

    def val_bpb(config):
        """Toy stand-in for 'train 300 s, return val_bpb'. Lower is better.

        The global optimum needs LR↓, WEIGHT_DECAY↓ and — the big lever —
        TOTAL_BATCH_SIZE *down* to 32. HEAD_DIM is a red herring with no
        effect, there to soak up wasted proposals.
        """
        lr_term = 0.05 * (np.log10(config["LR"]) - np.log10(6e-4)) ** 2
        wd_term = 4.0 * (config["WEIGHT_DECAY"] - 0.05) ** 2
        bs_term = 0.015 * max(0.0, np.log2(config["TOTAL_BATCH_SIZE"]) - np.log2(32))
        return 0.80 + lr_term + wd_term + bs_term

    # Candidate moves ranked by the LLM's prior preference. Crucially there is
    # no ("TOTAL_BATCH_SIZE", shrink) move anywhere: the winning direction is
    # one the prior systematically avoids.
    PRIOR_MOVES = [
        ("TOTAL_BATCH_SIZE", "x2"),
        ("LR", "x0.6"),
        ("HEAD_DIM", "x2"),
        ("WEIGHT_DECAY", "x0.5"),
    ]

    def apply_move(config, move):
        param, op = move
        new = dict(config)
        factor = {"x2": 2.0, "x0.6": 0.6, "x0.5": 0.5}[op]
        value = config[param] * factor
        new[param] = (int(round(value))
                      if param in ("TOTAL_BATCH_SIZE", "HEAD_DIM") else value)
        return new

    def group_a_proposer(best_config, recent_moves):
        """Deterministic Group-A proposer: walk the prior list, skip whatever
        was tried in the recent window, and fall back to the top prior move
        when everything was just attempted. No mechanism, no real memory."""
        for move in PRIOR_MOVES:
            if move not in recent_moves:
                return move
        return PRIOR_MOVES[0]

    def run_inner_loop(proposer, n_iters=30, window=3, seed_config=None):
        """The §1 loop: propose → evaluate → keep-if-better → restart-from-best.
        `proposer(best_config, recent_moves)` returns the next move, so §§4–6
        can swap in a Tabu / bandit / orthogonal proposer without touching this.
        """
        best = dict(seed_config or BASE_CONFIG)
        best_val = val_bpb(best)
        trace, recent = [], []
        for t in range(1, n_iters + 1):
            move = proposer(best, recent[-window:] if window else [])
            cand = apply_move(best, move)
            v = val_bpb(cand)
            accepted = v < best_val - 1e-12
            if accepted:
                best, best_val = cand, v
            trace.append({"iter": t, "param": move[0], "op": move[1],
                          "value": cand[move[0]], "val_bpb": v,
                          "best_val": best_val, "accepted": accepted})
            recent.append(move)
        return {"trace": trace, "best": best, "best_val": best_val,
                "baseline": val_bpb(BASE_CONFIG)}

    return (
        BASE_CONFIG,
        PRIOR_MOVES,
        apply_move,
        group_a_proposer,
        run_inner_loop,
        val_bpb,
    )


@app.cell(hide_code=True)
def _(group_a_proposer, np, plt, run_inner_loop):
    group_a = run_inner_loop(group_a_proposer, n_iters=30)

    def group_a_figure(run):
        trace, base = run["trace"], run["baseline"]
        it = np.array([t["iter"] for t in trace])
        vbpb = np.array([t["val_bpb"] for t in trace])
        best = np.array([t["best_val"] for t in trace])
        acc = np.array([t["accepted"] for t in trace])
        is_bmove = np.array([t["param"] == "TOTAL_BATCH_SIZE" for t in trace])
        bs = np.array([t["value"] if t["param"] == "TOTAL_BATCH_SIZE"
                       else run["best"]["TOTAL_BATCH_SIZE"] for t in trace])
        GREEN, RED, GREY, GOLD = "#31a354", "#e6550d", "#bdbdbd", "#dca60d"
        OPT = 0.80

        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))

        axL.step(it, best, where="post", color="#3182bd", lw=2,
                 label="best-so-far", zorder=3)
        axL.scatter(it[acc], vbpb[acc], s=46, color=GREEN, ec="black",
                    lw=.6, zorder=4, label="kept")
        axL.scatter(it[~acc], vbpb[~acc], s=30, color=RED, alpha=.55,
                    zorder=4, label="discarded")
        axL.axhline(base, ls=":", color=GREY, lw=1.4)
        axL.text(it[-1], base, " baseline", va="center", fontsize=8, color="#666")
        axL.axhline(OPT, ls="--", color=GREEN, lw=1.4)
        axL.text(it[-1], OPT, " reachable\n optimum (batch ↓)", va="center",
                 fontsize=8, color=GREEN)
        axL.annotate("", xy=(2.0, OPT), xytext=(2.0, best[-1]),
                     arrowprops=dict(arrowstyle="<->", color="#999", lw=1.2))
        axL.text(2.4, (OPT + best[-1]) / 2, "gap greedy\ncan't close",
                 fontsize=8.5, color="#555", style="italic")
        axL.set_xlabel("iteration")
        axL.set_ylabel("val_bpb  (lower is better)")
        axL.set_title("Group A — greedy inner loop stalls", fontsize=11,
                      fontweight="bold")
        axL.legend(fontsize=8, loc="upper right")
        axL.grid(alpha=.25)

        axR.scatter(it[is_bmove], bs[is_bmove], s=46, color=RED, alpha=.7,
                    ec="black", lw=.5, label="batch move (discarded)")
        axR.scatter(it[~is_bmove], bs[~is_bmove], s=18, color=GREY, alpha=.5,
                    label="batch held at best")
        axR.axhline(256, ls=":", color="#666", lw=1.2)
        axR.text(it[-1], 256, " default", va="center", fontsize=8, color="#666")
        axR.scatter([1], [32], marker="*", s=320, color=GOLD, ec="black",
                    lw=.7, zorder=5)
        axR.text(2.2, 32, "optimum — never proposed\n(the prior's blind spot)",
                 va="center", fontsize=8.5, color="#9a7d0a")
        axR.set_yscale("log", base=2)
        axR.set_yticks([32, 64, 128, 256, 512])
        axR.set_yticklabels([32, 64, 128, 256, 512])
        axR.set_ylim(24, 700)
        axR.set_xlabel("iteration")
        axR.set_ylabel("TOTAL_BATCH_SIZE")
        axR.set_title("Every batch move points the wrong way", fontsize=11,
                      fontweight="bold")
        axR.legend(fontsize=8, loc="upper right")
        axR.grid(alpha=.25)
        fig.tight_layout()
        return fig

    group_a_figure(group_a)
    return (group_a,)


@app.cell(hide_code=True)
def _(group_a, mo):
    _trace = group_a["trace"]
    _kept = [t for t in _trace if t["accepted"]]
    _delta = group_a["best_val"] - group_a["baseline"]
    _opt_delta = 0.80 - group_a["baseline"]
    _streak = _mx = 0
    for _t in _trace:
        _streak = 0 if _t["accepted"] else _streak + 1
        _mx = max(_mx, _streak)
    _min_batch = min(t["value"] for t in _trace if t["param"] == "TOTAL_BATCH_SIZE")

    mo.md(rf"""
    **What just happened.** Over 30 iterations the loop kept **{len(_kept)}**
    proposals (`LR`↓ then `WEIGHT_DECAY`↓) and discarded the other
    **{len(_trace) - len(_kept)}** — including a final run of **{_mx}**
    consecutive rejections where nothing changed at all. The best `val_bpb`
    settled at **{group_a['best_val']:.4f}**, an improvement of
    **{_delta:+.4f}** over baseline.

    But the reachable optimum is **{_opt_delta:+.4f}** — roughly
    **{_opt_delta / _delta:.0f}×** more, and Group A captures almost none of
    it. The reason is in the right-hand panel: the smallest batch size the
    proposer *ever wrote down* was **{_min_batch}**, never once below the
    default 256. The entire payoff lives behind a move the prior won't make.

    This is the gap the paper's headline closes: inner-loop-alone reaches
    about $-0.009$ `val_bpb`, mechanism research reaches about $-0.045$ — the
    same $\approx 5\times$ ratio we see here, on the same benchmark, *with no
    stronger model*. The fix is not a better prior; it is a **mechanism** that
    forces the search off the prior's rails.

    §4 adds the first one — **Tabu Search** — and re-runs this exact sandbox:
    once the repeated batch-increase is banned, the proposer is forced down
    its move list until it finally tries the direction it had been avoiding.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Mechanism 1 — Tabu Search

    §3 left the inner loop stuck for a structural reason: it is greedy and
    memoryless, so it re-proposes the prior's favourite move forever and never
    descends to the direction the prior buries. A **mechanism** is a piece of
    code the outer loop (Level 2) writes and injects to change *how the search
    behaves* — not the config, the search itself.

    The first mechanism Level 2 generated in the paper's Group C (Repeat 1) was
    a **Tabu Search Manager**, borrowed from combinatorial optimization. Its job
    is exactly the memory the inner loop lacks: keep a short list of recently
    visited parameter regions and **forbid going back to them** for a few
    iterations (the *tenure*). This is the code DeepSeek wrote — Figure 5 of the
    paper, injected verbatim, no human edit:

    ```python
    class TabuSearchManager:
        def __init__(self, tenure=5, thresholds=None):
            self.tabu_list = []
            self.tenure = tenure
            self.distance_thresholds = thresholds or {}

        def is_tabu(self, config, iteration):
            # Remove expired entries
            self.tabu_list = [e for e in self.tabu_list
                              if iteration <= e["expires_at"]]
            for entry in self.tabu_list:
                for param, tabu_val in entry["config"].items():
                    if param in config:
                        try:
                            diff = abs(float(config[param])
                                     - float(tabu_val))
                            thresh = self.distance_thresholds.get(param, 0.0)
                            if diff <= thresh:
                                return True  # too close, blocked
                        except (ValueError, TypeError):
                            if config[param] == tabu_val:
                                return True
            return False  # allowed
    ```

    To keep the live demo legible we use a **move-level** version of the same
    idea: instead of comparing whole configs by per-parameter distance, we tabu
    the specific *change* `(param, value)` the loop just tried, expiring it after
    `tenure` iterations. Same principle the paper states for this mechanism —
    *"preventing the LLM from reproposing the same changes."*

    Two more things change versus §3. First, the proposer now draws from a
    **fuller move list** that *includes* the batch-shrink move the prior buries
    at the bottom — it was always a legal move; greedy search simply never got
    that far down the list. Second, every iteration the proposer must pick the
    highest-prior move that is **not currently tabu**.
    """)
    return


@app.cell(hide_code=True)
def _(BASE_CONFIG, PRIOR_MOVES, apply_move, val_bpb):
    # The blind-spot move (shrink the batch) sits at the bottom of the list:
    # lowest prior, so greedy never reaches it — but it was always legal.
    FULL_MOVES = PRIOR_MOVES + [("TOTAL_BATCH_SIZE", "x0.5")]

    class MoveTabu:
        """Move-level simplification of the paper's TabuSearchManager: a tried
        change ``(param, value)`` is forbidden until ``tenure`` iterations pass.
        """
        def __init__(self, tenure=5):
            self.tenure = tenure
            self.entries = []  # (param, value, expires_at)

        def is_tabu(self, param, value, iteration):
            self.entries = [e for e in self.entries if iteration <= e[2]]
            return any(p == param and v == value for p, v, _ in self.entries)

        def add(self, param, value, iteration):
            self.entries.append((param, value, iteration + self.tenure))

    def run_with_tabu(tenure=5, n_iters=30):
        """Same propose → evaluate → keep-if-better loop as §1, with one change:
        a Tabu list vetoes any move whose result was tried in the last `tenure`
        iterations, so the proposer can never sit on a repeat."""
        tabu = MoveTabu(tenure)
        best = dict(BASE_CONFIG)
        best_val = val_bpb(best)
        trace, blocked = [], 0
        for t in range(1, n_iters + 1):
            move = cand = None
            for m in FULL_MOVES:
                c = apply_move(best, m)
                if tabu.is_tabu(m[0], c[m[0]], t):
                    blocked += 1
                    continue
                move, cand = m, c
                break
            if move is None:                       # everything tabu — forced repeat
                move = FULL_MOVES[0]
                cand = apply_move(best, move)
            v = val_bpb(cand)
            accepted = v < best_val - 1e-12
            if accepted:
                best, best_val = cand, v
            tabu.add(move[0], cand[move[0]], t)
            trace.append({"iter": t, "param": move[0], "op": move[1],
                          "val_bpb": v, "best_val": best_val,
                          "accepted": accepted,
                          "batch": cand["TOTAL_BATCH_SIZE"]})
        return {"trace": trace, "best": best, "best_val": best_val,
                "baseline": val_bpb(BASE_CONFIG), "blocked": blocked}

    return FULL_MOVES, run_with_tabu


@app.cell(hide_code=True)
def _(mo):
    tenure_slider = mo.ui.slider(
        1, 8, value=5, label="Tabu tenure (how long a move stays blocked)")
    tenure_slider
    return (tenure_slider,)


@app.cell(hide_code=True)
def _(group_a_proposer, np, plt, run_inner_loop, run_with_tabu, tenure_slider):
    _tenure = tenure_slider.value
    group_a_ref = run_inner_loop(group_a_proposer, n_iters=30)
    tabu_run = run_with_tabu(tenure=_tenure, n_iters=30)

    def tabu_figure(ga, tb, tenure):
        ga_curve = np.array([r["best_val"] for r in ga["trace"]])
        it = np.array([r["iter"] for r in tb["trace"]])
        tb_curve = np.array([r["best_val"] for r in tb["trace"]])
        acc = np.array([r["accepted"] for r in tb["trace"]])
        tval = np.array([r["val_bpb"] for r in tb["trace"]])
        # best-so-far batch
        bbatch = []
        cb = 256
        for r in tb["trace"]:
            if r["accepted"] and r["param"] == "TOTAL_BATCH_SIZE":
                cb = r["batch"]
            bbatch.append(cb)
        bbatch = np.array(bbatch)
        GREEN, BLUE, RED, GOLD = "#31a354", "#3182bd", "#e6550d", "#dca60d"
        OPT, escaped = 0.80, tb["best_val"] < 0.844

        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))
        axL.step(it, ga_curve, where="post", color=BLUE, lw=1.8, ls="--",
                 label="Group A — no mechanism", zorder=2)
        axL.step(it, tb_curve, where="post", color=GREEN, lw=2.4,
                 label=f"Tabu (tenure={tenure})", zorder=3)
        axL.scatter(it[acc], tval[acc], s=40, color=GREEN, ec="black", lw=.5,
                    zorder=4)
        axL.scatter(it[~acc], tval[~acc], s=18, color=RED, alpha=.4, zorder=4)
        axL.axhline(OPT, ls=":", color="#999", lw=1.3)
        axL.text(it[-1], OPT, " optimum", va="center", fontsize=8, color="#666")
        axL.set_xlabel("iteration")
        axL.set_ylabel("best val_bpb  (lower is better)")
        axL.set_title("Tabu breaks past Group A's floor" if escaped
                      else "Tenure too short — still trapped",
                      fontsize=11, fontweight="bold")
        axL.legend(fontsize=8, loc="upper right")
        axL.grid(alpha=.25)

        axR.step(it, bbatch, where="post", color=GREEN, lw=2.2)
        axR.axhline(256, ls=":", color="#666", lw=1.2)
        axR.text(it[-1], 256, " default", va="center", fontsize=8, color="#666")
        axR.scatter([it[-1]], [32], marker="*", s=300, color=GOLD, ec="black",
                    lw=.6, zorder=5)
        axR.text(it[-1] - 1, 32, "optimum  ", ha="right", va="center",
                 fontsize=8.5, color="#9a7d0a")
        axR.set_yscale("log", base=2)
        axR.set_yticks([32, 64, 128, 256, 512])
        axR.set_yticklabels([32, 64, 128, 256, 512])
        axR.set_ylim(24, 640)
        axR.set_xlabel("iteration")
        axR.set_ylabel("best TOTAL_BATCH_SIZE")
        axR.set_title("The batch finally shrinks" if escaped
                      else "Batch still stuck at the default",
                      fontsize=11, fontweight="bold")
        axR.grid(alpha=.25)
        fig.tight_layout()
        return fig

    tabu_figure(group_a_ref, tabu_run, _tenure)
    return (tabu_run,)


@app.cell(hide_code=True)
def _(mo, tabu_run, tenure_slider):
    _t = tabu_run
    _delta = _t["best_val"] - _t["baseline"]
    _opt_delta = 0.80 - _t["baseline"]
    _min_batch = _t["best"]["TOTAL_BATCH_SIZE"]
    _escaped = _t["best_val"] < 0.844
    _verdict = (
        rf"""At tenure **{tenure_slider.value}** the search **escapes the
        trap**: the batch is driven down to **{_min_batch}**, and `val_bpb`
        improves by **{_delta:+.4f}** — versus Group A's **$-0.0125$**. The
        list now holds every higher-prior move at once, so the buried
        batch-shrink becomes the only legal move and the loop is forced to try
        it."""
        if _escaped else
        rf"""At tenure **{tenure_slider.value}** the list is **too short**.
        It blocks some repeats, but the high-prior moves expire and return
        before the buried batch-shrink is ever the only option left, so the
        search stays stuck near Group A's floor (improvement **{_delta:+.4f}**).
        Slide the tenure up past **4** and watch it break free."""
    )

    mo.md(rf"""
    **What just happened.** The Tabu list blocked **{_t['blocked']}** proposals
    over 30 iterations — every one a move the loop had just tried. {_verdict}

    Notice *how* Tabu wins: not by understanding that the batch should shrink,
    but by **refusing to stand still**. Once it can no longer repeat the
    prior's favourites, the only legal move left is the one the prior avoided.
    The escape kicks in sharply at **tenure ≥ 4** — exactly the number of
    competing high-prior moves the list must hold simultaneously before the
    blind-spot move surfaces. Too little memory and the trap survives; this is
    the tabu list earning its keep.

    That is also Tabu's limit. It escapes *by exhaustion* — it stumbles into
    the right direction only after everything else is forbidden. It never
    **looks** for the under-explored dimension. The next two mechanisms do:
    §5's **multi-armed bandit** spends its iteration budget where uncertainty
    is highest (UCB over which parameter to perturb), and §6's **orthogonal
    exploration** forces dimensional diversity directly — both reaching the
    batch-shrink on purpose, not by running out of alternatives.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Mechanism 2 — Multi-Armed Bandit proposer

    Tabu escaped the trap, but *by exhaustion*: it only tried the batch-shrink
    once every higher-prior move was forbidden. It never **wanted** the
    under-explored direction — it ran out of alternatives. The second mechanism
    Level 2 generated (Group C, Repeat 2) goes after the blind spot on purpose.
    The paper calls it the **Multi-Scale Bandit Proposer**, borrowed from
    online learning: *"treats parameter selection as a multi-armed bandit,
    balancing exploration and exploitation across parameters."*

    Frame each candidate move as the **arm of a bandit**. Pulling an arm =
    trying that move and watching `val_bpb`. The reward is how much the move
    *improved* the best so far. A pure-greedy proposer always pulls the arm
    with the highest estimated reward — which, seeded by the LLM's prior, is the
    batch-**increase** arm. The bandit instead scores every arm with **UCB**
    (upper confidence bound):

    ```python
    ucb[i] = q[i] + c * sqrt(ln(t) / pulls[i])   # estimate  +  uncertainty bonus
    i      = argmax(ucb)                          # pull the most promising arm
    reward = max(0, best_val - val_bpb(candidate))
    q[i], pulls[i] = update(q[i], pulls[i], reward)
    ```

    Reading it symbol by symbol:

    | symbol | meaning | in our sandbox |
    | --- | --- | --- |
    | $i$ | which arm (candidate move) | one of the **5** moves in `FULL_MOVES` |
    | $q_i$ | running estimate of arm $i$'s mean reward | seeded by the prior `PRIOR_Q`: batch-↑ starts at $0.012$, batch-↓ at $0.001$ |
    | $\text{pulls}_i$ | times arm $i$ has been tried | starts at a **pseudo-count of 1**, not 0 |
    | $t$ | current iteration | $1 \ldots 30$ |
    | $c$ | exploration weight (the slider) | $0 \ldots 0.10$ |
    | $\text{reward}$ | improvement this move bought | $\max(0,\ \text{best\_val} - \texttt{val\_bpb})$ — $0$ if it didn't beat the best |

    The update rule `q[i] += (reward - q[i]) / pulls[i]` is just an incremental
    sample mean: each pull nudges $q_i$ toward the reward just seen. The bonus
    $c\sqrt{\ln t / \text{pulls}_i}$ is large when $\text{pulls}_i$ is small (an
    arm we've barely tried), creeps up with $\ln t$ as the run goes on, and
    **shrinks** every time that arm is pulled — so an arm nobody touches grows
    steadily more tempting until UCB finally selects it.

    Two constants carry the whole behaviour:

    - **The pseudo-count of 1.** If unpulled arms started at $\text{pulls}_i=0$
      the bonus would be infinite and *every* arm — batch-↓ included — would be
      tried once for free, even at $c=0$. Starting at $1$ makes an unpulled arm
      lean on its **prior** $q_i$ instead, so at $c=0$ the buried batch-↓
      (prior $0.001$) is never curious-worthy and the trap survives. That single
      choice is what makes the slider's $c=0$ end reproduce Group A exactly.
    - **The prior gap, $0.012$ vs $0.001$.** This is the LLM's bias written as
      numbers: it rates batch-*increase* about twelve times better than
      batch-*decrease* before seeing any data. The exploration bonus has to
      grow past that gap before the blind-spot arm wins — which is precisely
      why a larger $c$ (or more iterations) is needed for it to surface.

    The second term is the whole point. An arm that has been **pulled rarely**
    carries a large *uncertainty bonus* — the bandit is unsure about it, so it
    is worth a look. The batch-shrink arm starts with a low prior estimate
    `q`, but because nothing ever pulls it, its bonus keeps growing until UCB
    selects it *deliberately*. That single pull returns a big reward, and from
    then on the bandit **exploits** it down to the optimum.

    The knob `c` is the exploration weight. It exposes the classic tradeoff:

    - `c = 0` — no bonus, pure greedy. Identical trap to Group A: the
      batch-shrink is never curious-worthy, so it is never pulled.
    - **small `c`** — escapes, but discovers the blind spot *late* (it takes
      many iterations for the bonus to overcome the low prior).
    - **mid `c`** — the sweet spot: discovers early *and* still has budget left
      to exploit down to the optimum.
    - **large `c`** — over-curious: finds the blind spot early but keeps
      re-sampling losing arms instead of committing, so convergence slips.

    (The paper notes this Repeat *underperformed* its siblings — a reminder
    that a correctly injected mechanism still has to be a *good* mechanism;
    a mistuned bandit dithers. Slide `c` and watch it happen.)
    """)
    return


@app.cell(hide_code=True)
def _(BASE_CONFIG, FULL_MOVES, apply_move, np, val_bpb):
    # Prior reward estimate per move, in FULL_MOVES order. Mirrors the LLM's
    # prior: the batch-INCREASE arm looks best; the batch-SHRINK arm (last)
    # looks worst. Pseudo-count 1 so unpulled arms lean on the prior, not on
    # an infinite "never tried" spike — that is what lets c=0 stay trapped.
    PRIOR_Q = [0.012, 0.009, 0.007, 0.008, 0.001]

    def run_with_bandit(c_explore=0.02, n_iters=30):
        """The §1 loop with a UCB bandit choosing the move each iteration.
        Each move in FULL_MOVES is an arm; reward is the improvement it yields.
        High `c_explore` favours rarely-pulled arms (exploration)."""
        pulls = [1.0] * len(FULL_MOVES)        # pseudo-count from the prior
        q = list(PRIOR_Q)
        best = dict(BASE_CONFIG)
        best_val = val_bpb(best)
        trace, reach_opt, first_shrink = [], None, None
        for t in range(1, n_iters + 1):
            ucb = [q[i] + c_explore * np.sqrt(np.log(t + 1) / pulls[i])
                   for i in range(len(FULL_MOVES))]
            i = int(np.argmax(ucb))
            move = FULL_MOVES[i]
            cand = apply_move(best, move)
            v = val_bpb(cand)
            reward = max(0.0, best_val - v)
            accepted = v < best_val - 1e-12
            if accepted:
                best, best_val = cand, v
            pulls[i] += 1
            q[i] += (reward - q[i]) / pulls[i]
            if move == ("TOTAL_BATCH_SIZE", "x0.5") and first_shrink is None:
                first_shrink = t
            if reach_opt is None and best_val <= 0.8001:
                reach_opt = t
            trace.append({"iter": t, "param": move[0], "op": move[1],
                          "arm": i, "val_bpb": v, "best_val": best_val,
                          "accepted": accepted,
                          "batch": best["TOTAL_BATCH_SIZE"]})
        return {"trace": trace, "best": best, "best_val": best_val,
                "baseline": val_bpb(BASE_CONFIG),
                "pulls": [p - 1.0 for p in pulls],   # drop the pseudo-count
                "first_shrink": first_shrink, "reach_opt": reach_opt}

    return (run_with_bandit,)


@app.cell(hide_code=True)
def _(mo):
    explore_slider = mo.ui.slider(
        0.0, 0.10, value=0.02, step=0.005,
        label="exploration weight c  (0 = greedy, high = over-curious)")
    explore_slider
    return (explore_slider,)


@app.cell(hide_code=True)
def _(FULL_MOVES, explore_slider, group_a, np, plt, run_with_bandit):
    _c = explore_slider.value
    bandit_run = run_with_bandit(c_explore=_c, n_iters=30)

    def bandit_figure(ga, bd, c):
        ga_curve = np.array([r["best_val"] for r in ga["trace"]])
        it = np.array([r["iter"] for r in bd["trace"]])
        bd_curve = np.array([r["best_val"] for r in bd["trace"]])
        acc = np.array([r["accepted"] for r in bd["trace"]])
        tval = np.array([r["val_bpb"] for r in bd["trace"]])
        GREEN, BLUE, RED, GOLD = "#31a354", "#3182bd", "#e6550d", "#dca60d"
        OPT, escaped = 0.80, bd["best_val"] < 0.844

        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))

        # --- left: best-so-far curves, bandit vs Group A ---
        axL.step(it, ga_curve, where="post", color=BLUE, lw=1.8, ls="--",
                 label="Group A — greedy", zorder=2)
        axL.step(it, bd_curve, where="post", color=GREEN, lw=2.4,
                 label=f"bandit (c={c:g})", zorder=3)
        axL.scatter(it[acc], tval[acc], s=40, color=GREEN, ec="black", lw=.5,
                    zorder=4)
        axL.scatter(it[~acc], tval[~acc], s=16, color=RED, alpha=.4, zorder=4)
        axL.axhline(OPT, ls=":", color="#999", lw=1.3)
        axL.text(it[-1], OPT, " optimum", va="center", fontsize=8, color="#666")
        if bd["first_shrink"] is not None:
            xs = bd["first_shrink"]
            axL.axvline(xs, color=GOLD, lw=1.2, ls="-.", alpha=.8)
            axL.text(xs + .3, ga_curve[0], f"first batch↓\n@ iter {xs}",
                     fontsize=8, color="#9a7d0a", va="top")
        axL.set_xlabel("iteration")
        axL.set_ylabel("best val_bpb  (lower is better)")
        axL.set_title("Bandit targets the blind spot" if escaped
                      else "c=0 → greedy → still trapped",
                      fontsize=11, fontweight="bold")
        axL.legend(fontsize=8, loc="upper right")
        axL.grid(alpha=.25)

        # --- right: where the budget went (pull counts per arm) ---
        labels = ["BATCH ×2", "LR ×0.6", "HEAD ×2", "WD ×0.5", "BATCH ×0.5"]
        pulls = bd["pulls"]
        ypos = np.arange(len(labels))
        colors = ["#bdbdbd"] * len(labels)
        colors[FULL_MOVES.index(("TOTAL_BATCH_SIZE", "x0.5"))] = GOLD
        colors[0] = RED  # the prior's favourite (wrong-way) arm
        axR.barh(ypos, pulls, color=colors, ec="black", lw=.6)
        for y, p in zip(ypos, pulls):
            axR.text(p + .15, y, f"{int(p)}", va="center", fontsize=8.5)
        axR.set_yticks(ypos)
        axR.set_yticklabels(labels, fontsize=9)
        axR.invert_yaxis()
        axR.set_xlabel("times pulled (of 30)")
        axR.set_title("Budget spent on the buried arm" if escaped
                      else "Budget never reaches the buried arm",
                      fontsize=11, fontweight="bold")
        axR.text(0.97, 0.05, "gold = blind-spot arm\nred = prior's wrong-way arm",
                 transform=axR.transAxes, ha="right", va="bottom", fontsize=7.5,
                 color="#555", style="italic")
        axR.grid(alpha=.25, axis="x")
        fig.tight_layout()
        return fig

    bandit_figure(group_a, bandit_run, _c)
    return (bandit_run,)


@app.cell(hide_code=True)
def _(bandit_run, explore_slider, mo):
    _b = bandit_run
    _c = explore_slider.value
    _delta = _b["best_val"] - _b["baseline"]
    _shrink_pulls = int(_b["pulls"][-1])      # FULL_MOVES last arm = batch-shrink
    _escaped = _b["best_val"] < 0.844
    if _c == 0.0:
        _verdict = (
            r"""With `c = 0` the bonus vanishes and the bandit is pure greedy.
            The batch-shrink arm keeps its low prior estimate forever and is
            **never pulled** (0 times, right panel) — the same trap as Group A,
            reproduced exactly. Exploration *is* the mechanism here; remove it
            and you remove the escape.""")
    elif _b["reach_opt"] is not None:
        _verdict = (
            rf"""It reaches the **full optimum** ({_b['best_val']:.4f},
            **{_delta:+.4f}**) at iteration **{_b['reach_opt']}**, after first
            pulling the buried batch-shrink arm at iteration
            **{_b['first_shrink']}** — and then *exploiting* it
            **{_shrink_pulls}** times to drive the batch down to
            **{_b['best']['TOTAL_BATCH_SIZE']}**. Unlike Tabu, it did not wait
            to be forced; the uncertainty bonus made the blind spot the most
            attractive arm on its own.""")
    else:
        _verdict = (
            rf"""It does break out (batch down to
            **{_b['best']['TOTAL_BATCH_SIZE']}**, **{_delta:+.4f}**) but with
            `c = {_c:g}` it is **over-curious**: it found the batch-shrink at
            iteration **{_b['first_shrink']}** yet kept re-sampling losing arms
            instead of committing, so it never quite settles at the optimum
            inside 30 iterations. Dial `c` back toward 0.02.""")

    mo.md(rf"""
    **What just happened.** {_verdict}

    The right panel is the bandit's signature: it shows *where the 30-iteration
    budget went*. A greedy loop pours everything into the prior's wrong-way arm
    (red); the bandit instead reallocates pulls toward the high-uncertainty
    blind-spot arm (gold). That reallocation — spending budget where the model
    is *least sure*, not where it is *most confident* — is the mechanism, and
    it is exactly what the inner loop's prior cannot do on its own.

    Tabu and the bandit both attack the *same* failure (the prior's blind spot)
    from opposite ends: Tabu **forbids** the over-used directions, the bandit
    **rewards** the under-used ones. §6's **orthogonal exploration** takes a
    third angle — instead of reasoning about repeats or rewards, it forces each
    new proposal to move along a parameter dimension the search has *not* yet
    pushed on, guaranteeing coverage by construction.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Mechanism 3 — Orthogonal Exploration

    Tabu and the bandit both *reason about the search history* — repeats to
    forbid, rewards to chase. The third mechanism Level 2 generated (Group C,
    Repeat 3) doesn't reason about history at all. The paper calls it
    **Systematic Orthogonal Exploration**, drawn from **design of experiments**:
    *"forces the LLM to explore orthogonal parameter dimensions, preventing
    over-focus on a single parameter."*

    The idea is a screening design. Instead of asking *"what looks best right
    now?"*, lay down a fixed schedule that probes **every factor, in both
    directions**, rotating so that no two consecutive probes touch the same
    axis (that orthogonality is the whole name):

    ```python
    schedule = [down(f) for f in factors] + [up(f) for f in factors]
    move = schedule[t % len(schedule)]   # round-robin — consecutive probes on different axes
    # then the ordinary Level-1 rule: keep if better, restart from best
    ```

    Because the schedule contains the **down** probe of *every* factor, it
    necessarily tries shrinking `TOTAL_BATCH_SIZE` — not because it suspects the
    batch is too big, but because *systematic coverage leaves nothing untried.*
    Tabu reaches the blind spot **by exhaustion**, the bandit **by curiosity**,
    orthogonal exploration **by construction**.

    That guarantee has one precondition: the design must actually *include* the
    factor that hides the win. A screening design under a tight budget drops its
    lowest-priority factors first — and the prior ranks the *batch-reduction*
    hypothesis dead last. The slider below is exactly that budget: how many
    factors the design can afford to sweep, added in prior order
    (`LR`, `WEIGHT_DECAY`, `HEAD_DIM`, then — last — `TOTAL_BATCH_SIZE`).

    Watch the coverage map on the right: at low budget whole rows stay blank
    (untouched dimensions), and the batch row is the last to light up. The
    payoff appears the instant it does.
    """)
    return


@app.cell(hide_code=True)
def _(BASE_CONFIG, apply_move, val_bpb):
    # Factors in the prior's exploration order; the batch-reduction hypothesis
    # ranks lowest, so a budget-limited screening design adds it LAST.
    ORTH_FACTORS = ["LR", "WEIGHT_DECAY", "HEAD_DIM", "TOTAL_BATCH_SIZE"]
    # Both-direction probes per factor: (first/'down' or effect-seeking, other).
    ORTH_PROBES = {
        "LR": [("LR", "x0.6"), ("LR", "x2")],
        "WEIGHT_DECAY": [("WEIGHT_DECAY", "x0.5"), ("WEIGHT_DECAY", "x2")],
        "HEAD_DIM": [("HEAD_DIM", "x2"), ("HEAD_DIM", "x0.5")],
        "TOTAL_BATCH_SIZE": [("TOTAL_BATCH_SIZE", "x0.5"), ("TOTAL_BATCH_SIZE", "x2")],
    }

    def run_with_orthogonal(n_dims=4, n_iters=30):
        """The §1 loop driven by a fixed orthogonal screening schedule rather
        than a prior-ranked proposer. It sweeps the first `n_dims` factors in
        both directions, round-robin, so consecutive probes hit different axes.
        Coverage is guaranteed — *if* the schedule includes the right factor."""
        factors = ORTH_FACTORS[:n_dims]
        schedule = ([ORTH_PROBES[f][0] for f in factors]
                    + [ORTH_PROBES[f][1] for f in factors])
        best = dict(BASE_CONFIG)
        best_val = val_bpb(best)
        trace, first_shrink, reach_opt = [], None, None
        for t in range(1, n_iters + 1):
            move = schedule[(t - 1) % len(schedule)]
            cand = apply_move(best, move)
            v = val_bpb(cand)
            accepted = v < best_val - 1e-12
            if accepted:
                best, best_val = cand, v
            if (move == ("TOTAL_BATCH_SIZE", "x0.5") and accepted
                    and first_shrink is None):
                first_shrink = t
            if reach_opt is None and best_val <= 0.8001:
                reach_opt = t
            trace.append({"iter": t, "param": move[0], "op": move[1],
                          "down": move[1] in ("x0.6", "x0.5"),
                          "best_val": best_val, "accepted": accepted,
                          "batch": best["TOTAL_BATCH_SIZE"]})
        return {"trace": trace, "best": best, "best_val": best_val,
                "baseline": val_bpb(BASE_CONFIG),
                "factors": factors, "first_shrink": first_shrink,
                "reach_opt": reach_opt}

    return ORTH_FACTORS, run_with_orthogonal


@app.cell(hide_code=True)
def _(mo):
    orth_dims_slider = mo.ui.slider(
        1, 4, value=4, step=1,
        label="factors the design sweeps  (added in prior order; batch last)")
    orth_dims_slider
    return (orth_dims_slider,)


@app.cell(hide_code=True)
def _(ORTH_FACTORS, group_a, np, orth_dims_slider, plt, run_with_orthogonal):
    _nd = orth_dims_slider.value
    orth_run = run_with_orthogonal(n_dims=_nd, n_iters=30)

    def orth_figure(ga, og, n_dims):
        ga_curve = np.array([r["best_val"] for r in ga["trace"]])
        it = np.array([r["iter"] for r in og["trace"]])
        og_curve = np.array([r["best_val"] for r in og["trace"]])
        PURPLE, BLUE, GREEN, GREY, GOLD = ("#756bb1", "#3182bd", "#31a354",
                                           "#cccccc", "#dca60d")
        OPT, escaped = 0.80, og["best_val"] < 0.844

        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4),
                                       gridspec_kw={"width_ratios": [1, 1.15]})

        # --- left: best-so-far curve vs Group A ---
        axL.step(it, ga_curve, where="post", color=BLUE, lw=1.8, ls="--",
                 label="Group A — greedy", zorder=2)
        axL.step(it, og_curve, where="post", color=PURPLE, lw=2.4,
                 label=f"orthogonal ({n_dims} factors)", zorder=3)
        axL.axhline(OPT, ls=":", color="#999", lw=1.3)
        axL.text(it[-1], OPT, " optimum", va="center", fontsize=8, color="#666")
        if og["first_shrink"] is not None:
            xs = og["first_shrink"]
            axL.axvline(xs, color=GOLD, lw=1.2, ls="-.", alpha=.8)
            axL.text(xs + .3, ga_curve[0], f"first batch↓\n@ iter {xs}",
                     fontsize=8, color="#9a7d0a", va="top")
        axL.set_xlabel("iteration")
        axL.set_ylabel("best val_bpb  (lower is better)")
        axL.set_title("Coverage reaches the batch → optimum" if escaped
                      else "Batch factor not covered → trapped",
                      fontsize=11, fontweight="bold")
        axL.legend(fontsize=8, loc="upper right")
        axL.grid(alpha=.25)

        # --- right: the coverage map — which axis each probe touched ---
        rows = ORTH_FACTORS
        rowlabel = {"LR": "LR", "WEIGHT_DECAY": "WD", "HEAD_DIM": "HEAD",
                    "TOTAL_BATCH_SIZE": "BATCH"}
        ypos = {f: i for i, f in enumerate(rows)}
        for r in og["trace"]:
            y = ypos[r["param"]]
            mk = "v" if r["down"] else "^"
            col = GREEN if r["accepted"] else GREY
            axR.scatter(r["iter"], y, marker=mk, s=70, color=col,
                        ec="black", lw=.4, zorder=3)
        # shade the rows the design never covers
        for f, y in ypos.items():
            if f not in og["factors"]:
                axR.axhspan(y - .42, y + .42, color="#f4f4f4", zorder=0)
                axR.text(it[-1] / 2, y, "dimension never probed", ha="center",
                         va="center", fontsize=8, color="#aaaaaa", style="italic")
        # highlight the batch row
        yb = ypos["TOTAL_BATCH_SIZE"]
        axR.axhspan(yb - .46, yb + .46, color=GOLD, alpha=.12, zorder=0)
        axR.set_yticks(range(len(rows)))
        axR.set_yticklabels([rowlabel[f] for f in rows])
        axR.set_ylim(-.6, len(rows) - .4)
        axR.invert_yaxis()
        axR.set_xlabel("iteration")
        axR.set_title("Coverage map  (▼ down-probe, ▲ up-probe)",
                      fontsize=11, fontweight="bold")
        axR.text(0.98, 0.02, "green = kept · grey = discarded",
                 transform=axR.transAxes, ha="right", va="bottom",
                 fontsize=7.5, color="#555", style="italic")
        axR.grid(alpha=.2, axis="x")
        fig.tight_layout()
        return fig

    orth_figure(group_a, orth_run, _nd)
    return (orth_run,)


@app.cell(hide_code=True)
def _(mo, orth_dims_slider, orth_run):
    _o = orth_run
    _nd = orth_dims_slider.value
    _delta = _o["best_val"] - _o["baseline"]
    _covers_batch = "TOTAL_BATCH_SIZE" in _o["factors"]
    if _covers_batch:
        _verdict = (
            rf"""With **{_nd}** factors the design covers the batch dimension,
            so its **down**-probe is on the schedule. It first lands an accepted
            batch shrink at iteration **{_o['first_shrink']}** and then keeps
            re-applying it every cycle, walking the batch down to
            **{_o['best']['TOTAL_BATCH_SIZE']}** and reaching the optimum
            (**{_delta:+.4f}**) at iteration **{_o['reach_opt']}**. Notice it
            never *decided* the batch was the answer — the schedule simply
            included that probe and the keep-if-better rule did the rest.""")
    elif _nd == 3:
        _verdict = (
            rf"""**{_nd}** factors covers `LR`, `WEIGHT_DECAY` and `HEAD_DIM` —
            and stalls at **{_delta:+.4f}**, no better than the 2-factor run.
            The extra coverage went to `HEAD_DIM`, the **no-effect** factor:
            the map shows it dutifully probed (grey ▲▼, all discarded) while the
            batch row stays blank. Coverage is only worth the budget if it
            reaches a dimension that *matters*.""")
    else:
        _verdict = (
            rf"""**{_nd}** factor(s) leaves whole dimensions blank in the map —
            including the batch row. The schedule never contains a batch-down
            probe, so by construction it cannot find the win; it captures only
            the small `LR`/`WEIGHT_DECAY` gains (**{_delta:+.4f}**), right back
            at Group A's floor.""")

    mo.md(rf"""
    **What just happened.** {_verdict}

    This is the cleanest of the three mechanisms to reason about: it carries no
    state and chases no signal, so its success is *purely* a property of whether
    the schedule covers the right axis. That also makes its failure mode the
    sharpest — slide down to 3 factors and the batch row goes dark, the curve
    snaps back to Group A's floor, and the "wasted on `HEAD_DIM`" case shows
    that *blind* coverage isn't enough; you have to cover the dimension that
    hides the payoff.

    We now have three injected mechanisms, each from a different domain
    (combinatorial optimization, online learning, design of experiments), each
    escaping the same prior-trap a different way. §7 puts them side by side and
    reproduces the paper's headline **four-group ablation** — Group A (inner
    loop alone) versus the mechanism-equipped runs — to see the ≈5× gap emerge
    on one plot.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. The four-group ablation

    We have three mechanisms, each escaping the prior-trap a different way. The
    paper's headline experiment isolates *what they're worth* with a clean
    **four-group ablation** — a $2\times2$ over "is Level 1.5 on?" and "is
    Level 2 on?", everything else (model, GPU, 300 s budget, 30 iterations,
    baseline `train.py`) held constant:

    | Group | Levels active | Level 1.5? | Level 2? | what it isolates |
    | --- | --- | :---: | :---: | --- |
    | **A** | 1 | ✗ | ✗ | pure autoresearch (the control) |
    | **B** | 1 + 1.5 | ✓ | ✗ | outer **strategy** tuning, no new mechanisms |
    | **C** | 1 + 1.5 + 2 | ✓ | ✓ | full bilevel |
    | **D** | 1 + 2 | ✗ | ✓ | mechanisms **without** strategy enrichment |

    Each group is run for **3 repeats**. Level 2 fires twice per run, at
    **iteration 10 and 20** (the dashed lines below) — each time it researches
    and injects a mechanism, which then drives the remaining iterations. The
    metric is $\Delta = \text{best} - \text{baseline}$ `val_bpb` (more negative
    is better).

    The four hypotheses the design tests:

    - **H1 — does strategy tuning alone help? (B > A)** The paper finds *no*:
      Level 1.5 redirects the search but, without new mechanisms, can't reach
      the batch-shrink. B even comes out slightly *worse* and noisier than A.
    - **H2 — do mechanisms help? (C > B)** *Yes* — this is the 5× result.
    - **H3 — does Level 2 really generate working mechanisms?** *Yes* — three
      distinct domains, injected and active (we built them in §4–§6).
    - **H4 — is Level 1.5 necessary? (D ≈ C?)** *Inconclusive* — D's mechanisms
      sometimes fail to inject, and with only 3 repeats the noise is too large
      to separate C and D cleanly.

    Our sandbox reproduces the *structure* of this experiment: Groups A/B stay
    near the greedy floor, Groups C/D inject a mechanism at iters 10/20 whose
    quality varies per repeat (a strong Tabu/orthogonal run, a mistuned bandit,
    or an injection that fails import-validation and reverts). Drag the
    **repeats** slider and re-roll the seeds — at 3 repeats the conclusion is
    genuinely unstable; that instability *is* one of the paper's findings.
    """)
    return


@app.cell(hide_code=True)
def _(np):
    BASELINE_BPB = 0.8575

    def simulate_repeat(group, rng, n_iters=30):
        """One repeat's running-min val_bpb curve. All groups share the greedy
        Level-1 floor; Groups C/D additionally inject a mechanism at iters
        10 and 20 whose quality (strong / weak / failed-import) varies by draw.
        An injected mechanism can never do worse than greedy (keep-if-better)."""
        base = BASELINE_BPB + rng.normal(0, 0.0008)
        # --- Level 1 greedy floor (Group B's 1.5 sometimes wastes early iters) ---
        if group == "B" and rng.random() < 0.40:
            greedy_floor = base - abs(rng.normal(0.002, 0.0015))
        else:
            greedy_floor = base - rng.normal(0.0118, 0.0010)

        curve = np.full(n_iters, base, float)
        curve[0] = base - 0.0025                  # first small LR win
        curve[1:] = min(curve[0], greedy_floor)

        mech = None
        if group in ("C", "D"):
            # C's enriched trace yields better mechanisms than bare D.
            p = [0.75, 0.18, 0.07] if group == "C" else [0.50, 0.18, 0.32]
            mech = rng.choice(["strong", "weak", "fail"], p=p)
            if mech == "strong":
                target = base - rng.uniform(0.050, 0.0575)     # near optimum
            elif mech == "weak":
                target = base - rng.uniform(0.009, 0.013)       # mistuned bandit
            else:
                target = greedy_floor                           # import failed → revert
            target = min(target, greedy_floor)                  # never worse than greedy
            if mech in ("strong", "weak"):
                mid = greedy_floor + 0.55 * (target - greedy_floor)
                for t in range(9, 18):                          # L2 event @ iter 10
                    f = (t - 9) / 8.0
                    curve[t] = min(curve[t], greedy_floor + f * (mid - greedy_floor))
                for t in range(18, n_iters):                    # L2 event @ iter 20
                    f = min(1.0, max(0.0, (t - 19) / 8.0))
                    curve[t] = min(curve[t], mid + f * (target - mid))

        curve = np.minimum.accumulate(curve)
        return {"curve": curve, "base": base, "delta": curve[-1] - base,
                "mech": mech}

    def run_ablation(n_repeats=3, seed=0, n_iters=30):
        rng = np.random.default_rng(seed)
        groups = {}
        for g in ["A", "B", "C", "D"]:
            reps = [simulate_repeat(g, rng, n_iters) for _ in range(n_repeats)]
            deltas = np.array([r["delta"] for r in reps])
            groups[g] = {"reps": reps, "deltas": deltas,
                         "mean": float(deltas.mean()),
                         "std": float(deltas.std())}
        return groups

    return BASELINE_BPB, run_ablation


@app.cell(hide_code=True)
def _(mo):
    repeats_slider = mo.ui.slider(
        3, 12, value=3, step=1, label="repeats per group")
    reroll = mo.ui.button(value=0, on_click=lambda v: v + 1, label="🎲 re-roll seeds")
    mo.hstack([repeats_slider, reroll], justify="start", gap=2)
    return repeats_slider, reroll


@app.cell(hide_code=True)
def _(BASELINE_BPB, np, plt, repeats_slider, reroll, run_ablation):
    _n = repeats_slider.value
    _seed = reroll.value
    ablation = run_ablation(n_repeats=_n, seed=_seed)

    COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728"}
    LABELS = {"A": "A (L1)", "B": "B (L1+1.5)", "C": "C (L1+1.5+2)",
              "D": "D (L1+2)"}

    def ablation_figure(ab, n):
        it = np.arange(1, 31)
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 4.6),
                                       gridspec_kw={"width_ratios": [1.45, 1]})

        # --- left: Figure-4 analog, running-min curves ---
        for g in ["A", "B", "C", "D"]:
            for r in ab[g]["reps"]:
                axL.plot(it, r["curve"], color=COLORS[g], lw=0.7, alpha=0.22,
                         zorder=2)
            mean_curve = np.mean([r["curve"] for r in ab[g]["reps"]], axis=0)
            axL.plot(it, mean_curve, color=COLORS[g], lw=2.6, zorder=3,
                     label=LABELS[g])
        for x in (10, 20):
            axL.axvline(x, ls="--", color="#888", lw=1.1, zorder=1)
            axL.text(x, BASELINE_BPB + 0.001, "L2", ha="center", va="bottom",
                     fontsize=8, color="#666")
        axL.axhline(0.80, ls=":", color="#999", lw=1.1)
        axL.text(30, 0.80, " optimum", va="center", fontsize=8, color="#666")
        axL.set_xlabel("iteration")
        axL.set_ylabel("best val_bpb (running min)")
        axL.set_title(f"Running-min val_bpb  ({n} repeats × 4 groups)",
                      fontsize=11, fontweight="bold")
        axL.legend(fontsize=8, loc="upper right")
        axL.grid(alpha=.25)

        # --- right: Table-2 analog, mean Δ with error bars ---
        gs = ["A", "B", "C", "D"]
        means = [ab[g]["mean"] for g in gs]
        stds = [ab[g]["std"] for g in gs]
        xpos = np.arange(len(gs))
        axR.bar(xpos, means, yerr=stds, capsize=5,
                color=[COLORS[g] for g in gs], edgecolor="black", lw=.7,
                error_kw={"ecolor": "#333", "lw": 1.2})
        for x, m in zip(xpos, means):
            axR.text(x, m - 0.0015, f"{m:+.3f}", ha="center", va="top",
                     fontsize=8.5, fontweight="bold")
        ratio = ab["C"]["mean"] / ab["A"]["mean"] if ab["A"]["mean"] else 0
        axR.annotate(f"C ≈ {ratio:.1f}× A",
                     xy=(2, ab["C"]["mean"] + stds[2]),
                     xytext=(0.35, ab["C"]["mean"] + stds[2] - 0.004),
                     fontsize=9.5, color="#2ca02c", fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))
        axR.axhline(0, color="black", lw=.8)
        axR.set_xticks(xpos)
        axR.set_xticklabels(gs)
        axR.set_ylabel("Δ val_bpb  (mean ± std, lower better)")
        axR.set_title("Improvement by group", fontsize=11, fontweight="bold")
        axR.grid(alpha=.25, axis="y")
        fig.tight_layout()
        return fig

    ablation_figure(ablation, _n)
    return (ablation,)


@app.cell(hide_code=True)
def _(ablation, mo, repeats_slider):
    _ab = ablation
    _n = repeats_slider.value
    _mean = {g: _ab[g]["mean"] for g in "ABCD"}
    _std = {g: _ab[g]["std"] for g in "ABCD"}
    _ca = _mean["C"] / _mean["A"] if _mean["A"] else 0
    _cb = _mean["C"] / _mean["B"] if _mean["B"] else 0
    _c_beats_d = _mean["C"] <= _mean["D"]      # more negative = better
    _b_beats_a = _mean["B"] <= _mean["A"]

    _h4 = (
        rf"""At **{_n}** repeats, C ({_mean['C']:+.3f}) does edge out D
        ({_mean['D']:+.3f}) here — but look at the error bars: ±{_std['C']:.3f}
        and ±{_std['D']:.3f}. They overlap heavily."""
        if _c_beats_d else
        rf"""At **{_n}** repeats, **D actually beat C** this draw
        ({_mean['D']:+.3f} vs {_mean['C']:+.3f}) — a clean illustration of H4
        being *inconclusive*. Re-roll the seeds or push the repeats up and the
        ordering flips back."""
    )

    mo.md(rf"""
    **Reading the result.** In this run:

    | Group | Δ mean ± std | vs paper (Table 2) |
    | --- | --- | --- |
    | A (L1) | **{_mean['A']:+.3f} ± {_std['A']:.3f}** | $-0.009 \pm 0.002$ |
    | B (L1+1.5) | **{_mean['B']:+.3f} ± {_std['B']:.3f}** | $-0.006 \pm 0.006$ |
    | C (L1+1.5+2) | **{_mean['C']:+.3f} ± {_std['C']:.3f}** | $-0.045 \pm 0.030$ |
    | D (L1+2) | **{_mean['D']:+.3f} ± {_std['D']:.3f}** | $-0.034 \pm 0.031$ |

    **H1 (B > A):** {"not supported — B is no better than A" if not _b_beats_a
    else "B edged A this draw, but it's within noise"}, exactly as the paper
    reports. Strategy tuning redistributes the search but never unlocks a new
    direction.

    **H2 (C > B):** supported and decisive — Group C improves
    **{_ca:.1f}×** over A and **{_cb:.1f}×** over B here (the paper reports
    $5\times$ and $7.5\times$). The mechanisms are the whole story: every drop
    in the left panel happens *after* an L2 line, when an injected Tabu /
    bandit / orthogonal mechanism starts driving the batch down.

    **H4 (D ≈ C):** {_h4} With $n=3$ the paper couldn't separate them either —
    its Group C std was 67% of its mean. **This is the limitation made
    interactive:** slide repeats from 3 → 12 and watch the group means stop
    crossing and settle into A ≈ B ≪ D < C. The conclusion you'd draw at $n=3$
    is not the one that survives more data.

    §8 zooms into *why* every one of those drops is the **same** move — the
    `TOTAL_BATCH_SIZE` reduction the prior buried — and §9 opens up the Level 2
    research session that wrote the mechanisms in the first place.
    """)
    return


if __name__ == "__main__":
    app.run()
