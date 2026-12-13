# Handoff and next steps (2026-12-13)

For the next agent: what has been measured, what the user decided, what is proposed but not yet approved, and where everything lives. Results with evidence: [GEN-018](../results/GEN-018-eagle3-headroom-long-horizon-refresh.md). Per-run details: the READMEs in `docs/experiments/results/benchmarks/2026-11-30-headroom`, `2026-12-01-long-headroom`, `2026-12-02-long-headroom-r2`, `2026-12-02-generator-architecture`, `2026-12-08-eagle3-refresh`. Repo rules in `AGENTS.md` apply: pass `--provenance-dir` to `scripts/launch_vllm.py`, keep Markdown records as the working documentation, and touch `reporting/` (LaTeX) only when the user asks.

## Where we are in one paragraph

Generators write about one LoRA per domain. A LoRA trained on long thinking answers (the long-data LoRA) gives most of the long-answer gain (+0.17 τ overall, +0.68 at 16K over the short-data LoRA). A LoRA fitted on an answer's own earlier tokens (own-past LoRA) adds about +0.059 τ more (+0.08 to +0.09 at 8–12K), and TTS reaches 60–90% of that with gradient steps. Domain/phase routing and borrowing another answer's LoRA give nothing, so that gain is private to each answer. With a rank-16 dynamic pair the writer can store per-sample adapters (τ 3.81 vs 3.28 for a shared LoRA at N=64), but generators trained on long data equal a blind generator on held-out answers, four collapse fixes did not break domain routing, and in the joint run the output head takes about 90% of the loss drop and the encoder about 1%. Conclusion so far: the bottleneck is how the generator learns, not what it can hold.

## Decisions already made with the user

- EAGLE3 only. Generator input comparison limited to last token and UltraBERT-150M windows (512 / 1,024 / 2,048 tokens) on the big generator; TTS as a LoRA rank sweep (16, 32, 64, 128) with no refresh-period sweep; no hybrids, no OOD data, one seed, no cost or serving measurement (benchmark plan, 7 Dec).
- The 8 Dec run dropped the generator group, TTS, 3b (overfitting) and 3c (input controls); it added the D4 and D16 routers. Those dropped arms are still open.
- Plain names are used in all written material (mapping in GEN-018); keep run-folder code names only where they are file names.
- Results are teacher-forced τ; say so wherever numbers are quoted.

## Proposed, not yet approved or run

Ordered by cost. Ask the user before spending GPU time.

1. **Input-sufficiency check (no training).** Fit a linear map from each candidate input to the own-past LoRA edit on held-out cuts and report the share of the edit explained: last-token states, UltraBERT 2,048 window, and the loss gradient of the long-data LoRA on the prefix (one backward pass per refresh). Needs features plus the saved oracle LoRAs of the 8 Dec run (`oracle` stage of `scripts/refresh_bench/run.py`). If nothing explains the edit, the gain cannot be predicted from these inputs and TTS-style steps are the honest answer. If only the gradient does, a gradient-reading generator is the arm.
2. **128-answer overfitting with gradient-flow logging (benchmark 3b).** Generators on each input, free codes, one shared LoRA and a shuffled-input run on the same 128 cut rows, `DynamicsLogger` on: loss-change allocation per component, update ratio, gradient share, condition rank and domain accuracy every 100 updates. Starvation looks like the shared LoRA fitting as well as the generator while the encoder's share stays near 1%. Use lr 1e-4 (3 of 8 rank-16 runs diverged at 3e-4). `scripts/refresh_bench/run.py --stages overfit` exists.
3. **Batch centering (from the ZeroKV agent's fix for the same kind of collapse).** Replace the reader output c by (c − batch mean) / rms(c − batch mean) so a generic adapter cannot pass through the dynamic path; keep the generic adapter in the static LoRA. Details that decide whether it works here:
   - The decoder and head biases are answer-independent, so centering c alone is not enough: also subtract the batch mean of the head output (the dynamic part must average to zero over a batch). Add a learnable output scale that starts small.
   - Use a running mean at inference (no batch).
   - Start with plain batch centering. Domain-wise or domain × phase-wise centering is optional: domain and phase routing gave nothing.
   - Evaluate the way ZeroKV does: own input, shuffled input, blind input, neighbour at a different position; headline is the gap shuffled − own.
   - Cheapest test: item 2 with and without centering; only continue if the encoder's share of the loss drop rises clearly above about 1%.
4. **RL with the own-past LoRAs (aim: pass the own-past LoRA and activate the encoder).** The own-past LoRA is a gradient fit on the past; a generator trained across answers sees the next window in training and can in principle beat it. Staged design:
   - S0: static path frozen at the long-data LoRA, dynamic part centered (item 3), usual loss on the next window.
   - S1: warm start by imitating the own-past LoRA's behaviour (KL between drafter logits with the generated adapter and with the own-past LoRA on the next window). Do not match LoRA weights: many (A, B) pairs give the same ΔW.
   - S2: freeze the writer, train the encoder with a group-relative reward: sample K (about 8) conditions c ~ N(μ(x), σ²) per window, generate K adapters, reward = accepted tokens on the next window, advantage = reward minus the mean over that window's K samples (shared gains cancel, only answer-specific signal reaches the encoder through ∂μ/∂θ). Add the own-past LoRA as an extra group member so samples are positive only when they beat it. Tune σ; the per-window signal is a fraction of 0.059 τ, so use accepted-token totals and enough samples.
   - Needs an oracle bank over training cuts (not only the 90 test answers): time one 20-step fit first, then size the bank.
5. **Open controls from earlier rounds:** shuffled-input control (O4) with the rank-16 pair; free codes at N=512 with updates scaled so each code gets about as many steps as at N=64; a condition-size sweep (c = 8–128) once the writer is not the limit; the same-data comparison of the big generator against the core + rank-16 generator.
6. **Still dropped from the 7 Dec plan:** TTS rank sweep on EAGLE3 (the benchmark script has `ttscal` and `tts` stages), generators on UltraBERT inputs (stage `train`), input controls (null, shuffled, neighbour).

## How to run things

- Code: `src/speculators/generator/{headroom,refresh_bench,compact,dynamics,model}.py`; scripts `scripts/headroom/` (wave 1) and `scripts/refresh_bench/` (8 Dec; stages listed in the `run.py` docstring; HF Jobs wrapper `scripts/refresh_bench/hf/launch.sh JOB [FLAVOR] [TIMEOUT]`, which clones the repo at `RB_SHA`, so the commit must be pushed). Tests: `tests/unit/generator/test_{headroom,refresh_bench,compact_generators}.py`.
- Compute: the 8 Dec run used HF Jobs `rtx-pro-6000` (96 GB), image `vllm/vllm-openai:v0.31.0`, about 7 GPU-hours. Wave 1 used one Colab G4; no Colab VM is running now. The old Colab CU balance (about 55 in November) is not tracked here.
- Secrets live outside the repo and are never committed or printed: `HF_TOKEN` (compute account), `THINK_HF_TOKEN` (read access to the thinking release), `SHORT_HF_TOKEN`, `WANDB_API_KEY`. Ask the user for them. The token the user gave for the report repos is scoped to those repos only.
- wandb project for the 8 Dec run: `eagle3-refresh-bench`. Next-arms dynamics: `eagle3-generator-next-arms`.

## Known pitfalls

- Frozen factors have no grad_fn: skip them when back-propagating generated adapters (fixed in `9e0b22f`).
- Warm-up must be about 100 updates; a 50-update pilot diverged (grad norm above 2,000).
- Hub storage: private model repos filled up; next-arms checkpoints are in public repos or a directory backup (`SPECULATORS_CHECKPOINT_BACKUP_DIR`).
- Long-answer training does not fit a 40 GB card with the full context. The 8 Dec run used a 96 GB card with full context and kept only span-only logits (logits on the loss span; `7fb90be`, after an OOM in the fused loss). The 40 GB workarounds (6,144-token input cap, generator AdamW and dynamics snapshots on the CPU, overfit kinds trained one at a time) were removed in `35550e8` and can be recovered from `aeac238`, `d6b1322`, `6c7354a`, `cf8c3f7` if a small GPU is needed.
- Do not compare numbers across runs without checking the row set and baseline: wave-1 sweeps (48 and 96 answers) and the 8 Dec benchmark (577 answers, 90-answer paired subset) differ.
- The refresh-dyn16 and several generator checkpoints from wave 1 were not archived; generators from that round must be retrained.

## Related work by the DFlash team (same project, other drafter)

Reports (private HF datasets): `erdem-erdem/dyn-spec-reports-for-dec-first-meeting` (10-day bundle: pages, reports, per-experiment records, job and commit logs) and `erdem-erdem/dyn-spec-reports` (TTS comparison, refresh generators). Thinking data: `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1` (release `t0001-nemotron-100k`, 100K Qwen3-8B thinking answers; the release the 8 Dec benchmark reads). Findings that shaped the plan: refreshing generators add +0.13 to +0.22 τ over a static LoRA trained on the same long data (100K answers, one epoch); most of that gain survives a neighbouring answer's condition at the same position (68–83%), so much of it is position or phase; an averaged window identifies its own answer (top-1 0.84–0.94) and the last-token state does not (0.04–0.08), yet window and last-token generators end equal once refreshed; with 100K answers a static LoRA on long data already beats TTS. Our EAGLE3 generators were trained on 1,117 long answers: the difference may be data scale, which none of our runs has tested.

## Artifacts (claude.ai; private unless shared)

- Beyond Domain Routing (plan, results of waves 1 and 2, comments): https://claude.ai/artifact/4Hc2kByUZp3RxEFwKTUwJ6 — source copy `docs/experiments/plans/2026-12-02-beyond-domain-routing.html` (version 15, 2 Dec)
- EAGLE3 Refresh Benchmark (brief for the executing agent; the live page also has section 7 with the 8 Dec results): https://claude.ai/artifact/6E7oHN3FvwvoWf9vRZkUmo — the repo copy `docs/experiments/plans/2026-12-07-eagle3-refresh-benchmark.html` is the plan only; the 8 Dec results are in `docs/experiments/results/benchmarks/2026-12-08-eagle3-refresh/` and GEN-018
- What Two Waves Taught Us (question cards, interactive figures): https://claude.ai/artifact/Sq7gN8t1DfiKcQqpSc1qCX — source `docs/experiments/presentations/2026-12-13-two-waves/summary-page.html`
- Two Waves Deck (click-through story in eight questions, dates per slide): https://claude.ai/artifact/5RVjaRxR293AWhw4gS74Ye — standalone copy `docs/experiments/presentations/2026-12-13-two-waves/deck.html` (open in a browser; click or arrow keys)
- DFlash backbone study (other team): https://claude.ai/artifact/QAQ517RYbo36kNWMPdhstj

The "Beyond Domain Routing" page still opens with the refresh-generator framing of 2 Dec and keeps its original plan sections; its results sections were extended by several agents. Treat GEN-018 as the consolidated reading.
