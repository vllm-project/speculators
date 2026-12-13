# GEN-018 — EAGLE3 headroom, long-horizon and refresh benchmark (two waves)

## Record

- Observation dates: 2026-11-30 (headroom), 2026-12-01 → 02 (long thinking answers, collapse fixes, capacity), 2026-12-08 (refresh benchmark)
- Status: preliminary; one seed per arm, teacher-forced τ, no serving measurement
- Evidence: exported records and summaries under `benchmarks/` (listed per question below); every run folder has its own README with setup and provenance
- Related: [handoff and next steps](../plans/2026-12-13-handoff-and-next-steps.md), [benchmark plan](../plans/2026-12-07-eagle3-refresh-benchmark.html), earlier next-arms dynamics (R01–R09, `scripts/next_arms/`)

## Question and hypothesis

Generators that write a per-prompt LoRA for the EAGLE3 drafter collapse to about one adapter per domain (also on DFlash). Hypothesis tested in two waves: there is acceptance gain beyond domain routing, mostly late in long answers and from the answer itself, and a generator can capture it without gradient steps (the goal Test-Time Speculation, arXiv 2605.09329, sets with gradient steps).

## Names used in this record

| Name | What it is | Code names in run folders |
| --- | --- | --- |
| No adapter | drafter as released (`RedHatAI/Qwen3-8B-speculator.eagle3`) | base, F1 |
| Short-data LoRA | static rank-32 LoRA, short thinking-off answers (`azeeer/eagle3-nextarms-r01`, step 1500, sha256 `e71926435e6de90c634e703ff49ffb9e051eb8874327b11e6a063e04f741290d`) | R01, F2 |
| Long-data LoRA | the short-data LoRA trained further on long thinking-on answers | static-long, `static:long`, `static:big` (more rows/updates), F3 (8 Dec: 1,000 updates, 16,000 cut rows) |
| Long + short mix LoRA | the same, half long and half short rows | `static:mix` |
| Domain LoRAs | 4 adapters picked by true domain | D4 |
| Domain × phase LoRAs | 16 adapters picked by domain and answer phase (cuts 0 / 1K / 4K / 8K+) | D16 |
| Own-past LoRA | LoRA fitted (20 steps, lr 1e-4) on the answer's own tokens [0, c), scored on [c, c+512); the per-answer reference | prefix oracle |
| Same-window LoRA | fitted on the scored window itself; memorises, not a ceiling | hindsight oracle |
| Borrowed LoRA | another answer's own-past LoRA (nearest by a representation, or random) | transfer |
| Prompt-reading / answer-reading / blind generator | compact generator reading the prompt's last token / the answer so far's last token / a constant | `gen:prompt`, `gen:prefix`, `gen:null` |
| Core | frozen B,A with a generated 32×32 mixing matrix: ΔW = B(I+M(x))A | M1, `kind="core"` |
| Rank-16 pair | extra generated LoRA of rank 16 concatenated to the frozen factors | `dynamic_rank=16`, "dyn16" |
| TTS | Test-Time Speculation: gradient steps on the drafter while it generates | `tts_full`, "TTS-style" when approximated by fixed chunks |

τ = 1 + a₀ + a₁ + a₂ with cumulative full-sequence acceptance (3-token EAGLE3 draft, bonus token included). The older readout formula 1 + a₀ + a₀a₁ + a₀a₁a₂ gives smaller numbers (R01: 2.46 vs 2.84); compare only within one formula.

## Setup (shared)

Target `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`; drafter revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4`; LoRA rank 32, α 64 on q/k/v/o; LK-hybrid loss over 3 depths. Wave 1 ran on one Colab G4 (RTX PRO 6000); the 8 Dec benchmark ran on HF Jobs `rtx-pro-6000` (about 7 GPU-hours, about $19). Data: wave 1 thinking-off answers up to 4K tokens and 1,240 Qwen3-8B thinking-on answers (30K cap); wave 2 the DFlash team's `erdem-erdem/dyn-spec-qwen3-8b-thinking-v1`, release `t0001-nemotron-100k` (private).

## Evidence and measurements

| # | Question | Answer | Key numbers | Evidence |
| --- | --- | --- | --- | --- |
| 1 | Do generators write prompt-specific adapters? | No: about one per domain | best generator +0.041 τ over static; encoder about 1% of the loss drop; other-domain swap about 30× a same-domain swap | next-arms exports, `scripts/next_arms/` |
| 2 | Is there gain beyond domain routing on short answers? | Partly: late, from the answer itself | own-past LoRA +0.034 to +0.057 over the domain LoRAs at 2–3K tokens; prompt-reading generator +0.009 / +0.016 at the start | `benchmarks/2026-11-30-headroom/` |
| 3 | Is the same-window LoRA a ceiling? | No: it memorises | own window +0.56 to +1.03; next window −0.08 to −0.16 | same |
| 4 | Can a 32×32 core store per-sample adapters? | No (writer-limited) | N=64: per-sample 3.02 vs shared LoRA 3.28; N=512: 2.85 vs 2.95 | same (`capacity_summary.json`) |
| 5 | Does the drafter drift on long answers, and does long data fix it? | Yes, mostly | long-data vs short-data LoRA +0.08 at the start → +0.37 at 12K (48 answers); with 1,117 answers +0.40 at 12K | `benchmarks/2026-12-01-long-headroom/`, `2026-12-02-long-headroom-r2/` |
| 6 | What per-answer gain is left on top? | About +0.06 to +0.09 | own-past LoRA over the long-data LoRA +0.082 / +0.093 at 8K / 12K; TTS +0.065 / +0.085 (60–90% of it); 8 Dec benchmark +0.059 [+0.050, +0.068] on 90 answers | r2 README; `2026-12-08-eagle3-refresh/` |
| 7 | Do generators trained on long data use their input? | No | prompt-reading − blind: −0.004 to +0.006 at every cut; the same extra updates with no condition beat the generator by +0.018 to +0.027 | r2 README, follow-ups (`static:big_more`) |
| 8 | Do collapse fixes M1–M4 break domain routing? | No | own − domain-mean adapter ≤ 0.003 τ in all five runs; domain readable 85–89% (chance 33%); M1 (frozen static, core only) 0.019 below the domain LoRA | `benchmarks/2026-12-02-generator-architecture/` |
| 9 | Is the writer still the limit with the rank-16 pair? | No | N=64: generator 3.81, free codes 3.73, shared LoRA 3.28; N=512: 3.46, 3.11, 2.95 (lr 1e-4; 3 of 8 runs diverged at 3e-4); condition size 16/32/256 gives 3.67–3.70 | r2 README |
| 10 | Does long-data training cost short answers? | A little; a mix avoids it | long-only −0.027 to −0.028; mix −0.004 (mix is 0.020–0.034 below `static:big` on long rows) | r2 README follow-ups |
| 11 | Does routing by domain or phase help? | No | long test (577 answers): D4 −0.015 [−0.017, −0.014], D16 +0.003 [+0.002, +0.005] vs the long-data LoRA | `2026-12-08-eagle3-refresh/summary.md` |
| 12 | Is the long-data LoRA better than the short-data LoRA overall? | Yes | 2.684 vs 2.513 (+0.170), growing from +0.09 at 0 to +0.68 at 16K; on short answers −0.033 | same |
| 13 | Can another answer's own-past LoRA be borrowed? | No | nearest by UltraBERT 2,048 / 1,024 / 512: −0.026 / −0.029 / −0.028; by last token −0.033; random −0.028 (all vs the long-data LoRA, 301 windows) | same |
| 14 | Does UltraBERT represent answers better than the last token? | Identifies better, aligns worse | retrieval top-1 0.52–0.999 vs 0.05–0.09; alignment with own-past LoRAs (CKA) 0.41–0.43 vs 0.60 | same (`rep_summary.json`) |
| 15 | Where does the learning go? | Output head | head 88–92% of the loss drop, encoder 0.4–2%, condition path ≤ 0.2% (early updates, joint F-arm run) | same |

## Interpretation and limits

- The per-answer gain exists only as an adapter fitted on that answer's own past; routing, borrowing and the generators tried so far capture none of it.
- Capacity is no longer the limiting factor (item 9). Items 7, 8 and 15 point at how the generator learns: the head takes the learning and the encoder gets almost none.
- The long-data LoRA's gain mixes adapting to length and adapting to thinking-trace style; the second was not separated.
- Limits: one seed; teacher-forced, no served speedup and no TTS cost measurement; wave-1 and wave-2 numbers use different row sets and baselines and are not directly comparable; D4's loss mixes routing with about a quarter of the updates per adapter; the own-past LoRA and borrowed-LoRA rows cover only 90 answers; 23 of 600 long test rows were not scored; the 8 Dec run dropped the generator, TTS, 3b and 3c groups of the plan; generator probe outputs were never sent to wandb; the shuffled-input control (O4) was not rerun with the rank-16 pair.
- Unavailable: a generator trained on UltraBERT inputs on EAGLE3; a big-generator result on long data; TTS wall-clock cost.

## Decision and next check

The next batch targets how the generator learns, not what it can hold. Proposed, not yet approved or run: input-sufficiency check, 128-answer overfitting with gradient-flow logging, batch centering of the reader output, and RL against the own-past LoRAs. Designs and run order: [handoff](../plans/2026-12-13-handoff-and-next-steps.md).

## Updates

- 2026-12-13: Initial consolidated record of both waves.
