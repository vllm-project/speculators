# Verifier precisions

Base-training sweeps over online verifier quantization precision (e.g., BF16, FP8-dynamic, NVFP4) while holding the drafter architecture, corpus, and recipe fixed, evaluated across target serving precisions to measure cross-precision transfer.

Report both training efficiency (step time, peak colocated VRAM) and a cross-precision serving matrix covering at least greedy and recommended-sampling decoding, alongside per-subset acceptance where precision shift concentrates.

Start from the [hyperparameter sweep template](../TEMPLATE.md); the rules are on the [category page](../index.md).

## What we have learned

- [Qwen/Qwen3-8B speculator — verifier precision sweep BF16…NVFP4 (@shangrilar)](dflash2-qwen3-8b-quantized-verifier-distillation-shangrilar.md) — single-seed DFlash2 runs on `1× B200` (no multi-seed variance collected; differences `< 0.01 AL` treated as ties). Training against `FP8-dynamic` matched `BF16` across all three serving verifiers (`2.9072` vs. `2.8924` greedy AL on FP8; `2.8489` vs. `2.8466` at `T=0.6`) while running `5.9%` faster with `8.45 GiB` lower peak colocated VRAM. From-scratch `NVFP4` trained `12.9%` faster and narrowed the `NVFP4 - BF16` greedy shift (`-0.0125` vs. `-0.0341`), recovering `+0.0789 AL` on NVFP4 `math_reasoning`, while tying `BF16` on aggregate NVFP4 AL (`2.8531` vs. `2.8550` greedy). Continuing `arm_a_bf16` for `+5,000` steps at `lr=1e-4` against `NVFP4` (`arm_d_bf16_to_nvfp4`) vs. `BF16` (`arm_a_plus5k_bf16`) tied under greedy decoding on all three verifiers (`NVFP4`: `2.9557` vs. `2.9583`) while running `18.2%` faster (`27.6m` vs. `33.8m`) with `8.97 GiB` lower peak VRAM; under `T=0.6` sampling, `arm_d_bf16_to_nvfp4` held the `NVFP4 - BF16` drop at `-0.0260` vs. `-0.0462` (`+0.0204 AL` on NVFP4, winning 7/9 subsets).
