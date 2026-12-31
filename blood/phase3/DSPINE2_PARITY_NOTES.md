# DSpine2-b8 Upstream Parity Notes (DeepSeek-V4.1-Flash-1214)

- **Upstream code pinned:** `github.com/Tencent/DSpine` @ commit `da98bf5396d4305a3b2c456ae23630db2edabd47` (2026-12-29)
- **HF checkpoint metadata:** `huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8` (`config.json`, `model.safetensors.index.json`, 2,456 tensors)
- **Q4 (MXFP4 nibble order):** Already settled in `blood/phase3/convert_dspine2.py` — Tencent Safetensors uses interleaved `even=lo / odd=hi`; Blood GGUF kind 39 uses split-half `c<16 lo / c>=16 hi`.

## Summary Table

| Q | Topic | Settled Answer | Exact Upstream Citations |
|---|---|---|---|
| **Q1** | `union_l32_l36` order & tie-break | Keep all 512 `L36` slots verbatim, then append the first `sparse_topk - 512` (= 256) valid (`>= 0`) slots from `L32 \ L36` in **exact input order** (pad remaining with `-1`). SGLang passes `core.sparse_raw_indices(1)[:, :512]` (prefill) / `core.sparse_page_indices(1)[:, :512]` (verify) directly without re-sorting. | `sglang_dspine/deepseek_v4/runtime.py:853-882`, `kernels.py:4170-4200`, `worker.py:394-436,756-768,906-912` |
| **Q2** | Aux tap `[21, 37, 38, 39]` | **0-based** target layer indices (`set_dspark_layers_to_capture([21, 37, 38, 39])`); **pre-layer input** (entering layer `il`, after `hc_post` of layer `il-1`'s FFN); **plain arithmetic mean** of the 4 mHC streams `(x[0]+x[1]+x[2]+x[3])/4` (unweighted, unnormed). | `sglang_dspine/deepseek_v4/worker.py:324-331`, `config.py:48`, `runtime.py:328-343`; matches Blood `blood/engine/layer/spark.blood:6-18` |
| **Q3** | `hidden_l40` & stage-0 `pre` | `hidden_l40` is **post-target-output-norm** (`args[1]` into `target_model.logits_processor`, after final mHC collapse + `model.norm`). Stage-0 expands fused 2D `[B, H]` to 4 identical streams (`x.unsqueeze(1).repeat(1, 4, 1)`) with `pre=None` (stream 0 enters `attn_norm` directly). `hc_pre_from_prev_sublayer=True` carries each sublayer's `pre` to the next sublayer, and `stage[2].hc_ffn`'s `pre` performs final 4→1 collapse — so `hc_head_*` is intentionally absent. | `sglang_dspine/deepseek_v4/worker.py:353-391`, `models/deepseek_v4_dspine2.py:514-521,714-715,1272,1494-1513`; HF `model.safetensors.index.json` (no `hc_head_*`) |
| **Q5** | MoE active experts & gate | **3** active routed experts (`dspark_num_experts_per_tok=3` out of `128`; docstring at line 6 saying `top-8` is stale). Gate uses `scoring_func="sqrtsoftplus"` (`sqrt(softplus(logit))`), `topk_method="noaux_tc"` (select by `score + ffn.gate.bias`), `norm_topk_prob=True`, `routed_scaling_factor=1.5`, plus 1 shared FP8 expert. | `sglang_dspine/models/deepseek_v4_dspine2.py:110-121`; HF `config.json` (`text_config.dspark_num_experts_per_tok=3`, `scoring_func="sqrtsoftplus"`, `routed_scaling_factor=1.5`); matches `blood/engine/layer/moe.blood:69-101` |

## Detailed Notes for `dspine.blood`

### Q1 — `union_l32_l36` Selection Order
- `triton_union_l32_l36_indices` (`kernels.py:4170-4200`) and its PyTorch fallback `union_l32_l36_indices_gpu` (`runtime.py:853-882`) are strictly **order-preserving** on `l32`:
  - `out[0..511] = l36[0..511]`
  - `novel[i] = (l32[i] >= 0) and (l32[i] not in l36)`
  - `out[512 + rank]` receives the first `out_k - 512` (= 256 for `sparse_topk=768`) novel elements in ascending `i` order (using `tl.cumsum` in Triton and `argsort(..., stable=True)` in PyTorch), padding any shortfall with `-1`.
- **Upstream SGLang caveat:** `worker.py:408-420` reads `core.sparse_raw_indices(1)` / `core.sparse_page_indices(1)` verbatim from SGLang's target DSA indexer (whose order depends on SGLang's `fast_topk` kernel, typically descending-score or unsorted top-512). In Blood (`blood/engine/layer/layer.blood:712-732`), `top_rows` currently outputs selected rows in **ascending token-index order** rather than descending score order. For exact parity when `|L32 \ L36| > 256`, `dspine.blood` should pass `L32` in the same order as SGLang's indexer (descending indexer score if we want score-priority novel rows; note `union_l32_l36` itself never sorts).

### Q2 — Auxiliary Hidden Tap `[21, 37, 38, 39]`
- `worker.py:324-331` invokes the target's official DSpark hook `target_model.set_dspark_layers_to_capture([21, 37, 38, 39])`.
- This is identical to DSpark's `[37, 38, 39]` tap already verified in `blood/engine/layer/spark.blood:6-18`: at the entry of 0-based layer `il` (after layer `il-1`'s FFN `hc_post`, before layer `il`'s `hc_pre`/`attn_norm`), compute the plain mean across the 4 mHC streams `mean(x[0..3])`.
- `MultiLayerHiddenFusionInference.forward` (`runtime.py:328-343`) applies per-tap RMSNorm (`aux_norms[0..3]`), concatenates `[4*H]`, runs `silu(down(aux_cat)) * sigmoid(gate(l40_norm(h_l40)))`, projects via `up`, and adds the residual to `h_l40`.

### Q3 — `hidden_l40` Norm State & mHC Stage-0 / Exit Flow
- **Post-output-norm `hidden_l40`:** `worker.py:353-391` attaches `_logits_pre_hook` to `target_model.logits_processor`. `args[1]` (`hidden_l40`) is the post-`target.model.norm` hidden state passed into `lm_head`. The hook replaces `aux_hidden_states` with `None` and stores `fused_hidden = aux_fusion(hidden_l40, aux_3d)` in `hidden_states_before_norm` solely as a pass-through carrier so `LogitsProcessor` returns `fused_hidden` in `logits_output.hidden_states` without re-norming it.
- **Stage-0 `pre` and absent `hc_head_*`:** DeepSeek-V4.1 sets `hc_pre_from_prev_sublayer=True` (`deepseek_v4_dspine2.py:514-521,714-715`). Stage 0 replicates the fused 2D block `[B, H]` to 4 identical streams (`x.unsqueeze(1).repeat(1, 4, 1)`) with `pre=None`; stage-0 attention reads stream 0 directly (`layer.blood:1114`). Each sublayer's `hc_{attn,ffn}` produces `(pre, post, comb)`: `post`/`comb` update the 4 streams, while `pre` is carried to the next sublayer (including the Pre-MoE Spine hop on stages 1 & 2, `deepseek_v4_dspine2.py:1357-1402`). After `stage[2].ffn`, `stage[2].hc_ffn`'s `pre` collapses the 4 streams (`mhc_combine`, `deepseek_v4_dspine2.py:1494-1505`) before `stage[2].norm` (`output_norm.weight`). Hence `hc_head_*` is absent from the checkpoint.

### Q5 — MoE Active Experts, Gate Activation, and Scaling
- `_build_dspine2_stage_config` (`deepseek_v4_dspine2.py:110-121`) overrides `stage_config.n_routed_experts = 128` and `stage_config.num_experts_per_tok = 3` from `dspark_n_routed_experts` / `dspark_num_experts_per_tok` in `config.json`. The module docstring (`top-8` at line 6) is stale.
- All other router settings are copied verbatim from `DeepSeekV4Config`:
  - `score[e] = sqrt(softplus(logit[e]))`, selection key `score[e] + ffn.gate.bias[e]` (`noaux_tc`), top-3 experts.
  - Normalized weights: `w[k] = (score[e_k] / (sum(score[top3]) + 1e-20)) * 1.5` (`routed_scaling_factor`).
  - SwiGLU clamping (`swiglu_limit = 10.0`): `silu(min(g, 10.0)) * clip(u, -10.0, 10.0)`.
