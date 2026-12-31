"""Mode B for the real model: dense, attention and hot experts on the GPU, cold experts on the CPU.

The arithmetic is that of blood/engine/layer/layer.blood; its step list (numbers 0 to 14 at the end of
that file) is the specification, and the CPU engine with `--dense exact --experts fast,routed3` the reference.
The r3 experts have the same bits on GPU and CPU. The dense products have not: they are compared by tolerance,
top-1 and greedy tokens.

Modules, each with one owner, and what the others may rely on:

model.py    Config.load(meta)                      from bench/deepseek1214/plan-inputs/index/metadata.json, or a dict
            Model(cfg, dense, moe, engram)         dense: stage.StageLayout.dense, {name: (dtype, shape, tensor)}
            State(cfg, cap, device)                one chat with room for cap positions:
              .raw[L]      [window + KEEP, 512]    half, key of position p at p % (window + KEEP); KEEP = 32
              .comp[slot]  [rows, 512] half and .index[slot] [rows, 128] half, slots in the order of kv_source_layers
              .st_kv[slot], .st_gate[slot]         compressor inputs of the last KEEP positions, float
              .length                              tokens in it; .rewind(length) goes back at most KEEP tokens
            model.step(state, ids) -> (logits [K, vocab], View)      K <= 9 consecutive tokens of one chat
            model.attention_half / model.expert_half                 for prefill, any number of tokens of one layer
            View: aux [K, 4, n], hidden [K, n], index [K, 2, top_k], for the drafter (see dspine.blood, line 10)
experts.py  Moe(layout, cold)                      layout: stage.StageLayout (rank, hot, cold, slot)
            moe.begin(L, x, ids, w); moe.end() -> [K, n]             x BF16 [K, n]; routed + shared, in the fixed order
engram.py   Engram(cfg, path, kv)                  rows of the packed ENGRAM8 file, by the rolling hash of token ids
            engram.start(ids, history); engram.rows(L) -> [K, cols*width] on the GPU
prefill.py  prefill(model, layout, state, ids) -> (logits of the last token, View of the last 512)
            layer by layer over the whole prompt; cold experts are copied to the GPU a group at a time
drafter.py  Drafter(weights, model, device); .observe(view); .draft(state, id, n) -> ids; .rewind(length)
generate.py the loop: prefill, draft, step, accept greedily, rewind; tokens and times as JSON
"""
