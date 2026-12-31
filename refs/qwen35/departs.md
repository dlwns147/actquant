# Qwen3.5-4B's own pass (transformers modeling_qwen3_5.py) -> our engine
Original: transformers in container aqrl_e187, nothing patched, weights q35_4b_w4awqclipstd_bf16.
| difference | who chose it | user knows |
|---|---|---|
| prompt STATE rounded after every 128 tokens (all Qwen runs since E-0176) | inherited (E-0169 / E-0176 chunk169.py) | told 12-31; repaired by kivi355.py |
| convolution state exact, not in the ledger (1,179,648 B a row, equal in all arms) | ours | told 12-31 |
| sampling temperature 1, top_k 20, top_p .95: from an earlier script; the checkpoint has no generation_config | inherited | told 12-31 20:1x |
Test: gate355.py (K, V, attention output, state after prompts of 700 to 6,655 tokens; bar 1.2 x the model against itself in pieces); decode of exact rows: step 339 smoke r4408.
