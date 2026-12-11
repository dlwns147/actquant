# p4 smoke
Known answer (results/p4/check_state.json, run E-0096-p4check, GPU 2): state after prefill (conv + recurrent, 24 linear layers) of 2 prompts (70 and 59 tokens), same process and weights (awqgptq4 + W4Swap, wcheck 0 values differ):
- p4 setup (KIVI-4, rotation off, PACE48) vs E-0096 kv2p setup (KIVI-2, Hadamard on, PACE48): bitwise equal in 24/24 layers, both prompts (max abs diff 0.0; expected 0, tolerance 0).
- Contrast: p4 vs fp32-state engine (p2 kv4norot setup): differs in 24/24 layers, max abs 5.47 / 8.92 (expected: differ).
Production run, 2 items, cap 256 (results/logs/E-0096-p4smoke.log): rows written, 2 items x 256 tokens, B=2, peak 5.4 GiB, no error.
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, from experiments/E-0096): 846e5bf00fd6b0d3
