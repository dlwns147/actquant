One of my two first-pass questions survives, rewritten. I put its odds at about 30%: E-0069 found that released state errors in GDN layers 1-2 and 20 leave no tail, which argues against it.

- **Entry 1 (which memory carries KV2 damage): kept, but redesigned.** My swap compared clean rows with damaged rows, so it mixed a row's own 2-bit rounding with damage it inherited when it was computed. The new test separates them. The fixed claim that the state carries at least 1/3 is gone. E-0069 makes the state more likely a relay into later KV rows than the final store.
- **Entry 2 (query drift under static rotation): dead.** It predicted a flat loss on dense models. OptR (2608.02691) reports OSCAR on dense Qwen3-8B falling from 57.54 vs BF16 84.22 at 64K to 26.44 vs 80.89 at 128K. OptR also already repairs OSCAR's reasoning loss there (65.68 vs 65.66). What is left is a codec comparison, which the proposal rule excludes.

**Note for the PI:** every KV2 loss we measured uses KIVI. OSCAR's preview reports only −0.50 pp GPQA on Qwen3.5-4B, so "KV2 costs .11" should not be generalized beyond KIVI yet.

```gaps
gaps:
- title: "Is 2-bit KV damage in a hybrid a read error or a written history?"
  root_question: "When a hybrid reasons for thousands of tokens over 2-bit attention KV, is the harm the rounding of the rows it reads now, or damage already written into later KV rows and the recurrent state by earlier bad reads?"
  contribution: "If the hypothesis wins: low-bit KV damage in hybrids is largely history that re-storing every row at high precision cannot undo, and the recurrent state relays it. KV bits would then be priced by what early reads write, and per-layer scores taken from one-shot quantization of a clean prefix (KVTuner-style) would miss that share. If it loses, KV and state can be allocated separately, and a better codec is the right lever."
  source_type: "bridge (our observation x a paper's account)"
  source: >
    E-0066 / E-0068 (KV2 about 0 on short answers, loss grows with thinking length; .11 vs KV4 on 4B at 16K): without them there is no effect to explain.
    E-0069 (about 2/3 of a layer-0 state error's tail lives in KV rows written while it was live): without it, no relay hypothesis, no clean-state arm and no basis for the threshold.
    arXiv:2611.38968 (a KV error is committed once; equal-RMS Gaussian noise costs about the same, so only error energy matters; memories nearly independent): without it, no main rival.
    arXiv:2606.03458 KVarN (dense: quantized reads corrupt later K/V rows; stored vs inherited error not separated): without it, no dense rival and no Qwen3-8B arm.
    arXiv:2612.11997 (weight compression: RTN-W3 loops in 22% of continuations from clean dense prefixes, which the dense model never does): without it, no reason to test 2-bit reads on a clean history.
    arXiv:2611.40077 (GDN decay causally moves Qwen3.5 thinking length): without it, no reason to expect a state change to alter completion, the stage-2 endpoint.
  first_pass: "Entry 1. The map added 2612.11997 (the read-now account) and led to 2611.40077. Rereading E-0069 turned 'the state is the carrier' into 'the state is a relay'. Rounding and inherited damage are now crossed."
  thesis: "T-4 (hybrid W / KV / state allocation); Hybrid row 1"
  hypothesis: "A 2-bit read distorts attention output; the next GDN layers store it and it shapes the K/V rows of later attention layers. (1) At 8K of fixed-text history, H (see estimand) is at least .30, and larger than at 2K. (2) Holding the state clean while rows are written under 2-bit reads removes at least half of the damage inherited by those rows. (3) Dense Qwen3-8B has a smaller H."
  rival: "2611.38968: damage is the rounding read now, so H is about 0. KVarN: H may exceed 0, but through the KV cascade alone, so the clean-state arm changes nothing and dense Qwen3-8B shows the same H. Simplest account (2606.00206): damage is the text sampled, so at stage 2 no memory cell recovers completion and only the KV4-text arm does."
  estimand: "H = [NLL(inherited KV and state damage, rows re-stored at 4 b) - NLL(clean)] / [NLL(full KV2 history) - NLL(clean)], over the 1K tokens after handoff, same text, all arms continuing at KV4."
  poc: >
    Stage 1, about 6-10 GPU-h. Qwen3.5-4B, W4 + S8EF, KIVI; 100 fixed KV4 thinking traces of at least 10K tokens (eligible count to be confirmed).
    Run a KV4-read and a KV2-read world in lockstep on identical tokens to 2K / 4K / 8K.
    At handoff cross three factors (8 cells): row rounding {2 b, 4 b} x rows computed under {KV2, KV4 reads} x GDN state incl. EF buffer from {KV2, KV4 world}. Rows in the BF16 recent window follow the second factor.
    Mediation arm: KV2 reads while writing, with the state overwritten each step by the KV4 world's. Placebo: KV4-to-KV4 swap. Dense arm: Qwen3-8B, the 4 KV cells.
    Scorer: trace NLL, paired bootstrap over traces. E-0049 had a half-width of about .0012 nats at n 200, so about .002 is expected here; H is readable only if the full KV2 excess is at least .02 nats.
    Stage 2, about 25-40 GPU-h, only if stage 1 resolves H. 400 fresh problems. Continue KV2's own text from 4K to a 16K cap with memory {full KV2 history; clean; inherited damage only; rounding only}, plus KV4 text with clean memory. Problems finished before 4K keep their answer in every arm. Endpoint: accuracy and completion. At 20% discordant pairs the half-width is about .044, so it detects about .06: full recovery of a .11 gap, not a half.
    GPU-hours are estimates; the total is under the 64 cap.
  win_kill: >
    WIN: lower 95% bound of H at 8K above .15, point at least .30 (half of E-0069's .56-.66), and the clean-state arm removes at least half of the inherited-row damage. Then run stage 2 and build a KV score that counts what reads write.
    KVarN outcome: H at least .30 but the clean-state arm removes under 1/4. The history is real but not hybrid-specific; the score goes to the dense lane too.
    KILL: upper bound of H at 8K below .15. Reading is the damage; keep KV and state allocation separate and put effort into the KV codec.
    Stage 2 text outcome: clean memory recovers under .04 while KV4 text recovers the gap. Late precision repair cannot help, so precision must be spent early whatever H is.
    Full KV2 excess below .02 nats: uninformative; stop.
```

```searches
searches:
- {query: "rStation kv_cache_pareto_frontier Qwen3.5-4B hybrid 2-bit KV long reasoning", where: "web / GitHub", hits: ["arXiv:2611.38968"], open: "no KV2 long-reasoning result from rStation found; record contents not readable"}
- {query: "Forget Faster, Think Shorter recurrent memory hybrid", where: "web / arXiv", hits: ["arXiv:2611.40077"], open: "no quantization or swap test; no follow-up found"}
- {query: "hybrid reasoning state reset or swap during chain-of-thought, KV vs state, termination", where: "web / arXiv", hits: ["arXiv:2611.40077", "arXiv:2604.21454"], open: "no mid-trace swap experiment found"}
- {query: "KV quantization stored rounding vs propagated error into later keys/values, pseudo-decode", where: "web / arXiv", hits: ["arXiv:2606.03458", "arXiv:2612.03029", "arXiv:2604.15409"], open: "no paper found that separates a row's rounding from the error it inherited"}
refs:
- {id: "arXiv:2612.11997", title: "How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination", url: "https://arxiv.org/html/2612.11997", checked: "2026-12-10"}
- {id: "arXiv:2608.02691", title: "Output-Aware Rotation for INT2 KV-Cache Quantization", url: "https://arxiv.org/html/2608.02691v1", checked: "2026-12-10"}
- {id: "arXiv:2611.40077", title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models", url: "https://arxiv.org/html/2611.40077", checked: "2026-12-10"}
- {id: "arXiv:2606.03458", title: "KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks", url: "https://arxiv.org/html/2606.03458", checked: "2026-12-10"}
papers:
- {id: "arXiv:2611.40077", title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models", date: "2026-11", result: "Qwen3.5-4B MATH-Dev: doubling GDN decay cuts thinking 12.2% [6.2, 17.7], accuracy +0.5 pp [-1.5, +3.0]; halving it lengthens thinking 55.4%", assumption: "one global decay factor; FP32 state", endpoint: "thinking tokens and accuracy at a 34K budget, 2B-9B", open: "why length changes; random-sign control not run; quantization", contradicts: ""}
- {id: "arXiv:2608.02691", title: "Output-Aware Rotation for INT2 KV-Cache Quantization", date: "2026-08", result: "Qwen3-8B mean: OSCAR 61.34 to 65.68 with OptR (BF16 65.66); RULER-NIAH 128K: OSCAR 26.44, +OptR 40.43, BF16 80.89", assumption: "post-projection attention error is the right objective", endpoint: "reasoning / coding at 2.32 b; RULER-NIAH", open: "hybrids; calibration drift", contradicts: "arXiv:2605.17757 (OSCAR Qwen3-8B AIME25 54.67 here vs 66.67 there)"}
```

**Not verified**
- I read the papers through fetch summaries, some of them truncated. The Gaussian-noise result in 2611.38968 comes from a search snippet.
- OSCAR v2's full text would not open. Its Qwen3.5-4B figure is a README preview, and its treatment of the recurrent state is not stated.
- I found no paper that separates rounding from inherited error, but 2612.11997 says its writer-reader swap is available only on request.
- I could not check overlap with PI-7, PI-13, C-0159 or the running E-0078.
