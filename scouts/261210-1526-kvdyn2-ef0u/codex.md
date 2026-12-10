```gaps
gaps: []
```

**Dropped the stage-one proposal on whether early KV errors persist in hybrid recurrent state.** The proposed test can establish that a state swap changes an answer. Its win condition can also fire when the recurrent perturbation is short-lived. On an identical reasoning prefix, a perturbed state could change the first freely generated token, then decay within a few steps. That token would remain in the text and cache, and the continuation could still hit the cap. The experiment would score a persistent accuracy deficit even though the state error itself had washed out. StateTier makes this rival concrete. It distinguishes a one-time restore error from error injected at every update, and its exact contraction result requires identical subsequent layer inputs. Matching prefix tokens alone does not enforce that condition in higher layers. [StateTier, §3 and Appendix A](https://arxiv.org/html/2612.07603)

The allocation inference also fails independently. E-0087 establishes a 32.5-point MATH gap and nearly doubled median output length on Qwen3.5-4B. It gives no equal-peak choice between protecting early KV reads and spending those bytes later. PM-KVQ already protects precision early. Both transient token divergence and persistent state contamination can favor that schedule. Measuring state washout on a forced suffix would sharpen the mechanism test, but neither outcome selects a different allocation on the evidence available. [PM-KVQ](https://arxiv.org/abs/2505.18610)

```searches
searches:
  - query: '"Run Exact, Rest Compressed" first recurrent layer higher layers different inputs recovery hybrid arxiv restore long generation accuracy'
    where: "Web search, arXiv, §3 and Appendix A"
    hits: ["arXiv:2612.07603 Run Exact, Rest Compressed"]
    open: "The paper studies a rounded recurrent checkpoint followed by exact execution. It does not measure state errors induced by earlier low-precision attention reads."
  - query: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models"
    where: "Direct arXiv lookup from the stage-two literature map"
    hits: ["arXiv:2611.40077 Forget Faster, Think Shorter"]
    open: "Changing recurrent decay affects cap completion. The result supplies another reason that output length alone cannot identify the source or lifetime of a KV-induced error."
  - query: "hybrid KV state splice precision mismatch recurrent state clean corrupted swap co-adaptation source errors KV quantization long decode after:2026-12-08 before:2026-12-11"
    where: "Date-restricted web search"
    hits: []
    open: "I could not verify a newer experiment that isolates this pathway and reverses a feasible equal-peak allocation decision."

refs:
  - {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/abs/2612.07603", checked: "2026-12-10"}
  - {id: "arXiv:2611.40077", title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models", url: "https://arxiv.org/abs/2611.40077", checked: "2026-12-10"}

papers:
  - id: "arXiv:2612.07603"
    title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"
    date: "2026-12"
    result: "On Qwen3.5-9B MATH-500, running the state in BF16 cost 11 accuracy points. Keeping active state in FP32 and compressing resting checkpoints preserved FP32 accuracy in the reported serving evaluation, with up to 2.2× throughput over the best exact SGLang configuration."
    assumption: "The one-time perturbation bound uses identical subsequent recurrent inputs. Upper layers can receive changed inputs after restoration."
    endpoint: "Paired generated-answer accuracy on MATH-500 and serving throughput."
    open: "How long a perturbation introduced through attention reads remains causally active during free generation."
    contradicts: []
  - id: "arXiv:2611.40077"
    title: "Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models"
    date: "2026-11"
    result: "Doubling recurrent decay shortened thinking by 11.7–18.6% on held-out MATH-500 across Qwen3.5 hybrids, with no detected accuracy loss."
    assumption: "One multiplier selected on MATH-Dev transfers to held-out tasks across the tested models."
    endpoint: "Thinking-token count and answer accuracy under a fixed generation budget."
    open: "Whether KV quantization changes effective retention or causes an early token divergence with similar effects on completion."
    contradicts: []
```