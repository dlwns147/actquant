```gaps
gaps: []
```

**I withdraw the first-pass proposal to allocate bits by predicted erasure of an untouched fact.** Its decisive test had a causal ambiguity. Restoring the recurrent erasure direction during later edits also changes the attention KV rows written during those edits. The proposed control restored only the original record’s KV. Both the erasure hypothesis and the attention-cache account could therefore predict the same recovered answer. E-0069 makes this ambiguity material: about two-thirds of the measured NLL tail from a layer-0 recurrent perturbation was removed by swapping the subsequently written KV rows. That experiment measured NLL, so the corresponding fraction for exact answers remains unknown.

The allocation claim also loses its empirical basis. In audited E-0058, raising stored-key precision rescued 15 of 19 wrong-record answers and introduced one new error. Restoring GDN key-producer rows rescued 11 and introduced seven. More directly, E-0068 found that W3 saved about 0.4 GiB out of 24 GiB while collapsing reasoning, whereas KV2 saved about 8 GiB. The tested state codecs were indistinguishable on top of W4+KV4, and the retrieval tasks were at ceiling. These results concern different workloads, but neither supplies a case where the proposed erasure score would select a better allocation than the hybrid frontier. Hu et al.’s erasure intervention remains evidence for a pure recurrent model. The missing evidence is a rollback-specific loss of **generated answers** in an intact hybrid that changes the equal-peak allocation decision. I could not verify such a result. [Hu et al., Appendix B.2 and Table 17](https://arxiv.org/html/2612.13272v1) · [Hybrid source-key construction experiments](https://arxiv.org/html/2612.01267v2) · [Hybrid cache-swap experiments](https://arxiv.org/abs/2609.04434)

```searches
searches:
  - query: "Qwen3.5 hybrid associative recall rollback edits untouched fact quantized weights archived attention cache recurrent edit erasure projector KV key causal patch before:2026-12-10"
    where: "Web search and arXiv full text"
    hits: ["arXiv:2612.13272 Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory", "arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"]
    open: "The rollback surgery uses a pure Gated DeltaNet. The hybrid experiments establish recurrent construction of source keys. Neither isolates an edit-span erasure effect on hybrid answer accuracy while controlling the KV rows written during that span."
  - query: "site:arxiv.org \"What Attention Recalls and Recurrence Controls\" hybrid language models Qwen3.5 split-prefill accuracy"
    where: "arXiv"
    hits: ["arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "The swap identifies which cache supplies the retrieved value at answer time. A recurrent perturbation earlier in the stream can still change the attention cache that later supplies it."
refs:
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-09"}
papers:
  - id: "arXiv:2609.04434"
    title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models"
    date: "2026-09"
    result: "Across the reported Qwen3.5 and Falcon-H1 retrieval tests, retaining attention KV preserved 64–98% of full accuracy. Retaining recurrence alone gave zero exact retrieval. In cross-context swaps, the retrieved value followed the KV donor."
    assumption: "Either cache can be retained or exchanged after prefill to test which context controls a generated answer."
    endpoint: "Exact retrieval accuracy after split-prefill and donor identity of the generated value after a cache swap."
    open: "Whether low-bit recurrent key projections during subsequent edits corrupt later attention rows enough to change an equal-peak precision choice."
    contradicts: ""
```