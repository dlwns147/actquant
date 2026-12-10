```gaps
gaps: []
```

**The first-pass proposal to protect recurrent precision during source-key construction fails the counterexample test.** An earlier cue can determine which record a source key identifies. Replacing two damaged keys with clean keys can therefore recover both answers in a cue-swapped pair, even when the best use of the deployment budget is finer key storage across the full cache. The proposed repair gets the two relevant positions from the experimenter and their keys from a second prefill. Its success cannot decide where the serving system should spend a byte. Published restoration experiments already demonstrate the source-key mechanism, including disambiguation by earlier context. [The Token Before the Value Is the Key, revised November 2026](https://arxiv.org/abs/2609.15545)

The project has observed this counterexample’s essential feature. In audited E-0058, restoring upstream GDN key-producer **weights** rescued 11 of 19 wrong-record answers at 32K but introduced seven new errors. Raising stored-key precision from K2 to K8 rescued 15 and introduced one. Those arms had different costs, and the upstream arm changed weights rather than state precision, so the counts establish only that upstream rescue can coexist with a larger net storage benefit. Separately, E-0070 found that historical KV carried much of the NLL effect of an induced layer-0 state error, while E-0082 found the KV-carried effect was approximately zero at GGA’s own widths. [Stage-two observations, E-0058, E-0070 and E-0082](stage2/observations.md)

The missing evidence is a feasible pair of allocations at the same measured peak for which the two accounts predict different generated answers. I could not verify such a pair for Plane, or a Plane-induced source-key failure on the proposed paired prompts. The first-pass repair therefore does not justify advancing an allocation experiment against hybrid frontier rows 1 and 4.

```searches
searches:
  - query: "Qwen3.5 Gated DeltaNet source key patch recover retrieval errors compressed recurrent state Plane GGA equal memory key precision source key MuSiQue 2612.01267"
    where: "Web search of arXiv abstracts and indexed paper text"
    hits:
      - "arXiv:2609.15545 The Token Before the Value Is the Key"
      - "arXiv:2612.01267 How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?"
      - "arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
    open: "Source-key restoration and contextual disambiguation are established. No located result measures a Plane-induced source-key failure and a reversal of the allocation ranking at equal whole-model peak."
refs:
  - {id: "arXiv:2609.15545", title: "The Token Before the Value Is the Key", url: "https://arxiv.org/abs/2609.15545", checked: "2026-12-10"}
papers:
  - id: "arXiv:2609.15545"
    title: "The Token Before the Value Is the Key"
    date: "2026-09 (v3 2026-11)"
    result: "In a controlled 318M hybrid, restoring the source key recovered 0.43 of a 0.53 NLL disruption (80.5%). Source-value and off-site-key controls recovered −0.002 and +0.012. The paper separately reports a Qwen3.5-4B restoration test on 200 paired prompts."
    assumption: "The intervention identifies the historical source position and has access to its clean activation."
    endpoint: "Recovery of retrieval NLL after targeted disruption in the controlled model."
    open: "Whether deployed recurrent compression damages these keys enough to change the best equal-peak allocation on generated answers."
    contradicts: ""
```