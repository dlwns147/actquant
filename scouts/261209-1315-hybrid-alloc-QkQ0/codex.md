```gaps
gaps: []
```

**The first-pass proposal about mean-key drift drops out.** Its proposed position-swap test has the same prediction under both accounts. With the query and correction vector fixed, exchanging target and decoy positions reverses the sign of \(q^\top(R_t-R_d)\Delta c\) by construction. That sign reversal would occur even if token-specific rounding caused every wrong answer. The discriminating endpoint was recovery of the correct record on fresh prompts.

E-0058 supplies the strongest challenge on that endpoint. At 32K with Qwen3.5-2B W4 RTN and K2V4, increasing key-cache precision rescued 15 of 19 wrong records and introduced one, a net gain of 14 correct record choices on that error measure. The reported attention-input key error stayed at 0.30. Restoring GDN key-producer rows rescued 11 and introduced seven, a net gain of four. E-0058 therefore gives cache rounding a direct causal result. It leaves open whether upstream damage acted through the query, the mean key, or token-specific key content. [E-0058 observation](stage2/observations.md)

E-0061 changes the allocation decision. With the standard calibrated weights, retrieval remained strong at W3 and KV2 and could not rank configurations above W4/KV3. GSM8K separated configurations, but the proposed record-position intervention makes no prediction about the capped generations observed there. I could not verify a calibrated hybrid setting in which correcting the mean key changes enough record identities to reverse a matched-byte W/KV choice. The carrier mechanism remains plausible, but the stage-one case for using it to select allocations does not survive. [E-0061 and E-0065 observations](stage2/observations.md)

```searches
searches:
  - query: "LLM quantization key projection weight quantization output bias correction mean activation GPTQ quantized weights Qwen3.5 hybrid reasoning retrieval calibrated W3 KV2 exact record 32k mean keys rotary positional carrier"
    where: "Web search of paper text and quantizer documentation"
    hits: ["CVPR 2026: VLM-PTQ: Efficient Post-Training Quantization for Large Vision-Language Models"]
    open: "No retrieved result established a generated-record benefit from correcting the post-normalization mean key in a calibrated Qwen3.5 hybrid."
  - query: '"VLM-PTQ" arxiv output mean correction bias quantization closed form bias correction'
    where: "Web search and CVPR proceedings, §§3.4–4.1"
    hits: ["CVPR 2026: VLM-PTQ: Efficient Post-Training Quantization for Large Vision-Language Models"]
    open: "The published correction changes weight-rounding targets using the layer-output residual. Its result does not identify a mean-key carrier as the cause of retrieval errors."
refs:
  - id: "CVPR 2026: Deng et al., VLM-PTQ"
    title: "VLM-PTQ: Efficient Post-Training Quantization for Large Vision-Language Models"
    url: "https://openaccess.thecvf.com/content/CVPR2026/papers/Deng_VLM-PTQ_Efficient_Post-Training_Quantization_for_Large_Vision-Language_Models_CVPR_2026_paper.pdf"
    checked: "2026-12-09"
papers:
  - id: "CVPR 2026: Deng et al., VLM-PTQ"
    title: "VLM-PTQ: Efficient Post-Training Quantization for Large Vision-Language Models"
    date: "2026-06"
    result: "The authors report single-GPU quantization of models spanning 1B–72B parameters using residual-aware weight compensation and modality-aware calibration."
    assumption: "The output residual from preceding quantized layers contains information that improves the rounding target for the current weight."
    endpoint: "Layer reconstruction and downstream vision-language task performance, including a W3A16 ablation."
    open: "The study does not isolate post-normalization mean-key drift or measure whether correcting it reverses a joint weight/cache allocation on exact record retrieval."
    contradicts: ""
```