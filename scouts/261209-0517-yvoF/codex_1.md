```first_pass
first_pass:
  - question: "Does early weight precision protect a reusable code for token identity, or does it protect the binding between a token and its record? The distinction determines whether retrieval can guide weight allocation using isolated tokens or requires calibration on complete records."
    source: "arXiv:2611.01909, §4.3 and Table 1. On Qwen3.5-9B, replacing the first three GDN layers and their MLPs with a token-wise linear map preserved 1.00 dictionary retrieval accuracy even as WikiText-2 perplexity rose from 10.6 to 44.7. The experiment replaced the whole block. It left open which errors from low-bit out_proj and down_proj weights actually change a generated answer."
    rival: "The strongest published account is the token-identity explanation in §4.3. Its prediction under quantization is that correcting the early-block error for a given token should recover the requested value even when the correction comes from a different record containing that token. A binding mechanism predicts that the same token needs different corrections depending on its preceding key. A correction measured under the host key should therefore recover more exact answers."
    test: "On Qwen3.5-2B, quantize only layer-0 GDN out_proj and layers 0–2 MLP down_proj with GPTQ. Keep both inference memories identical across arms. Use paired dictionaries with the same tokens, positions and syntax, exchanging which key precedes each value. At the first block boundary after layer 2, record the dense-minus-quantized residual at each value token. In a quantized host, compare four interventions at those positions: no correction, its own correction, a donor correction for the identical token at the identical position under a different key, and a matched donor under the same key with unrelated records permuted. Generate the complete answer. The primary unit is the paired dictionary/query, and the primary contrast is the paired difference in exact-record recovery between the two donor arms. Report wrong listed values, malformed strings and other outputs separately. Own-correction rescue establishes that the tested path carries the error. Equivalent rescue by both donors, within a prospectively fixed equivalence bound, favors a token-local allocation score. Selective rescue by the same-key donor favors scoring whether intact candidate allocations preserve record bindings. If own correction fails, or both donor arms fail despite own-correction rescue, neither score earns adoption. For a supported score, lock its allocation on 2B and judge fresh 4B items against answer-token Fisher using the same GPTQ candidates and against HybridQuant's joint-cache recipe with the same weight codec. Match total resident weight, KV and state bytes at the verdict length, including scales and feedback buffers."
```

```searches
searches:
  - query: "Gated DeltaNet hybrid retrieval circuit full attention associative recall query key value causal interventions 2026 Qwen November retrieval heads"
    where: "Web search, followed by arXiv full text and Table 1"
    hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "The papers distinguish token encoding, query construction and storage of exact values. Neither tests whether an actual weight-quantization error transfers between occurrences of the same token bound to different keys."
  - query: "hybrid Gated DeltaNet quantization early layers weights retrieval massive activations state attention outlier 2026"
    where: "Web search and arXiv full text"
    hits: ["arXiv:2608.12149 Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus"]
    open: "Changing activation spikes can change retrieval. The published intervention does not identify the part of an early weight-rounding error that carries record identity. Matching token, position and syntax across donors controls several obvious sources of spike differences."
  - query: "arxiv quantizing both memories hybridquant recurrent KV Afendulev cache precision exact retrieval Qwen hybridquant package"
    where: "Web search and arXiv full text, §§7–8"
    hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
    open: "This supplies a joint-cache comparator and rules out treating joint KV/state allocation itself as the gap. Its experiments hold weights fixed."
  - query: "joint quantization query key error cancellation QK correlated weight perturbations shared rotation attention score preservation query key compensation LLM quantization"
    where: "Web search"
    hits: ["arXiv:2611.32035 DeCo-Attention: Decompose to Compensate for Low-Precision Attention"]
    open: "Joint Q/K score correction already has direct prior art. The search did not establish that it explains errors introduced before the attention projections. This lead was screened from search results only."

refs:
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-09"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-09"}
  - {id: "arXiv:2608.12149", title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus", url: "https://arxiv.org/html/2608.12149v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-09"}

papers:
  - id: "arXiv:2611.01909"
    title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models"
    date: "2026-11"
    result: "On Qwen3.5-9B chat8, a token-wise replacement for the early Encode block retained 1.00 retrieval accuracy. Transplanting a later Address block's final-position output redirected 99 of 100 host queries to the donor answer."
    assumption: "Donor and host share a dictionary layout. The token-wise replacement is fitted to dense block inputs and outputs."
    endpoint: "Correct dictionary value and donor-answer transfer per prompt pair. Reader attention and WikiText-2 perplexity are separate endpoints."
    open: "Whether the token-wise result extends to the specific errors induced by weight rounding and to freely generated multi-token records."
    contradicts: ""
  - id: "arXiv:2609.04434"
    title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models"
    date: "2026-09"
    result: "Across Qwen3.5 and Falcon-H1, keeping only prefilled KV retained 64–98% of full exact-retrieval accuracy. Keeping only recurrent memory yielded zero exact retrieval. In crossed memories, the answer's value followed KV and its language followed recurrence."
    assumption: "The context is prefilled before the memories are isolated or exchanged. The model subsequently processes a shared query."
    endpoint: "Generated value or list item per query, with output language and persona measured on separate tasks."
    open: "The cache swap locates information after prefill. It leaves open which upstream weight computations make that information retrievable."
    contradicts: ""
  - id: "arXiv:2608.12149"
    title: "Massive Activations in Hybrid Linear Attention Large Language Models: Pre-Attention Spikes and Inter-Spike Plateaus"
    date: "2026-08"
    result: "A reference-conditioned intervention that connected spikes into plateaus improved mean real-world retrieval accuracy by 1.1–12.6% relative across the reported settings."
    assumption: "A reference activation supplies the intervention. Controlled GDN-hybrid pretraining covers scales up to 1.3B."
    endpoint: "Per-benchmark cloze retrieval accuracy on inputs truncated to 2,048 tokens."
    open: "Whether low-bit early weights damage this activation pattern, and whether restoring it recovers the identity of a specific record."
    contradicts: ""
  - id: "arXiv:2611.38968"
    title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
    date: "2026-11"
    result: "On Qwen3.5-4B, KV4 plus six-bit state with error feedback used 32% of the BF16 cache footprint at 512 tokens, scored 1.00 on retrieval and 0.555 on GSM8K, and increased language-model loss by 0.044 nats."
    assumption: "Fixed weights, simulated cache quantization, and a request-resident error-feedback buffer distinguished from the paged cache."
    endpoint: "Cache footprint at a stated length, retrieval accuracy, GSM8K answer accuracy and language-model loss. The 32% figure uses cache bytes as its denominator."
    open: "Whether moving resident bytes between early weights and the two memories reverses the allocation ranking on exact generated records. The joint KV4/eight-bit-state GSM8K cell was unevaluated."
    contradicts: ""
```