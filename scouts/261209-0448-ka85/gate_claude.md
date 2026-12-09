I reviewed the one candidate (K2), checking it against the internal records and the three published results it cites. **Verdict: REJECT. Class: incremental.**

**Nearest published results**
- **[arXiv:2611.01909](https://arxiv.org/pdf/2611.01909)** (Encode–Address paper). The 97–99% redirection comes from transplanting a *coherent donor-key representation*. The same paper reports that *removing* the Address block entirely "preserves accuracy at 0.76–1.00 but roughly halves the logit gap." Quantizing the address weights is a much smaller change than removing them, so the paper predicts few or no extra wrong-record answers from coarse address weights. Quantization noise is not a transplant toward a valid competing key, so the candidate's mechanism needs the model to land on another valid record by accident.
- **[arXiv:2611.38968](https://arxiv.org/pdf/2611.38968)** (joint KV-cache and state quantization). It concludes that "retrieval is bounded by the KV cache," with weights left in bf16. On 4B at 16K, 4-bit KV scored 50/50 and 2-bit KV scored 46/50. To free bytes for the weights, the weight arm has to drop KV bits, and the measured price of that drop is about 8 points of retrieval accuracy.
- **[arXiv:2609.04098](https://arxiv.org/pdf/2609.04098)** reports that Gated DeltaNet weights survive 4-bit (W4A4) quantization. That makes it unlikely that address-weight precision is a bottleneck.
- **Combined prediction:** the KV-storage arm wins or ties the equal-byte contrast. A weight-arm win would need weight-induced wrong-record errors larger than the 2-bit KV cost. The candidate cites no evidence that such errors exist.

**Nearest internal records**
- **C-0149** (hypothesized, T-4): restoring the weights that produce the cache versus upgrading the K-cache, at matched resident bytes. Its feasibility run, E-0058 (still running), counts wrong records from those weights versus stored K on 2B.
- K2's intact contrast is essentially C-0149's estimand. The candidate itself says it is a revision that "retains the original cache-producer intervention as a control."
- The Transformer version of this question already tied: G-0168 / E-0056 found that restoring W_q+W_k recovered 0.485 of copy divergences versus 0.471 for restoring the key cache. G-0167 found that targeted key restores recover at most 26%.
- The wrong-record base rates are low: 5% at 2-bit KV and 3% with 4-bit state writeback (E-0047), and 6/200 at 4-bit state (G-0164). G-0164 can only be revived at an excess wrong-record rate of at least 10%, and this candidate does not reach that.

**Patterns:** `split` (a hybrid descendant of C-0148/G-0168 and a revision of C-0149) and `strawman-rival`. The storage account is the published result, and the candidate's own byte exchange forces its arm to pay that account's measured cost.

**If it wins:** "At 16K and batch size 1 on synthetic dictionaries, bytes moved from KV to the address weights of Qwen3.5-4B buy a few points of retrieval." This holds at one model, one length and one task only. The weight-versus-KV exchange rate moves with length × batch, so it is not an allocation rule. It is also neither a search metric nor a search method, which is what the charter requires.

**If it loses:** it confirms the published conclusion that retrieval is bounded by the KV cache.

**Can the test decide?** The 1.9–2.7-point half-widths assume 10–20% paired discordance. The records suggest an error base of about 5–8%, and the weight-side share of that is unmeasured. The most likely result is an interval spanning zero or a predictable KV win, and the 24–48 GPU-hours would add little to C-0149.

**Not MERGE, because:** the query-donor versus KV-donor crossing is a term C-0149 does not test. It is only informative if address errors exist, which neither the published results nor the records show. It is worth reconsidering as an extra C-0149 arm only if E-0058 shows weight-induced excess wrong records at least as large as the 2-bit KV cost.

```gate
gate:
- {id: "K2", verdict: REJECT, class: incremental, pattern: "split; strawman-rival", parent: "C-0149", nearest: "arXiv:2611.01909 (Address removal keeps accuracy 0.76-1.00; only transplant redirects); arXiv:2611.38968 §§4.1/6.6 (retrieval bounded by KV; 2-bit KV 46/50 vs 4-bit 50/50 on 4B 16K); arXiv:2609.04098 (GDN weights survive 4-bit); C-0149 / E-0058 (running); G-0168 / E-0056 (W_q+W_k restore ties key cache 0.485 vs 0.471); G-0167; G-0164 (wrong-record base rate below revive threshold); E-0047", reason: "The intact equal-byte contrast is C-0149's estimand, and the candidate calls itself a revision of it. The published results already predict the outcome: deleting the Address block keeps accuracy, so quantizing its weights is unlikely to produce wrong records. GDN weights survive 4-bit. The weight arm must drop KV bits, which costs about 8 points (46/50 vs 50/50). Wrong-record base rates (3-6%) give too few discordant pairs for the planned precision, and the query-vs-KV-donor diagnostic only means something if address errors exist, which E-0058 has not shown. Neither a metric nor a method follows, and a single-cap result does not carry over to other length x batch exchange rates. Reconsider as an extra C-0149 arm only if E-0058 shows weight-induced excess wrong records at least as large as the 2-bit KV cost.", contribution: "At one byte cap (16K, batch 1), moving bytes from attention KV to the GDN address weights changes exact-record retrieval in Qwen3.5-4B by a few points (incremental and regime-specific)."}
```

Sources:
- [Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models (arXiv:2611.01909)](https://arxiv.org/pdf/2611.01909)
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)
- [Why Gated DeltaNet Survives 4-Bit Quantization (arXiv:2609.04098)](https://arxiv.org/pdf/2609.04098)
