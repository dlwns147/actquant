# Consult: a root-cause program for why recurrent-state quantization makes a hybrid LLM fail to stop and lose prompt constraints
Question and facts: question.md; files: E-0176_report.md + E-0176_reading.md (2x2 restore), E-0178_report.md (B1/B2, format loss),
E-0170_fin.md (quad / iid / nearest), E-0180_finding.md (linear subtractive diverges), accerr_compare.md. The PI answers separately,
blind. Answer in Korean, plain terms; web search allowed for the nearest prior of each mechanism (real links).
Give: (1) the competing causal mechanisms that could explain BOTH failure modes (no-stop/loops and prompt-constraint loss) from state
quantization error (e.g. dead-band update loss in slow-decay heads; drift/bias of long-memory components; loss of prompt-written state
component; norm growth; attention/state mismatch), each stated so one intervention can falsify it. (2) The intervention experiments
that separate them: what is restored/ablated/injected, where (heads/layers), when (before vs after loop onset, prompt vs generation),
what is measured, GPU-h; prefer a few decisive experiments over many variants. (3) How a confirmed mechanism would become a width cost
(the equation it implies). (4) Which of our current experiments (E-0182 swap panel, E-0183 block hybrids, E-0181 kernel) are worth
keeping under this program and which are small-variant work to stop. Disagree with the PI where the records do.
