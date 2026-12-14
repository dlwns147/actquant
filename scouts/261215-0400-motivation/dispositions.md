# Dispositions — batch 261215-0400-motivation (user: "내가 제안한거 말고도 프로세스 밟아서 니들도 제안해")
| K | source | Codex gate | Claude gate | rounds | rule | result |
|---|---|---|---|---|---|---|
| K1 | claude #1 | REJECT strong (strawman-rival: rivals lack KV demotion, multi-cap) | REJECT moderate (cannot-fail: precision, engine-limited kill) | pre-gate repair 1 | valuable + all objections about the test -> First test | E-0130 p1 (exploratory, <= 6 GPU-h) |
| K2 | codex #1 | REJECT strong (upper bound set mismatch, schedule-inferable rival) | REJECT incremental (E-0117 small regret; selector feature) | pre-gate repair 1 | value split -> both threads re-gate with the other's deciding citation | regate_1 running |
- K1 shown (Codex): StateTier 2612.07603 fp16 −2.1±0.8, StateTier −0.6±0.9 on 9B MATH-500 16K; E-0100 KV4-fp32 78.0 / bf16 state 54.2. open: does S20 keep accuracy and beat fp32 / fp16 running state in completed requests when all may demote KV under real pool pressure.
- K2 re-gate 1 (value split): Codex REJECT strong (still open: first-demotion bound vs repeated policy; schedule-inferable codec-agnostic rival), Claude REJECT moderate (E-0117 teacher-forced regret does not decide full-generation; still open: no noise null for best-of-{A,B}). Both valuable, all objections about the test -> First test E-0131 p1 (CPU schedule check first, then <= 4 GPU-h).
