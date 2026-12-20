# Question (user, 12-20 13:3x-13:4x, verbatim)
1. "그니까 그냥 기존 비트 분배에 디더만 갖다박은거잖아 왜 진전이 없냐고"
2. "아 코덱스랑 논의하셈 그리고 왜 쓸데없는 거에 집중을 해서 진전을 못만들어내는 거지? 같이 논의해서 템플릿 문제면 이슈에 올려라"

Meaning: the best result so far (HX1017 widths + quad subtractive dither: MATH 77.8 / ZebraLogic 85.9, E-0173 p4) is an existing, empirically found allocation plus an existing codec. The G-80 deliverable is OUR state width cost model that beats published state modelling (GGA Eq. 8 etc.). Why has the work concentrated on things that do not build that model, and is the cause in the research kit/template (process rules, plan/idea/probe machinery) or in our choices? If the kit, say exactly which rule/mechanism, so it can be filed as a kit issue.

# Facts (files in this folder)
- Goal: CHARTER.md (G-80), goal_card.md. Cycles completed: 0. 7-day spend $834 Claude.
- Last 48 h of work (RESEARCH_now.md, outcomes.jsonl tail): E-0168 DP over Eq. 8 (beats GGA rule at 7 MB); E-0169 A1 conditional-exit selector (rejected; HX1017 +14/+10 over DB7); E-0170 quad dither on DB7; E-0171 engine speed; E-0172 empty-history selector pool (HX1017 ~ R6 tied; Eq. 8 does not order exits); E-0173 SR-q/B2 rounding remedies (retired at replay gate, likely a shared code defect); E-0174 A1 per-head exit pricing (closed: >= 164 GPU-h); E-0175 published Weyl / SR (running); E-0176 2x2 state x KV restore (running, user G-106).
- Plans in the period: 1219-1822 (idea cycle), 1220-0646 (idea cycle: nothing selected), 1220-0719 (S1 width-cost idea cycle, S2 rounding idea cycle), 1220-0838 (causal restore). plan files attached.
- Many executor calls re-launched 2-4 times for infra bugs (stage-script paths, OOM, replay cadence, engine interface).
- A research note filed 12-20 04:02 said subtractive dither makes the missing independence assumption of a per-head additive cost true (noise independent of signal): a derivable per-head cost. No plan step has derived or tested it.
- PI's proposed model-first step: derive a per-head state cost under subtractive dither (sensitivity x step^2 4^-b / (1 - alpha^2) accumulated through the recurrence), DP over it at 6,998,368 B, test vs HX1017+quad at equal bytes on fresh items.

# What is asked of you
(a) Your diagnosis: why no model progress; rank the causes with evidence from these files (our choices vs kit rules).
(b) For each kit-caused part: the exact rule or mechanism (file + section), what it made us do, and the fix to propose to the kit.
(c) Your view of the next step that makes model progress, including whether the PI's dither-cost step is the right one, what would refute it, and what you would do instead.
