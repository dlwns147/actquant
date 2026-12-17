# Decision: how to proceed on D1 state pricing (E-0128), 12-17 23:3x — user asks the PI to discuss with Codex, not decide alone
User, verbatim, last hour: "그걸 다재려하니까 오래 걸리지 ... 그게 현실적이라 생각해?"; "jsd로는 그냥 긴거 재는고말고 오차가 얼마나 남는지
못해? 아니면 다른 score 를 제안을 하든가"; "긴걸할거면 그에대한 근거를 가지고 하고 할때도 최소한으로 하는걸 제안해야지"; "왤케 계속
실험적으로 뭔가를 파악하려 하는거 같지? 그래서 이거바꿔서 조금하고 저거바꿔서 조금하는 경우가 굉장히 많음"; "니혼자 결정하지말라고
codex 랑 간단하게 논의를 하든가".
State: p64-p79 were 16 probes changing one knob each. Facts: short WikiText JSD head costs -> 37.9% at 4.45 bits/value;
Eq. 8 gradient (adjoint, WikiText 2048) -> 46.7%; plan with more bits in layers 10-17 -> 53.5%; failures = non-termination;
long-trace JSD orders plans like accuracy, separation starts in the 1-2K bin. Running now (all started by the PI alone):
p77 Eq. 8 gradient on 24 long non-bench traces (one adjoint pass per trace, ~8 GPU-h cap); p78 short JSD x measured error
lifetime from recorded gates (~3 GPU-h cap); p79 minimal length / trace count from existing data (analysis); Derivation
lht1 (Codex astra author) of the long-horizon cost of per-token state rounding, with obligations for one probe.
Options:
 A. Derivation first: stop p77 and p78 now; keep p79 (no GPU); when lht1 is reviewed, ONE probe resolves its obligations and
    tests its score against Eq. 8 on held-out accuracy.
 B. Keep p77 + p78 running as the derivation's checks (they compute the two candidate scores lht1 is likely to give:
    adjoint over long horizon, injection x lifetime), p79 sets the minimal length; no further probes until lht1 is reviewed.
 C. Stop all E-0128 pricing; adopt Eq. 8 gradient (WikiText) as the state rule for now and move to another goal (D3 / math
    eps_safe), returning when lht1 is reviewed.
 D. Something else you think is right.
Give a short ranking with one-line reasons, and say plainly if the PI's last hour of choices was wrong.
