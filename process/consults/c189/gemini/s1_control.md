# S1: scores and search from other fields (contribution 1)
2027-01-02. Tags: [read] = page opened (often only abstract or first part, said so); [snippet] = search result only; [memory] = textbook knowledge, not checked here.

## Short answer
Criteria that are not "closeness of the output distribution", and how each would price lowering one KV head or one state head:

| Criterion | Price of one step | Problem for us |
|---|---|---|
| Propagation (video) | own error plus all later error that inherits it | still needs a base distortion |
| Gramian / Hankel energy | discarded reach x read energy | prices removed modes, not bits |
| Data rate | bits below what keeps error bounded | a contracting state needs none |
| Deadband | share of each update that rounding removes | record already contradicts it as an order |
| Whittle / index | charge at which lowering and not lowering are equal | needs an error dynamic per head |
| Value equivalence / bisimulation | change in future decisions or behaviour | needs a value; ours would be labels |
| Shadow price of the buffer | damage per byte against a memory price | assumes demand does not depend on the action |

## Works

### Video rate control
- **MB-tree / CU-tree** [read: x265 description, https://ar5iv.labs.arxiv.org/html/2109.12294 , 2021; original x264, 2009, snippet]. Decides block quality from how much later frames inherit from it. F=(C_intra-C_inter)/C_intra; propagated=(C_intra+C_prop)F, accumulated backwards along motion; QP offset = -s log2((C_intra+C_prop)/C_intra). Assumes lookahead (future frames known) and proxy costs. For us: price = persistence. State damage persists, a KV row is read only by later queries; a one-step score gives both one horizon. We have no lookahead, only a measured persistence per head.
- **Dependent-quantization bit allocation**, Ramchandran, Ortega, Vetterli, IEEE TIP 1994, DOI 10.1109/83.334987 [snippet]. Trellis over quantizer choices when one choice changes the next unit's R-D curve; Lagrangian with pruning by monotonicity. Assumes the whole source is known. **Shoham-Gersho** 1988 [snippet]: greedy/Lagrangian allocation over arbitrary quantizer sets, independent units. For us: the offline optimum for a recorded text is a trellis; the online rule is a lambda. In neither does coding change how long the source is.
- **lambda-domain control** [read, same x265 page]: lambda = alpha R^beta, updated online; the page's paper gives no buffer model.

### Control under rate limits
- **Data-rate theorem**: r > sum over unstable modes log2|lambda_i| (Minero et al., TAC 2009, time-varying rate, https://mural.maynoothuniversity.ie/14422/1/data%20rate.pdf [snippet]); scalar exact form M > a messages, zoom quantizer with memory (Kostina et al., https://arxiv.org/abs/1807.07686 [read, abstract]). Assumes an unstable linear plant and an encoder that sees the state. For us, by [memory] reasoning: the gated delta transition a(I - b k k') does not expand for b|k|^2 <= 2, so the theorem asks for zero bits. Stability gives no price. What binds is the deadband of rounded recursions (first-order filter: stuck if |y| <= step/(2(1-|a|)) [memory]; existence of rounding limit cycles [snippet]).
- **Sequential rate-distortion / LQG** (Tanaka et al., https://arxiv.org/abs/1411.7632 [read, abstract]: joint sensor-estimator design by SDP). Task weighting: distortion is tr(Theta Sigma), Theta from the Riccati equation [memory]. For us: weight error by its effect on later control, not on the current read. Gaussian, linear, known cost.
- **Dual effect / separation** (Tatikonda, Sahai, Mitter 2004) [memory, not opened]: open-loop distortion is the right score only when coding error does not change what is later excited. A model writing its own text breaks this.

### Scheduling and irreversibility
- **Whittle index for Kalman filters**, Le Ny, Feron, Dahleh, https://ar5iv.labs.arxiv.org/html/0810.5148 , 2008-09 [read]. lambda_i(Sigma) = inf charge at which not measuring is optimal; closed form for scalar sites, dSigma = 2A Sigma + W - pi (C^2/V) Sigma^2. Assumes independent sites, reversible choice. For us: an index per head from (persistence A, write noise W, read weight). Our choice is irreversible and shrinking, so indexability does not carry over.
- **MemPrice**, https://arxiv.org/html/2610.24955v1 , 2026 [read, first 100k chars]. Five one-way representation levels per memory item; maximise LLM-judged utility - lambda_t occupancy, lambda_t = eta_t Q_t, Q_{t+1}=[Q_t+g_t-alpha]+. Proves irreversible compression can force linear regret. Assumes given utilities and demand independent of the choice. For us: a published price-based online rule; only its impossibility result matters.
- **Quasi-option value** (Arrow-Fisher 1974) [snippet]: irreversible acts should carry the value of learning later. We found no use of it in LLM memory (one thin search).

### Beliefs, RL, reduced models
- **Value equivalence as rate-distortion**, Arumugam and Van Roy, https://arxiv.org/abs/2206.02025 , 2022 [read, abstract]; **bisimulation representations**, https://arxiv.org/abs/2006.10742 , 2020 [read, abstract]. Keep what changes values or behaviour, not reconstruction. Needs rewards. A label-free analogue for us would be "same future behaviour of exact and coded twin".
- **B-bit finite-state control**, https://arxiv.org/html/2611.03414 , 2026 [read, first 100k]. Codebook chosen by 0.2 coverage + 0.3 recursive closure (error after one predict-correct-recompress) + 0.5 action regret. Finite spaces. Useful idea: score a code by its error *after it has been re-applied*, not at once.
- **Balanced state compression for Mamba-2**, https://arxiv.org/html/2610.36617 , 2026 [read, first 100k]. Wc=mean BB', Wo=mean CC'; keeps the subspace both reachable and observable; layer ranks minimise discarded Hankel tail energy, plus a probe-based retrieval floor. Static mode dropping, not widths, not online. For us: the nearest non-output criterion for a state; contribution 1 would have to differ by pricing bits online against KV. Its need for a retrieval floor says energy alone missed recall.
- **Replay with compression**, https://arxiv.org/abs/2202.06592 [read, abstract]: one compression quality chosen by a DPP diversity criterion. Little for us.

### Two LLM facts that change a role
- **ReCo**, https://arxiv.org/html/2608.04771 , 2026 [read]. At 25% rate, R-KV eviction lengthens R1-Distill answers +38.8% (Qwen-7B) and +79% (Llama-8B), 80% of items longer. Its fix is a retention ratio from a distilled step-reward model plus a logit penalty. Evidence that compression changes demand; their rule does not price it per unit.
- **2609.04098** [read]: "GDN survives 4 bit" quantizes weights and activations; the state's storage width is not a studied variable. Not evidence that the state tolerates low bits.
- **Rate-distortion view of compaction**, https://arxiv.org/html/2607.08032 , 2026 [read, first 100k]: framing and a Fano bound; no usable score.

Not gaps: a Lagrangian memory price, and irreversibility as such (MemPrice). Our record says order among units hardly matters, so an option-value term has little to act on.

## GAPS

**G1. No allocation method lets coding change the amount of data still to come.**
Video and paging assume an exogenous source. Ours is closed-loop: 28-43% of texts do not end at .50, once-in-9 loses through texts that fail to end (ended -8.0 under falling widths), rolling write has smaller stored error yet length x1.097.
Hypothesis: units differ in how much they lengthen the text, beyond what their output distortion predicts.
Equation: price_u = d_u / (saved_bytes_u - c_new x dN_u), c_new = bytes per new token, dN_u = measured extra tokens from lowering u's group (paired runs, no labels).
Cheapest kill: fixed widths from the prompt's end on 3-4 head groups (slow state, other state, KV early, KV late) at matched bytes; paired log length ratio against KL. Dead if KL predicts the ratio's order or groups differ within noise.
Against: log-prob of ending on own text changes about 0 in all pairs; which unit goes first hardly changes answers; the user excludes length alone as a score, and this sits close to that line.

**G2. State error and KV error are priced on one horizon though they persist differently.**
Record: a state cut's damage stays in the state (80%), not in the KV (1%); KV rounding is read once, state rounding re-enters at every write.
Hypothesis: a price integrated over later tokens (MB-tree recursion) changes the state-versus-KV order, and that changes answers.
Equation: P_u = E[sum over h=0..H of d_u(t+h)] under a cut held from t, divided by bytes saved.
Cheapest kill: on recorded exact texts, compute one-step and H=2048 prices for a sample of state and KV heads; dead if rank correlation > .9.
Against: KL over long own text still prefers the code that answers worse, so a longer horizon of the same distance may stay wrong; learned whole-plan prediction gave no gain.

**G3. Every score measures distance at a fixed text; none measures whether the coded model keeps behaving like the exact one once it writes for itself.**
This is the bisimulation / dual-effect point. Record: KL, on given and own text, prefers once-in-9; falling widths answers prefer every write by 7 points.
Hypothesis: the rate at which a coded twin departs from the exact twin under common random numbers orders the two codes as answers do.
Equation: score_u = hazard of first lasting departure, h_u = departures / tokens still together.
Cheapest kill: compute it for once-in-9 and every write on existing paired runs (or 24 texts); dead if it also prefers once-in-9 or if any perturbation departs at once.
Against: likely dominated by sampling chaos; agreement of two own answers was already tried without gain.

**G4. Rate theory gives a contracting state no price; rounding instead removes part of each update, which MSE and KL count as noise.**
Record: 47/62/66% of a step's net change lost at 4/3/2 bit in slow heads.
Hypothesis: a systematic gain deficit, weighted by read strength, prices state steps better than KL.
Equation: price_u = (1 - g_u(b)) x r_u, g = <dS_coded, dS>/|dS|^2 over many writes, r_u = read weight.
Cheapest kill: offline on recorded writes, order the two codes and the widths by g; dead if it disagrees with the answer order.
Against, strongly: width lowering costs no answers on Qwen despite large deficits; once-in-9 loses less writing (.12) than every write (.16) yet answers worse under falling widths; stochastic rounding (gain about 1) gives only half back on Falcon. Probably dead for the code comparison; at most a state-width price.

Ranking: G1 first (tied to the failure we see, cheap test), G2 second (needed for any state-versus-KV score), G3 and G4 weak.
