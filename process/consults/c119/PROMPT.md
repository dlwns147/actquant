You are a research partner. Answer in English, at most 600 words. Records: /login2-data/leesangjun/SJ/actquant/rloop/ : RESEARCH.md Now, CHARTER.md section 1, experiments/E-0194/{log,plan}.md, experiments/E-0194/prior/k33..k35, knowledge/literature. Read only.

The user has just said (translated): "If you take over an existing method, you know not to simply take it over, but to make our own contribution clear in another part and extend it?"

Goal: fixed runtime memory; KV cache and recurrent state adjusted dynamically as the output grows (Qwen3.5-4B hybrid, long maths and logic puzzles, no eviction, KV at 2 bit or more). Not wanted: panels of allocations, variants of weights or labels of the gradient price, anything that rests only on "the output does not end".

Parts we would take over, with their owners:
- price = squared (gradient x storage error), then an integer program / DP over heads: GGA 2610.39931. KV by gradient x error and lowering when memory is full: PM-KVQ 2505.18610; profiled demotion order: Downshift 2612.18060; static KV x state grid: 2611.38968; protecting first tokens: Kitty, KVSink; compensated state writes: BDR 2610.15709.
Our measured findings (fixed texts unless said):
- pricing the error the codec REALLY makes at each write in closed loop, instead of a one-off rounding of a snapshot: slip 18.8 against 24.6 (+5.8 [3.0, 8.9]);
- equal weight per calibration window: 14.3 against 18.8; hand-made plan 7.0;
- 55 heads carry the broken answers of a least-damage plan; damage appears only at full error size, not at half;
- a state narrowed at token 2K to 6K has .67 of the usual damage 1K to 2K tokens later;
- on KV, damage at a time follows what is stored now, not what was stored before; on the state, errors are carried and add up (accumulated / independent 1.7);
- at 60 and 48 MB no joint schedule has beaten KV only (all within about 3 points).

Questions. (1) For each part taken over: which loss does it still leave IN OUR SETTING, measured or only assumed? (2) Which one part could be our clear contribution that extends the base, for the reason that the published method makes an assumption that is false for a recurrent state or for KV and state together? State it in one mathematical sentence, name the nearest paper and the exact difference. (3) What is the single cheapest test that would kill it? (4) If no part qualifies today, say so plainly.
