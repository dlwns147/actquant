You are the research partner. Answer in at most 500 words, plain sentences, decide. You have not been told my view.
Project: long-output accuracy (MATH, ZebraLogic; cap 16,384 tokens) of Qwen3.5-4B (hybrid: 24 GatedDeltaNet layers + 8 attention layers, W4 AWQ weights) at a fixed runtime memory for recurrent state + KV cache. We sample with temperature 1, top-p .95, top-k 20, NO presence penalty.
The user points at the model card: thinking mode, general tasks: presence_penalty 1.5 ("to reduce endless repetitions"; "a higher value may occasionally result in language mixing and a slight decrease in model performance"), max output 32,768, hard maths 81,920; precise coding in thinking mode: temperature 0.6, presence_penalty 0. No separate row for maths in thinking mode. The user asks: is presence penalty not worth applying here?
Facts (all without penalty):
- With the exact (FP) state and W4 weights, unfinished at the cap: MATH + ZebraLogic 634 items: about 7 %; on 88 hard MATH items x 3 seeds about 27 %; on 200 non-benchmark development prompts 56 %. 7 MB plans on the development prompts: best plan HX1017 53 %, DB7 67.5 %, W5S 69 %.
- Unquantized W16 weights: only one run: 120 MATH items chosen because the W4 model had finished them: 5 of 120 unfinished, mean 6,117 tokens against 8,209 for W4.
- Unfinished maths texts are not loops (0.3 % loop). At 14,336 tokens the answer is already in hand in 95 % of MATH texts in every plan; ranking of the plans is who stops (closes the thinking).
- Cause found so far: certain recurrent-state heads hold the old thinking and that lowers the chance of closing; low-bit plans that make these heads forget finish more. Same text, same moment: closing chance rises.
- Presence penalty subtracts 1.5 from the logit of every token already generated. </think> has not been generated, so it is never penalised.
Questions:
1. What would the penalty do here, mechanically, to closing, to the answer content (numbers, puzzle names must be reused), and to a comparison of bit plans? Is "it reduces repetition" even the relevant effect when there are no loops?
2. Should it become our default setting, a separate condition, or stay out? Consider that our accuracy numbers (records of about 100 runs) are without it, that published rivals may use or not use it, and that the ranking of plans may be an artefact of not using the card's setting.
3. The cheapest decisive experiment: arms, items, numbers, a frozen decision rule and what each outcome changes for (a) the cause question and (b) the goal (bit allocation at fixed memory).
4. What could make this misleading?
