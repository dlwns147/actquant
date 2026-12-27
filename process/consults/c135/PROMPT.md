Round two on the cap criterion. Read process/consults/c134/PROMPT.md, your process/consults/c134/answer.md, the other's process/consults/c134/mine.md (project /login2-data/leesangjun/SJ/actquant/rloop). Read only.
Correction to yours: 4,672 L counts the exact window's 256 tokens twice; by the engine's ledger your caps are 46.3, 79.8, 137.2 MB.
Worry about yours alone: at that cap PM-KVQ never runs out, so it removes the very pressure that makes lowering the state useful, and we expect a tie. Worry about mine: the fraction is arbitrary and today's caps are all at its tightest corner.
Union: at length L with all KV at its lowest width, 2 bit, the cap is fixed by ONE number, the bits a state value may still have at the last token:
  C(L, s) = window 8.39 MB + 2-bit KV of L tokens + state at s bits a value.
  s = 9.3 (8 bit + queue): the state never has to be lowered = your criterion. s = 4.45 = today's caps (existing results reusable). s = 6.9: half way. (All heads at 2 bit: 3.7.)
  L 5,120: 38.7 / 42.5 / 46.3 MB; L 12,288: 72.2 / 76.0 / 79.8; L 24,576: 129.6 / 133.4 / 137.2.
So the axis is 'how much must the state give up by the end', the same three levels at every length.
In under 250 words: (1) accept, amend or reject, why; (2) does each length keep its own cap (existing results reusable, cost?) or does everyone share one; which first given that about 290 GPU-h are left and results are wanted soon; (3) the result that would show the axis was badly chosen.
