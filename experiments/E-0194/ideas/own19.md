# Lead's own answer, round i19 (12-31 02:42), written before any other answer was read
Question: which small hybrids, and which FIRST test, show whether the method holds beyond GatedDeltaNet?
Models: (1) Nemotron-3-Nano-4B first: Mamba-2, reasoning, on disk, a harness exists, and the state is 3.3 x larger against KV than in Qwen, so the split between state and KV should come out differently: a rule fitted to Qwen would show. (2) Falcon-H1-1.5B-Deep: parallel Mamba-2 + attention in every layer. (3) Jamba (Mamba-1) last: no matrix head, needs another unit (a channel block); if its state is only 2.1 M elements, telling "state not worth lowering" is itself what a general rule must find.
First test, no answers yet, cheap: on given texts of the model's OWN uncompressed output
 a. gate: uncompressed does the counters / KOR logic / maths and puzzles (ends >= 85 %, right >= 40 % on at least one with median >= 3K tokens);
 b. codec: KL a token of the whole state at 8, 6, 4, 3, 2 bit, encoded at every write and once in 9 writes, same plain nearest codec, nothing fitted. If the fill queue does not lower KL at every width, contribution 2 is GDN's;
 c. price: forecast against measured KL of 24 single cuts (state heads and KV heads apart), rank >= .7 and sum within 2 x;
 d. queue: our joint order against PM-KVQ on 8-bit state and on GGA+PW state at equal bytes, .50, real gradual queue on given texts: KL <= .90 of the best rival, interval below 1.
Then answers on the task that passed the gate, .50, against the same rivals.
Method change now: drop the fitted write correction and the 2-bit dither from the GENERAL method (gain not shown; both are GDN fits), keep them only as a Qwen note. Then re-check on Qwen that nothing is lost.
Kills generality: c fails on Nemotron, or d is not below the best rival on two of the three families.
Risk: Mamba-2 at 8 bit is already .087 nats a token on the 9B: the 8-bit start may be too low there. If so the fill queue (once in 9 writes) must bring it down, or the state ceiling of 8 bit (user) is told as failing there.
