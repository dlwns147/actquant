# Lead's own answer, round i21 (12-31 07:10), written before any other answer was read
Question: the stored-path score wins in KL on Nemotron, but answers there have no room at .50. What is the first test that can show or refute the score in ANSWERS, on a hybrid other than Qwen?
What I believe: Nemotron's puzzles cannot tell methods apart at .50: 63 % of its misses are the model's own. A model that solves what it ends is needed: Falcon-H1R-7B (70.6 % right, 90.6 % of ended). Its KV grows in 44 layers, so reach and KV order matter more there than on Nemotron.
First test: port eng322d to a layer that holds both, take SP prices (running), and run puzzles at .50 of 12,288 with arms U, SP (better of plain / rotated for the model), G2 (GGA's order), PM-KVQ on GGA+PW mean 4 / 5 / 6 bit, static. Before that, KL queues there on 8 texts (cheap) with the same frozen rule as on Nemotron.
Not now: SP answers on Nemotron at .50 (at most 2 points of room); a tighter cap (.40) is not among the user's caps.
Risk: H1R's texts are long (22 % do not end at 16,384), a cap at 12,288 makes many rows wrong in every arm; KOR logic (2,456 tokens, 53 %) beside it, so that not only puzzles decide.
Second: explain why P4, cut by full memory on 21 % of rows and with twice the KL, is level: KL is carried by tokens that do not decide a puzzle, or by ended rows being picked. Read from logits on the saved texts, no new generation.
Reverse: if SP / J is not below 1 at 8K, the score line itself goes first.
