# Lead's own answer, round i16 (12-30 19:40), written before any other answer was read
What the results say: an allocation changes content only where a text must READ ITS OWN FAR-BACK OUTPUT. KOR logic, maths and puzzles restate what they need shortly before using it, so an error in old KV or state costs length, not content. More tasks of the "think, then answer" kind will repeat this.
First step: gate published tasks whose output IS a long chain of states, thinking off, graded step by step by a small program, length set by the task:
 a. Tower of Hanoi, checker jumping, blocks world (Illusion of Thinking, 2506.06941): the solution algorithm is given in the prompt; every move needs the present state, which stands only in the model's own output. Graded: share of moves legal before the first error, and whole solution right.
 b. Execution traces of small programs with several variables (CRUXEval 2401.03065 kind of task, made longer): each step needs the last value of a variable written many steps before.
 Frozen gate on the uncompressed model: ends >= 85 %, step accuracy 50 to 95 %, median 4K to 16K tokens, no judge. One vLLM run each, about 15 minutes, on gs14.
 Then, on a task that passes: uncompressed, X, and the best settled rival at .50. Room = uncompressed - X >= 4 points of right steps, interval above 0.
If one passes and X loses content: the paired exchange of round i15 (at each KV 3 > 2 decision cut the KV, or the same bytes of state steps; compare the KL and the log-prob of the values read back) is run on that task, to see whether the state / KV rate of the price is wrong for read-back.
If none passes: the counters stay the task that judges content, told as our own diagnostic; KOR logic is the published check that nothing is lost; the exchange test runs on the counters. No third round of task search.
Not first: a cap under .50 (floor .535: reach only); more rivals or seeds on KOR logic.
