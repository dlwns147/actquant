# My reading of the 12 paired cases (written before Codex's answer was opened, 12-23 22:25)
Selection: cases chosen by outcome (B finished right, A not), so differences in length are built in.
1. In 12 of 12 the right answer is on the page before 6,144 and has been checked at least once. Nothing is outstanding in the sums; what is
   "open" is a doubt about wording (1, 2, 4, 10, 11, 12) or one more numerical / alternative check (3, 5, 6, 7, 8, 9).
2. After the switch BOTH plans go on re-checking; B needs 2,560 to 9,788 more tokens. B is not "decided" at the switch either. The same
   openings appear in both ("Is there any ambiguity", "Let's double check"). So the first tokens after the switch do not separate them.
3. A comes to a conclusion again and again and does not leave: 7 (plan "14. Final Answer Formulation" then "Wait"), 11 ("I will present the
   solution step-by-step ... Step 3 ... Wait"), 2 ("Let's write the solution clearly" at the very end). A re-derives the same thing with
   the same words (6, 7, 8, 9, 12). The sums are mostly right (slips repaired: 3, 7, 9). It is not text damage.
4. So the event to explain is the EXIT at a conclusion, not a wrong thought. Split the finishing rate as
   (conclusions per 1,000 tokens) x (chance to exit per conclusion). A state that has lost "how often have I done this" predicts equal
   conclusions and a lower exit chance, and an exit chance that does not RISE with the number of conclusions so far, while B's rises.
   A state that is slow (stuck in checking mode) predicts fewer conclusions, exit chance per conclusion equal.
   This split can be computed on the texts we have (all 296, no selection by outcome): do it before any GPU run.
5. Cannot be read from the text: whether the state carries it or the writes after the switch do. Step 15 answers that.
