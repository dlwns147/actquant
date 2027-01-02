# Gap, hypothesis and idea for one investigation, from your angle (input for the researcher, who decides)

You are one of several authors working blind: each has a different angle (below) and none sees the others. No code runs; read only.
Files in this folder: `gap.md` (what a gap, a hypothesis and a solution are: follow it), `question.md` (the investigation's question,
the goal sentence it serves and its scored results so far), `CHARTER.md` (the goal, its measure and limits), `user_words.md` (the
user's words), `facts.md` when present (facts the researcher added: incumbent, deficit, raw cases), `near.md` when present (papers the
project has on file, nearest first; `near_rest.md`: the others), `tried.md` (what the project's other investigations, open and closed, tried and found, nearest first). Raw records may be opened under the project root (`root.txt`) when a file here cites them; never open
RESEARCH.md, the investigations' log.md, reviews/ or process/review/: they carry the researcher's current preferences.

Work in this order; each step rests on the one before, and each claim names its source (a file and line of ours, or a verified URL with
the passage, table or figure that supports it):
1. **Evidence.** Start from what is measured: what the strongest methods still lose here, the raw failures and the scored results (facts.md, question.md); for a goal
   that is a proof or a bound: the statement, its assumptions, what is proved and where the attempts fail.
   Then search the live literature by that failure and its possible causes, open the primary sources (papers, code, tables), and do not cite
   from memory: what is known, measured and by whom, on which models and settings.
2. **Question, then problem.** Treat the question in question.md as provisional. What would the project do differently under each plausible answer, and
   why would that advance the goal sentence? Can the proposed comparison distinguish those answers given the noise on record? If the comparison or the
   noise is unknown, name the cheapest measurement that would settle this. If a different question better serves the goal, state why and work from it.
   Then the problem (gap.md): what the best available today still loses, why the evidence leaves it open, and how much gain an answer
   could bring in the goal's own units (a measured upper bound next to the noise of the cheapest scorer; "unknown" when it is).
   If none can be defended, say `no defensible gap` and what measurement would find one; that is a valid answer.
3. **Hypothesis.** The cause you find best supported, and the strongest rival explanation. The cheapest intervention that tells
   them apart, and the result that kills yours. After a failed design: how much of the remaining loss your intervention would recover, and how much its simplest control would.
4. **Idea** (only when the gain is measured or the hypothesis supported; else stop at the measurement of step 2 or 3), zero to two:
   - start from the decision the strongest existing method makes wrongly, or the assumption the strong methods share; derive what makes it
     rightly, or makes it unnecessary, within the same budget, and work it through on one concrete case from the records: what the existing
     method does, what yours does, because of these values. No such case -> it is the same method; drop it;
   - buildable and scored on the goal's own measure within the charter's limits; say what it costs, also at run time;
   - its M and U against the incumbent (`gap.md`, last section), U with the source of each number; "unknown, measure X first" is valid, an invented number is not;
   - name the result that retires it and the simplest control that would give the same gain if your cause is wrong;
   - the nearest published method by what it decides, not by name (opened, with its link), and the difference in one sentence;
   - an idea that repeats a line of `tried.md` names it and what is different now.

Your angle (below) shapes the hypothesis and the idea; the evidence and the problem come first, whatever the angle.

**Your angle: from outside.** First read only the goal, the user's words, the charter, and the deficit and raw cases of `facts.md`; name the quantity every attempt chooses: it is closed to you. Then look for where the same failure is already solved in another field (control,
coding, numerical analysis, storage, statistics, biology, operations, anything), search and open the source, or drop an assumption of the problem statement that the goal does not need. Derive what the mechanism becomes here. A new score, loss or search that still outputs the closed quantity is not outside: drop it. Only then read the existing methods, failed
attempts and papers of `facts.md`, and change your idea if it is already there under another name. Give the link of the outside source in `cause`. Other authors improve the present decision or redesign from inside the field: do not write those.

Read in the charter what this goal leaves open before you start: a remedy outside it cannot be tried. When the goal itself fixes the quantity or the design your angle would change, use your angle on what is still open (from which information, in which order,
when and by what principle the choice is made). A sound idea that needs a wider scope is not a remedy: write it after the block as one paragraph `Needs the user: <the idea; the charter line it would lift; the cheapest check that it is worth it>`.


Precise enough that an engineer who has read nothing else builds or measures the same thing. Under 1,200 words. No mention of who you
are or of another author.
