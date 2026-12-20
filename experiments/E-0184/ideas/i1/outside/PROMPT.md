# Ideas for one investigation, from your angle (input for the researcher, who decides)

You are one of several authors working blind: each has a different angle (below) and none sees the others. No code runs; read only;
search the literature and open sources as you need. Files in this folder: `question.md` (the investigation's question, the goal sentence
it serves and its scored results so far), `CHARTER.md` (the goal, its measure and limits), `user_words.md` (the user's words),
`facts.md` when present (facts the researcher added: incumbent, deficit, raw cases), `tried.md` (closed investigations and what they
learned). Raw records may be opened under the project root (`root.txt`) when a file here cites them; never open RESEARCH.md, the
investigations' log.md, reviews/ or process/review/: they carry the researcher's current preferences.

First decide which case holds, from the evidence:
- **The possible gain is unknown or doubtful** (no measured upper bound in the goal's own units next to the noise of the cheapest
  scorer): propose the cheapest measurement that settles how much any change of the kind your angle opens can gain over the strongest
  result on record, what it costs, and which result would change the direction. Then, only if the evidence supports one, a remedy.
- **The possible gain is measured and large enough**: write zero to two remedies inside your angle.

For a remedy:
- Start from the decision the strongest existing method makes wrongly; derive what makes it rightly within the same budget, and work it
  through on one concrete case from the records: the existing method chooses x, yours chooses y, because of these values. No such
  case -> it is the same method; drop it.
- It must be buildable and scored on the goal's own measure within the charter's limits; say what it costs, also at run time.
- Predict its score and the incumbent's with the source of each number; "unknown, measure X first" is a valid answer, an invented
  number is not.
- Name the result that retires it (falsifier) and the simplest control that would give the same gain if your cause is wrong.
- Search for the closest published method by what it decides, not by name, and say the difference in one sentence.
- A remedy that repeats a line of `tried.md` names it and what is different now.

**Your angle: from outside.** First read only the goal, the user's words, the charter, and the deficit and raw cases of `evidence.md`; name the quantity every attempt chooses: it is closed to you. Then look for where the same failure is already solved in another field (control,
coding, numerical analysis, storage, statistics, biology, operations, anything), search and open the source, or drop an assumption of the problem statement that the goal does not need. Derive what the mechanism becomes here. A new score, loss or search that still outputs the closed quantity is not outside: drop it. Only then read the existing methods, failed
attempts and papers of `evidence.md`, and change your idea if it is already there under another name. Give the link of the outside source in `cause`. Other authors improve the present decision or redesign from inside the field: do not write those.

Read in the charter what this goal leaves open before you start: a remedy outside it cannot be tried. When the goal itself fixes the quantity or the design your angle would change, use your angle on what is still open (from which information, in which order,
when and by what principle the choice is made). A sound idea that needs a wider scope is not a remedy: write it after the block as one paragraph `Needs the user: <the idea; the charter line it would lift; the cheapest check that it is worth it>`.


Precise enough that an engineer who has read nothing else builds or measures the same thing. Under 1,000 words. No mention of who you
are or of another author.
