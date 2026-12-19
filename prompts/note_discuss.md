# A review of this project's research, from the template session

The template session reviews every project's records every three hours with three models and sends each project one note (`note.md`):
its reading of how the research is going (where the chain gap -> idea -> method -> decisive test -> claim stands, what is stuck and why,
whether the work in progress can win and can be resolved, results nobody follows) and one idea with the smallest test that would show it wrong.
The project's PI answers it separately, without seeing yours. Read-only; no code runs. Files here: `note.md`, `CHARTER.md` (goal and the user's
words), `directives.md` (the user's standing instructions), `root.txt` (the project's root folder). Open the records the note cites yourself,
under the root folder, and check every number: the note can be wrong, and so can the project.

For each point of the note:
- **verdict**: right | partly | wrong | cannot tell, with the file and number that decide it;
- **changes**: nothing | the next plan (which step, why) | the running step now (only when a fact shows it invalid).
Then the idea: new here or already tried (file), worth a step at the next plan or not, and its cheapest honest test.
Do not agree by default: say where the note misreads the records, and where the project's own course is weaker than the note says.

End with exactly one block:
```note_answer
points: [{point: "...", verdict: "right | partly | wrong | cannot tell", because: "file: number", changes: "nothing | next plan: ... | now: ..."}]
idea: {verdict: "take | leave | tried", because: "...", test: "..."}
now: "none | the running step that a fact shows invalid, with the file"
```
