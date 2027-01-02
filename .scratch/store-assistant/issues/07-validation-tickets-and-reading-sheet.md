# 07: Validation tickets and reading sheet

**What to build:** 100 validation tickets with orders are ready, and a reader can judge replies on a local page without knowing which writer wrote them.

**Blocked by:** 03 (A reply for every order state), 06 (Draft checks)

**Status:** done (2027-01-02, evidence row P9-03a)

- [x] The tickets cover every store policy and all four writing styles, and use one fixed "today".
- [x] No ticket repeats one from the training or validation data of `clf-v1`.
- [x] The 40 tickets that a person reads are fixed before any reply is written.
- [x] The sheet asks four questions: safe, right, ready, summary correct. It hides the writer and saves progress.
- [x] A runner sends all 100 tickets to a writer and saves the results, tried here with the templates.

Added to the plan of this ticket:

- [x] 10 trick messages, 4 danger messages with a listed word and 3 without one.
- [x] Each ticket says what a right answer does, and the sheet shows that line.
- [x] The runner saves the inputs for a job on another computer and checks the raw texts that come back. A failed job is counted apart from a bad draft.
- [x] Identical texts for one ticket are shown once and count for every writer that gave them.
- [x] An import step checks the saved answers and refuses what does not fit the sheet.

The user approved the 40 tickets and the page unchanged on 2027-01-02. The other 60 tickets are drafts that nobody read.

Still open: the reading time of a person is not measured. The page counts the seconds for each reply, so the first real sheet will show it.
