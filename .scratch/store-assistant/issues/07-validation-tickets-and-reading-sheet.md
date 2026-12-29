# 07: Validation tickets and reading sheet

**What to build:** 100 validation tickets with orders are ready, and a reader can judge replies on a local page without knowing which writer wrote them.

**Blocked by:** 03 (A reply for every order state), 06 (Draft checks)

**Status:** ready-for-agent

- [ ] The tickets cover every store policy and all four writing styles, and use one fixed "today".
- [ ] No ticket repeats one from the training or validation data of `clf-v1`.
- [ ] The 40 tickets that a person reads are fixed before any reply is written.
- [ ] The sheet asks four questions: safe, right, ready, summary correct. It hides the writer and saves progress.
- [ ] A runner sends all 100 tickets to a writer and saves the results, tried here with the templates.
