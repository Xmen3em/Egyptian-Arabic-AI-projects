# 09: Compare the writers

**What to build:** Templates, Qwen 0.5B, Qwen 4B and Nile-Chat answer the same 100 tickets. The project's owner sees which one is best and why.

**Blocked by:** 07 (Validation tickets and reading sheet), 08 (Small Qwen 4B job)

**Needs the user:** Approve the cost. Read 120 to 160 replies.

**Status:** ready-for-agent

- [ ] Code checks run on all 100 tickets for each writer.
- [ ] The user reads 40 replies from the templates, Qwen 4B and Nile-Chat. Qwen 0.5B is read only if at least half of its replies pass the code checks.
- [ ] The token count of the prompt is reported next to Nile-Chat's 2,048-token training limit.
- [ ] Cut-off and broken replies stay in the counts.
- [ ] The local page shows the saved Qwen replies for sample tickets.
- [ ] The report can be recomputed from the published answers.
