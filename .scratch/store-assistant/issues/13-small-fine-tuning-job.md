# 13: Small fine-tuning job

**What to build:** A small paid job shows that Qwen 4B trains on a few examples, saves its add-on and gives the same answers after loading again.

**Blocked by:** 10 (First 100 training examples)

**Needs the user:** Approve the cost.

**Status:** ready-for-agent

- [ ] The user said yes to the cost first.
- [ ] The length limit is measured on our examples, so no reply is cut off. The job stops if one would be.
- [ ] The base model is unchanged, and only the listed layers train.
- [ ] Speed, memory and cost are recorded, and the cost of ticket 14 is estimated.
