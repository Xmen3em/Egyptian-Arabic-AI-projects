# 08: Small Qwen 4B job

**What to build:** A small paid job shows that untrained Qwen 4B loads, writes valid drafts for a few tickets and stops at the end of its reply.

**Blocked by:** 06 (Draft checks)

**Needs the user:** Approve the cost.

**Status:** done (2027-01-02, evidence row P9-03b)

- [x] The user said yes to the cost and the time limit before the start.
- [x] Thinking is off and both end tokens are set.
- [x] Load time, seconds per reply, memory, tokens and cost are recorded.
- [x] The cost of ticket 09 is estimated from these numbers.
- [x] The result is recorded even if it fails.

Added to the plan of this ticket:

- [x] The prompt is in one versioned file, in two versions: only rules, and rules with three examples.
- [x] The tokens of all 93 prompts are counted for Qwen 4B and Nile-Chat.
- [x] Plain writing is compared with a forced JSON format on the same 12 tickets.
- [x] The script was tried here for free before the paid job.
- [x] A draft that cites a policy which holds for some items of the order only is refused. The user approved this on 2027-01-02.

Result: Qwen 4B loads, writes valid drafts and stops by itself. It took 7 seconds for a reply in the middle, and the job cost about $0.09. It missed the danger message in all 4 runs. 12 tickets prove nothing about quality.

Estimate for ticket 09 on `l4x1`, for one prompt: Qwen 4B 13 minutes and $0.17; Nile-Chat about 18 minutes and $0.24, not measured; Qwen 0.5B at most 13 minutes and $0.17, or free here in about an hour; templates free. Together about $0.60, and at most $1.20 with 30 minutes for each job.

Worth fixing in the prompt before ticket 09, in a new version: the mark "[not for every item]" was copied into a policy ID once; the phrases of the examples are repeated in the wrong place («ومقدّرين نساعد»، «ويسعدنا نسمع عن التأخير»); the last day is almost never told; danger is missed.
