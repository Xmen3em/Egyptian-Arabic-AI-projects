# 01: First working page

**What to build:** A support agent opens a page on this computer, pastes a ticket, picks an order and gets the team, the urgency, the order, the store policy, a summary and a template reply. The slice is thin: a few orders and one store policy, `RET-14`. Everything else gets a reply that a colleague will check, without a promise.

**Blocked by:** None (can start immediately)

**Status:** done (2026-12-30, evidence row P9-01)

- [x] The page opens without a key and answers only requests made to this computer.
- [x] A return within 14 days of delivery cites `RET-14` and gives the last day. Day 14 still counts, and day 15 does not.
- [x] A ticket that `RET-14` doesn't cover shows "No policy found" and a reply with no promise and no deadline.
- [x] Empty text, control characters, text over the limit and an unknown order are refused with a clear message.
- [x] The page is right to left, with Arabic labels and small English ones, and says that the store is invented and that real customer data doesn't belong here.
- [x] Text from a ticket is shown as plain text, never as HTML.
- [x] The triage server's endpoints, key and reported hash are unchanged.
