# 02: Store policies and time limits

**What to build:** The store has its full set of about 20 store policies. For each order, code works out which ones can still apply, and the support agent sees a clear statement when a time limit has passed.

**Blocked by:** 01 (First working page)

**Needs the user:** Read the policies.

**Status:** done (2026-12-30, evidence row P9-02a)

- [x] Every policy has an ID, a short Arabic text, an English line, a source (an article of the law, or the store's choice) and conditions that code can check.
- [x] Each time limit has one policy for each side.
- [x] Tests cover the last day, the day after, an order that has not arrived, and an order without an agreed delivery date (30 days from the order date).
- [x] `REF-COD` covers refunds for cash on delivery.
- [x] The user has read every policy, and the changes they asked for are in.
