# 06: Draft checks

**What to build:** A draft from any writer is checked by code. A bad draft is replaced by the template reply, and the support agent sees why.

**Blocked by:** 02 (Store policies and time limits)

**Status:** done (2027-01-02, evidence row P9-02e)

- [x] Every writer returns `summary`, `reply`, `policy_ids` and `missing_information`.
- [x] A draft fails if a cited policy is not a possible one, if a number, amount or date in the reply has no source, if the reply is empty, too long or not mostly in Arabic script, or if the format is broken.
- [x] Numbers are found in Western digits, Arabic digits and Arabic words.
- [x] Invisible characters are removed from the ticket and from the draft.
- [x] Each check has a test that passes and one that fails, with a stand-in writer.
- [x] Trick messages have no effect beyond the text of the draft.
- [x] When the writer cites `SAFE`, the support agent gets the safety reply and not the writer's text. (Moved here from ticket 04, because no writer could cite a policy yet.)

Added to the plan of this ticket:

- [x] A model writer gets one input that can be saved as JSON and sends back raw text. No model is connected yet.
- [x] Words for a day without a number, such as tomorrow or Tuesday, need a source too.
- [x] The summary and the missing information are checked like the reply, and may also repeat numbers from the ticket.
- [x] A writer that is not available or too slow gives the template reply. Any other error is not hidden.
- [x] When the support agent said "no danger" and the writer still cites `SAFE`, the person's decision wins and the page says so.
- [x] The page says who wrote the text, and gives every reason when a draft was refused.
- [x] Every template reply passes the same checks, and without a model writer no answer changed.

The user approved all new texts unchanged on 2027-01-02.

Still open: in an order with different items, a draft may cite a policy that holds for one item only.
