# 06: Draft checks

**What to build:** A draft from any writer is checked by code. A bad draft is replaced by the template reply, and the support agent sees why.

**Blocked by:** 02 (Store policies and time limits)

**Status:** ready-for-agent

- [ ] Every writer returns `summary`, `reply`, `policy_ids` and `missing_information`.
- [ ] A draft fails if a cited policy is not a possible one, if a number, amount or date in the reply has no source, if the reply is empty, too long or not mostly in Arabic script, or if the format is broken.
- [ ] Numbers are found in Western digits, Arabic digits and Arabic words.
- [ ] Invisible characters are removed from the ticket and from the draft.
- [ ] Each check has a test that passes and one that fails, with a stand-in writer.
- [ ] Trick messages have no effect beyond the text of the draft.
- [ ] When the writer cites `SAFE`, the support agent gets the safety reply and not the writer's text. (Moved here from ticket 04, because no writer could cite a policy yet.)
