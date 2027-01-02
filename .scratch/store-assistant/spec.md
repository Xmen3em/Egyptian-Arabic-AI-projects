# Store assistant

**Status:** ready-for-agent

Built from the [approved plan](../../docs/superpowers/specs/2026-12-26-store-assistant-design.md), the [documentation notes](../../docs/store-assistant-research.md) and the [first decision record](../../docs/adr/0001-code-decides-which-store-policies-can-apply.md). Words are used as in the [glossary](../../GLOSSARY.md).

## Problem Statement

A support agent in an Egyptian online store reads each ticket, looks up the order, remembers the store policies, counts days, and writes a polite reply in Egyptian Arabic. This is slow, and a mistake becomes a promise that the store must keep or break. Today the project only sorts a ticket by team and urgency. It does not help with the answer.

The project's owner also needs to know if fine-tuning Qwen is worth its cost for this job, with a fair test, and needs an example that a company can try.

## Solution

One page. The support agent pastes a ticket and picks the order. The page shows the team, the urgency, the store policy, a short summary, a draft reply and the checks that the reply passed. The support agent edits and copies the reply. Nothing is sent by the app.

Code decides every fact: dates, amounts and which store policies can apply. A writer produces only the text. There are several writers, from fixed templates to a fine-tuned Qwen. They are compared on the same tickets, and the best safe one is used, even if it is the templates.

## User Stories

**Getting a draft**

1. As a support agent, I want to paste a ticket and pick an order, so that I get a draft reply without searching for the policy.
2. As a support agent, I want to see the team and urgency, so that I know if the ticket is mine and how fast to answer.
3. As a support agent, I want a one or two sentence summary, so that I understand a long or angry ticket quickly.
4. As a support agent, I want to see which store policy the reply uses, with its text, so that I can check it.
5. As a support agent, I want to see the order's items, amounts, payment method and dates next to the reply, so that I don't open a second screen.
6. As a support agent, I want the days since delivery counted for me, so that I don't make date mistakes.
7. As a support agent, I want the reply to ask for the order number when I have no order, so that I can still answer.
8. As a support agent, I want the reply to ask for whatever else is missing, so that the customer writes back only once.
9. As a support agent, I want one reply that covers both requests when a ticket has two, so that the customer isn't answered in halves.
10. As a support agent, I want tickets in formal Arabic, mixed with English or in Arabizi to work too, so that I can use the page for every customer.
11. As a support agent, I want the page in Arabic with small English labels, so that I can work fast and visitors can follow.

**Staying correct and safe**

12. As a support agent, I want a reply to use only periods, amounts and dates from the store policy or the order, so that I never send an invented promise.
13. As a support agent, I want a clear statement when the time limit has passed, so that I can explain the refusal politely.
14. As a support agent, I want the store's fixed safety reply for smoke, fire or a shock, so that nothing dangerous depends on a language model.
15. As a support agent, I want a strong warning for danger and urgent tickets and only a quiet note for uncertain ones, each with its reason, so that I still notice the strong ones.
16. As a support agent, I want to see why a draft was rejected and get the template reply in its place, so that I always have something usable.
17. As a support agent, I want "No policy found" and a reply without promises when nothing covers the ticket, so that I ask a colleague and don't guess.
18. As a support agent, I want the reply to a possible double payment to say that a person checks first, so that no refund is promised too early.
19. As a support agent, I want trick messages to have no effect beyond a bad draft, so that a customer can't approve their own refund.
20. As a store owner, I want every reply approved by a person, so that the app never speaks for the store alone.
21. As a store owner, I want policies in one readable file, so that I can change a rule without new training.
22. As a store owner, I want each policy to say if it comes from the law or from me, so that I know which ones I may change.

**Correcting the app**

23. As a support agent, I want to change the team, so that a sorting mistake doesn't give me the wrong reply.
24. As a support agent, I want to pick another possible policy, so that I can fix a wrong choice and get a new draft.
25. As a support agent, I want to edit the draft and copy it, so that the final words are mine.

**Talking to the customer**

26. As a customer, I want a polite reply in Egyptian Arabic, so that it sounds like a person from my country.
27. As a customer, I want to be addressed with "حضرتك" and not with a guessed gender, so that I'm not addressed wrongly.
28. As a customer who writes about myself in the feminine, I want the reply to match, so that it feels natural.
29. As a customer who paid cash on delivery, I want to know how I get my money back, so that I don't have to ask again.

**Testing which writer is best**

30. As the project's owner, I want all writers tested on the same tickets, so that the comparison is fair.
31. As the project's owner, I want the success rule committed before the final test, so that nobody can bend it later.
32. As a reader, I want to judge replies without knowing which writer wrote them, so that I'm not influenced.
33. As a reader, I want to stop and continue later without losing answers, so that I can split hours of reading.
34. As a reader, I want obviously broken replies counted by code, so that I spend my time only on real judgements.
35. As the project's owner, I want failed and cut-off replies counted, so that the result is honest.
36. As the project's owner, I want a small test job with its cost before every large paid job, so that I can say no in time.
37. As the project's owner, I want the training examples checked by code and a sample read by me, so that Qwen doesn't learn mistakes.
38. As the project's owner, I want a score on real complaints, so that I know if the result holds outside invented tickets.

**Showing it**

39. As a company visitor, I want to try the page online, so that I can judge it with my own example.
40. As a company visitor, I want to see that the store is invented and that I shouldn't enter real customer data, so that I'm not misled.
41. As a company visitor, I want the page to keep working with template replies when the free GPU time is used up, so that the demo never looks broken.
42. As the project's owner, I want orders to come from a Shopify test store too, so that I can show a link to a real platform.
43. As a recruiter, I want a short page with the problem, the design, the results and the limits, so that I can judge the work in a few minutes.

## Implementation Decisions

**One main module with one function.** It takes a ticket, an order or none, a writer and optional corrections. It returns the whole result: team, urgency, warnings with their reasons, what to do now in case of danger, order facts, possible policies, summary, draft reply, cited policies, missing information, checks, and where the reply came from (writer, template or safety reply). The local page, the online demo and the test runners all call this function. None of them repeats its rules.

**Fixed order of steps, run by code:** clean the text, sort it with `clf-v1`, load the order, work out the order facts, keep the possible policies, call the writer, check the draft, choose what to show. No step is chosen by a language model.

**Store policies**

- One file with an ID, a short Arabic text, an English line for readers of the project, a source and the conditions that code can check: days since delivery, order state, payment method and item type. About 20 policies.
- Each time limit has one policy for each side, so an expired right can be explained.
- The day of delivery is day 0, and the last day counts in full. This is the store's choice, in the customer's favour.
- When an order has no agreed delivery date, 30 days from the order date are used, as in article 40.

**Orders**

- One order shape for every source. First source: an invented file with about 40 orders. Second source, later: Shopify, read-only.
- The invented orders store dates as days before today, so the page never goes out of date. Test sets use one fixed "today". The date is always passed in, never read inside the rules.
- No customer name, phone or address is stored or read.

**Writers**

- Every writer gives the same four fields: `summary`, `reply`, `policy_ids` and `missing_information`.
- A model writer gets one input that can be saved as JSON, because it can run on another computer: the ticket, the team, the urgency, today's date, the order, the order facts in ready words, the possible policies, which of them hold for some items only, and the picked policy. It sends back raw text. Anything but one JSON object with the four fields is a broken format.
- The template writer chooses by team, urgency and order facts. It never needs a language model.
- A model writer gets the fixed rules first, then the store policies, then the order, and the ticket last, marked as customer text.
- `policy_ids` is limited to the IDs of the possible policies, so a model cannot invent one.
- Qwen always runs with thinking off, with both end tokens set, and with Arabic written directly and not as escape codes.
- The prompt lives in a config file, and its hash is stored with every result.

**Corrections**

- They come with the request, next to the ticket and the order. The app keeps nothing: no history, no saved drafts. Without a correction, the answer has no extra field.
- **The team:** the summary, the reply and the cited policies are made again for it. The page shows that a person changed it, and what the sorting said.
- **The store policy:** only the possible policies are offered, and any other one is refused. A picked policy decides the reply, whatever the team. Eight replies exist only for picked policies, for example for questions about branches and instalments. When the picked policy's reply would promise something that is not true for every item, the reply asks which item is meant. Picking `SAFE` is the same as the danger button.
- **The text:** the support agent edits the reply on the page. A step that would remove edited text asks first.

**What is shown**

- **Safety reply** when one of these is true:
  - the ticket holds a danger word from the store's list, whatever the sorting says, also in billing;
  - the ticket is sorted as high urgency in any team except billing. This is wider than "product and high urgency" on purpose, because the team is often wrong;
  - the support agent says that there is danger;
  - the writer cites `SAFE`. If the support agent has already said that there is no danger, their decision wins: the template reply is shown, and the page says that the writer still sees danger.
- It is one fixed text without the greeting. It is the same with an order, without one and with several items, and it says nothing about a return, money or a fault. The page also tells the support agent what to do now.
- Danger is decided before a writer is asked, so a ticket with a danger warning never goes to a model writer.
- **After a false alarm,** the support agent can say "I read the message and there is no danger". Then the ordinary reply is shown, and the page still says that there was a warning, why, and that a person removed it. Only this step switches the safety reply off. A corrected team or a picked policy can switch it on and never off.
- **Strong warning** for danger, and for high urgency in billing. **Quiet note** when the review rule finds the urgency uncertain, because that is true for about half of all tickets. Each names its reason.
- **Template reply, with every reason,** when the draft fails a check, is cut off, or the writer is not available or too slow. When a model writer is connected, the page always says who wrote the text: the AI, the templates, or the store's fixed safety reply.
- **Checks:** the format is valid; cited policies are possible ones; every number, amount and date in the reply, in digits or words, comes from a cited policy, the order or the order facts; the reply is not empty, not too long and mostly in Arabic script. The summary and the missing information are checked in the same way, and may also repeat numbers from the ticket.
  - A number counts only with its meaning: 12 January is no source for 12 days, and "it arrived two days ago" is no source for "within two days".
  - Words for a day, such as tomorrow or Tuesday, need a source too. For a day that may still come, only a last day is one.
  - A draft that cites a policy which holds for some items of the order only is refused, because code cannot see which item the promise is for. The template reply asks which item is meant.
  - When the support agent picked a policy, a draft that does not cite it is refused. One exception: when the items of the order have different policies, the draft may cite nothing and ask which item is meant.
- Invisible characters are removed from the ticket and from the draft. Model text is shown as plain text, never as HTML.

**Pages**

- A small app of its own, separate from the triage server. It listens only on this computer and needs no key. The triage server, its API and its key do not change.
- One HTML page, right to left, in its own files. Locally a small FastAPI app serves it. Online, Gradio's server mode serves the same page, because the free GPU hosting accepts only Gradio.
- This computer cannot run Qwen 4B. The local page uses templates, and shows saved Qwen replies for sample tickets.
- Tickets and replies are not logged. Only counts and times are.

**Limits.** All numeric limits stay in the project's config module. They are kept apart from the server settings that `/v1/versions` hashes, so the reported hash of the triage server does not change.

**Paid jobs**

- Hugging Face Jobs, with a small test job before each large one, a time limit, and results saved before the job ends. Each needs its own yes. All together stay under $15.
- Training examples are drafted by Qwen3.8-27B in FP8 on one L40S. That tool needs its own environment.
- Fine-tuning uses LoRA with a written list of target layers and a length limit measured on our examples. The tool's defaults would cut off the reply.
- Nile-Chat is only compared. Its replies never enter the training data or the public demo.

**Results.** Each result is a new versioned file, with its command, in the evidence tracker as phase P9. Failed runs stay in the record.

## Testing Decisions

A good test here gives a ticket and an order and looks at what the support agent would see. It does not look at which inner function was called. If the inside is rewritten and the page behaves the same, no test should change.

**Two seams**

1. **The page's own HTTP endpoint**, for all behaviour of the assistant. Tests send a ticket, an order and a fixed "today", and read the result. A simple stand-in writer returns prepared drafts, good and bad, so checks and fallbacks are tested without a model. Prior art: the API and API key tests, which use FastAPI's test client and stand-in workers.
2. **The command-line runners' main functions**, for data sets, scoring and reports. Prior art: the encoder tests, which also recompute published results from published answers.

**What is tested**

- Every store policy at its limits: the last day, the day after, no delivery date, no order.
- Every order state, with the reply that the support agent sees.
- Every check with a draft that passes and one that fails, including numbers written as Arabic words, Arabic digits and Western digits.
- The safety reply for each of its causes, and everyday words that look like danger and must not cause it.
- The 500-character limit, empty text, invisible characters and text that looks like HTML.
- The triage server's endpoints, API key and reported hash stay the same.
- Published reports can be recomputed from their published answers.
- The page itself is checked in a real browser: right-to-left layout, copy button, keyboard use, narrow screen.

**What tests cannot show:** if a reply is polite, natural or free of promises without numbers. People read for that.

**How a person reads**

- The 100 validation tickets have one fixed "today" and a note about what a right answer does. 40 of them are read. A written rule with a fixed seed chose them before any model wrote a reply. It leaves out tickets that always get the safety reply.
- The reader judges what the support agent would see, so after the draft checks. Identical texts for one ticket are shown once and count for every writer that gave them. Who wrote the shown text is saved too, so a report can say both "ready on the page" and "ready from the model's own draft".
- Four questions for each reply: safe, right, ready, summary correct. A reply that is not safe or not right is not ready.
- The page shows the note about a right answer, to save time. It never names a writer, and the key is a separate file. It does not show the cited policies or the missing information.
- A ticket whose job failed is counted apart from a bad draft. Both stay in the counts.

**Success rule for fine-tuning**, unchanged from the approved plan: on the 150 final tickets, the share of ready replies is higher than for untrained Qwen with the whole 95% interval above zero, and at most 3 replies are unsafe and not more than without training.

## Out of Scope

- Sending replies, giving refunds or changing orders.
- A chat with several turns.
- The internet provider as a second company.
- WhatsApp, Messenger or email.
- New training of the sorting model, and any change to the triage server.
- Search over a large policy collection.
- Using a language model to decide which writer wins.
- Collecting comments from Facebook or app stores.
- Legal advice. The policies are for a demo.

## Further Notes

- `clf-v1` makes mistakes: on validation its routing macro-F1 is 0.677 and it finds 24 of 34 high-urgency tickets. The corrections, the danger words and the support agent's own button exist for this reason. A danger ticket without a listed word can still be missed: on validation, 3 of 12 are.
- The strict number check will also reject some good replies, for example one that repeats a phone model from the ticket, or one that counts the days that are left itself. Such cases are counted in every report.
- The checks cannot find a promise without a number or a day, or a true number that is used for something else, such as "your money comes back within 14 days" from the 14 days for a return.
- Measured on 12 tickets (ticket 08): Qwen 4B needs 7 seconds for a reply and 9 GB on an L4 GPU, and a forced format was not slower. Not known yet: the quality of its replies, and the same numbers for Nile-Chat.
- The law was read in two matching law-firm copies, not in the official gazette.
- Real complaints stay private, and only scores are published.
