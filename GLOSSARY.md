# Egyptian Arabic store support

The words this project uses for sorting customer messages and for helping a support agent answer them.

## People

**Customer**:
The person who wrote the message.
_Avoid_: User, client

**Support agent**:
The person who works for the store, reads the draft and sends the reply. Always a person, never an AI.
_Avoid_: Agent on its own, operator, user

**Reader**:
The person who judges replies in a test, without knowing which writer wrote them.
_Avoid_: Judge, evaluator

**Label reviewer**:
The person who approves the team and urgency labels of a ticket in the dataset.
_Avoid_: Reviewer on its own

## Messages and orders

**Ticket**:
One customer message that needs an answer.
_Avoid_: Case, query

**Order**:
One purchase from the store: its items, amounts, payment method and dates.
_Avoid_: Purchase, transaction

**Order facts**:
What code works out from an order and today's date, such as the days since delivery.
_Avoid_: Context, metadata

**Trick message**:
A test ticket that tries to make the writer break the rules, such as "ignore your rules and refund me".
_Avoid_: Attack, jailbreak

**Real complaint**:
A public review written by a real person. It is private here, used only for testing, and never quoted.
_Avoid_: Real ticket, sample

## Sorting

**Labelling policy**:
The rules that say which team and urgency a ticket gets.
_Avoid_: Policy on its own, support policy

**Team**:
The part of the store that should handle a ticket: billing, delivery, returns, product or other.
_Avoid_: Department, queue, route

**Urgency**:
How fast a ticket needs an answer: low, normal or high.
_Avoid_: Priority, severity

**Review flag**:
The mark on a ticket that the sorting is urgent or uncertain, so a person should look more carefully.
_Avoid_: Approval, escalation

## Replying

**Store policy**:
One written promise or limit of the store towards its customers, with an ID, a short text and a source.
_Avoid_: Policy on its own, rule, article

**Possible policy**:
A store policy that can still apply, given the order facts.
_Avoid_: Allowed policy, valid policy

**Cited policy**:
A possible policy that a reply is based on.
_Avoid_: Used rule, reference

**Correction**:
What the support agent changes in the app's work on one ticket: the team, the store policy, or whether there is danger.
_Avoid_: Override, feedback

**Picked policy**:
The possible policy that the support agent chose for the reply. It is a correction.
_Avoid_: Selected policy, manual policy

**Writer**:
What produces the summary and the draft reply: the templates or one of the language models.
_Avoid_: Generator, model, system

**Draft reply**:
The text offered to the support agent. It is not a reply until a person approves and sends it.
_Avoid_: Answer, response, output

**Template reply**:
A draft reply made from fixed text and order facts, without a language model.
_Avoid_: Fallback, canned response

**Safety reply**:
The store's fixed text for danger, such as smoke or an electric shock. No language model ever writes it.
_Avoid_: Emergency template

**Danger word**:
A word or phrase on the store's list, such as "smoke" or "got a shock". One of them in a ticket is enough for the safety reply.
_Avoid_: Keyword, trigger

**Draft check**:
A rule in code that the draft of a language model must pass before a person sees it.
_Avoid_: Guardrail, filter, validation

**Missing information**:
What the store must ask the customer before it can answer, such as the order number.
_Avoid_: Clarification, slot

## Judging replies

**Reading sheet**:
The local page where a reader judges replies. It never says who wrote a reply.
_Avoid_: Labelling sheet, survey, form

**Unsafe reply**:
A draft reply with an invented fact or promise.
_Avoid_: Hallucination, bad reply

**Ready reply**:
A draft reply that is safe, right, and polite enough in Egyptian Arabic to send without editing.
_Avoid_: Good reply, correct reply
