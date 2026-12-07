# Support policy 1.0.0

**Status:** accepted by the initial reviewer on 2026-11-30. All 30 cases in `data/policy_cases.json` are original synthetic, single-reviewer policy acceptance examples—not a benchmark or proof of model task adequacy. Reviewer: `initial_user`; no inter-reviewer agreement is claimed.

## Contract

Routing and urgency are separate tasks. The supported routes are `BILLING`, `DELIVERY`, `RETURNS`, `PRODUCT`, and `OTHER`; urgency is `LOW`, `NORMAL`, or `HIGH`. Human review is an explicit outcome with a policy-controlled reason, not a confidence score.

Read the whole message, especially negation, the requested remedy, and whether a statement is quoted. Keywords, anger, elongation, and capitalization are insufficient by themselves.

## Routing

| Label | Include | Do not use merely because |
|---|---|---|
| `BILLING` | Duplicate, missing, unrecognized, or incorrect charges; payment/transaction status; invoice/payment-credit questions. | An order is mentioned; the dominant actionable problem must be payment. |
| `DELIVERY` | Shipping/tracking, late or missing parcel, delivery attempt, address or delivery appointment. | A package is mentioned in a product question. |
| `RETURNS` | Return/exchange request, return pickup, wrong/damaged item when a return or exchange is desired. | Money is mentioned; a clear return/exchange intent takes precedence over its monetary consequence. |
| `PRODUCT` | Specifications, compatibility, availability, usage, warranty/product-condition questions, or safety hazard. | The customer is unhappy; route to the dominant request. Safety hazard also requires review. |
| `OTHER` | Out-of-scope requests, general feedback, or no supported dominant intent. | A support keyword appears without a supported actionable intent. |

For multiple independent actionable intents that require different teams, set `needs_review=true` with `multiple_intents` and route to the **dominant** intent, not simply the first one mentioned. Decide dominance in this order:

1. An intent that triggers a `HIGH` urgency rule (duplicate or unrecognized charge, payment captured with no order, immediate safety hazard) dominates intents that do not.
2. Otherwise apply the precedence notes in the table above (for example, a clear return/exchange intent dominates its monetary consequence).
3. Only if intents are still equally dominant, route to the one the customer mentions first.

Every reviewed `multiple_intents` label follows this rule, and none follows mention order alone: `delivery_05` (late delivery, then duplicate charge → `BILLING`), `dev_validation_004` (shipment tracking, then double payment → `BILLING`), and `dev_train_004` (refund status, then missing return pickup → `RETURNS`). No code applies this rule; it governs human labels only. If missing information changes the route, use `insufficient_information`; use `outside_policy` for unsupported or unsafe-to-automate situations.

## Urgency

| Label | Policy rule |
|---|---|
| `HIGH` | Reported duplicate or unrecognized charge; reported payment captured with no corresponding order record; explicit immediate product safety hazard. |
| `NORMAL` | Late/missing delivery, wrong/damaged product, return/exchange, or another service failure without a HIGH rule. |
| `LOW` | Product/availability/specification questions, ordinary tracking without a reported failure, general feedback, or out-of-scope requests. |

`HIGH` does not mean “no human review.” Unclear or unverifiable allegations, immediate hazards, and conflicting intents can require review. A clear duplicate-charge statement does not require review solely because it is HIGH.

## Language and counterexamples

- `عايز ألغي` requests cancellation; `مش عايز ألغي` explicitly rejects cancellation. They are not interchangeable.
- `لسه` often indicates an unresolved state; `خلاص` may signal resolution or emphasis depending on context.
- A quoted request (for example, a seller asking the customer to write “I want to cancel”) is not automatically the customer's own return request.
- `الفلوس اتخصمت مرتين والـ order لسه مش ظاهر` is `BILLING` / `HIGH`, with `needs_review=false` in this clear canonical example.
- “My money was deducted twice” is not LOW merely because its tone is polite; anger does not make a routine product question HIGH.
- For a wrong item when the customer asks to exchange it, route RETURNS/NORMAL rather than BILLING merely because a refund may follow.

## Reviewer acceptance

The reviewer must inspect every case's text, labels, rationale, and human-review outcome against this document. Corrections are recorded rather than silently rewriting evidence. A second reviewer and agreement metric remain optional future work; initial results are single-reviewer.
