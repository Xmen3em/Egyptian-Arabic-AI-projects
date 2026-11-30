# Contributing

Use Python 3.12 in an isolated environment. Add a failing test before changing production behavior, then run the full test suite before committing.

## Data and labels

- Never commit real customer tickets, credentials, private test material, or unapproved Internet data.
- Original/synthetic and Internet-derived examples require explicit provenance.
- An automatic label is a draft, not reviewed truth. Only a recorded reviewer can mark it reviewed.
- Keep all variants of a scenario in one split and distinguish scenario counts from surface-form counts.
- Do not tune prompts, adapters, or model selection from individual frozen-test failures.

## Claims

Report negative and unsupported outcomes. Preserve raw results, environment/model hashes, and the command used to produce every result. Do not call a recorded trace live inference.
