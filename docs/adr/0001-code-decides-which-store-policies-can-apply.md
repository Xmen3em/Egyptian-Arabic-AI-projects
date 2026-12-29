# Code decides which store policies can apply

Code compares the order with each store policy and gives the writer only the policies that can still apply. The writer chooses from those and writes the text. We chose this over giving Qwen all policies and letting it judge, because the frozen classifier gives a broken item, a changed mind and an expired return the same team and urgency, and because a wrong date calculation would become a wrong promise to a customer. "A prompt is a request. Code is a rule" ([study guide](https://github.com/amitshekhariitbhu/ai-system-design/blob/4f95b706f13b6cc660e61b6d5bafe2bb765303e5/README.md#prompt-injection)).

## Consequences

- Each time limit needs a store policy for both sides: one for inside the limit and one for after it. Otherwise the reply could not explain that the time has passed.
- The training examples are built on this split, so changing it later means new training data.
- Code can only judge what is in the order. Whether an item is faulty is in the message, so the writer still decides that.
