# 18: Shopify orders

**What to build:** The support agent can pick an order from a Shopify test store instead of the invented file.

**Blocked by:** 03 (A reply for every order state)

**Needs the user:** Create the test store and save the app ID and secret.

**Status:** ready-for-agent

- [ ] The app only reads orders and products. It never reads a name, a phone number, an address or an email.
- [ ] The code requests the 24-hour token itself. The ID, the secret and the token are never in the repo, the logs or the chat.
- [ ] The delivery date comes from the shipment and not from the order status.
- [ ] Without the secrets, or when Shopify fails, the invented orders are used and the page says so.
