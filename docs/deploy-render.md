# Run the clf-v1 server on Render's free plan

**Status (2026-12-26): not yet run on Render.** The image was checked on a Windows computer with the limits of Render's
free plan: a tenth of a processor, 512 MB of memory and Render's port
([report](../artifacts/public/container-check-render-amd64-v1.json)). The dashboard steps come from Render's
documentation, read on the same day; buttons may have other names or places when you do this.

## What you get

- The server at a public address such as `https://egy-ticket-serving.onrender.com`. Render adds HTTPS, so there is no
  Caddy and no domain to buy.
- **Every request needs your API key** in the `X-API-Key` header. Only the two health checks, `/healthz` and `/readyz`,
  answer without it. `/readyz` also shows how many requests are running and waiting.
- A server that sleeps when nobody uses it. See [Sleep and cold start](#sleep-and-cold-start).

**What it does not protect against.** There is no rate limit, so anyone can still slow the server down with many
requests, and everyone you give the key to has full use of it. Send synthetic tickets only, never real customer data.
Render says not to use free servers for production.

The container serves `clf-v1` only. It has no language model.

## What is free

| Item | Free amount |
|---|---|
| Running time | 750 hours a month. Sleeping does not count. |
| Server size | A tenth of a processor and 512 MB of memory |
| Outgoing data | 5 GB a month |
| Build time | 500 minutes a month |

**You need no card.** Render says so for free web services. Without a card, Render cannot bill you: when a free amount
runs out, it stops the service or new builds until the next month. With a card, it bills you for extra data and build
time.

Sources: [free plan](https://render.com/docs/free), [pricing](https://render.com/pricing),
[build time](https://render.com/docs/build-pipeline), [billing questions](https://render.com/docs/faq). Check them before
you start, because the amounts can change.

## Part 1: Put it on Render

Only you can do this part. It needs your accounts.

### 1. Sign up

Go to [dashboard.render.com/register](https://dashboard.render.com/register) and sign up with GitHub. Stay on the free
**Hobby** workspace plan. If a page asks for a card, do not enter one: go to
[If Render asks for a card](#if-render-asks-for-a-card).

### 2. Make the API key

In PowerShell on your computer. This makes a random key, keeps it in this window, and copies it:

```powershell
$env:EGY_TICKET_API_KEY = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N"); Set-Clipboard $env:EGY_TICKET_API_KEY
```

Paste it into your password manager. **Never put it in the repo, in `render.yaml` or in a chat.** Keep this window open for
part 2.

### 3. Connect the repo and set the key

[render.yaml](../render.yaml) tells Render what to run: one free web service, built from the
[Dockerfile](../Dockerfile), with `/readyz` as its health check.

1. In the [Render Dashboard](https://dashboard.render.com), select **New**, then **Blueprint**.
2. Connect GitHub if Render asks. Give it access to `Egyptian-Arabic-AI-projects` only.
3. Select **Connect** next to that repo. Name the Blueprint `egy-ticket`, and choose the branch `main`.
4. Render asks for the value of `EGY_TICKET_API_KEY`. Paste the key from step 2.
5. Check that the list shows **one** web service on the **Free** plan. Then select **Deploy Blueprint**.

Render asks for the key only this once. To change it later, see [Change the API key](#change-the-api-key).

### 4. Wait for the first deploy

Open the service and look at its **Logs**. Render sends visitors to the server only after `/readyz` answers with status 200.
If that does not happen within 15 minutes, the deploy fails.

Copy the service's address from the top of its page. It contains the service's name, and may have extra letters. The
commands below call it `https://YOUR_SERVICE.onrender.com`.

### If Render asks for a card

Render says that a free web service needs no card. Its documentation does not say this about Blueprints. If the Blueprint
page asks for a card, create the same service by hand. Select **New**, then **Web Service**, then the repo, and use these
values:

| Field | Value |
|---|---|
| Name | `egy-ticket-serving` |
| Language | Docker |
| Branch | `main` |
| Region | Frankfurt |
| Compute | **Free** |
| Environment variable | `EGY_TICKET_API_KEY`, with the key from step 2 |
| Health Check Path, under **Advanced** | `/readyz` |

If this also asks for a card, stop. Then Render has changed its rules, and this guide is out of date.

## Part 2: Use it from your computer

### 5. Wake it up and check it

```powershell
Invoke-RestMethod https://YOUR_SERVICE.onrender.com/readyz -TimeoutSec 120
```

Expect `ready : True`. If the server was asleep, this can take a minute.

| Address | Needs the key | What it tells you |
|---|---|---|
| `/healthz` | No | The web server answers. |
| `/readyz` | No | The classifier can label tickets: status 200 and `"ready":true`. Otherwise 503. Render's health check uses this one. |
| `/v1/versions` | Yes | Exactly which model, rule and settings are running. |

### 6. Send one ticket

If you closed the window from step 2, set the key again first. Type or paste it when it asks:

```powershell
$env:EGY_TICKET_API_KEY = Read-Host "API key"
```

```powershell
Invoke-RestMethod https://YOUR_SERVICE.onrender.com/v1/triage:stream -Method Post -TimeoutSec 120 -Headers @{"X-API-Key" = $env:EGY_TICKET_API_KEY} -ContentType "application/json; charset=utf-8" -Body '{"text": "الفلوس اتخصمت مرتين والـ order لسه مش ظاهر", "task": "urgency"}'
```

The answer has an `accepted` event and a `completed` event with the label. Without the key, or with a wrong one, the
server answers `401`.

**Always write `https://`.** With `http://`, your computer sends the key unencrypted before Render can redirect it.

### 7. Check every published answer

From the project folder, in the same window:

```powershell
.venv\Scripts\python -m evaluation.check_deployment --base-url https://YOUR_SERVICE.onrender.com --output artifacts/public/deployment-check-render-v1.json
```

It waits up to two minutes for a sleeping server. Then it checks that the server refuses callers without the right key,
sends the 149 validation tickets for both tasks, and compares each answer with the published one. Expect
`answers equal to the published ones: 298/298`. This checks the deployment, not the model's quality. Commit the report: it
is the evidence that the server works on Render. It does not contain the key.

## Sleep and cold start

- **After 15 minutes without a visitor, Render stops the server.** The next request starts it again.
- **Waking up takes about a minute**, according to Render. On a Windows computer with the same limits, the container was
  ready 20 seconds after it started. That was one run, and says nothing exact about Render.
- While it wakes up, a browser shows Render's loading page. Render does not say what other programs get, so allow 120
  seconds for the first request, and try again if it fails.
- Nothing is lost, because the server stores nothing.
- Render may also restart a free server at any time.

## Look after it

### Update

Every commit on `main` starts a new deploy by itself. To stop that, turn off automatic deploys on the service's
**Settings** page. A changed `render.yaml` is applied by itself too.

### Go back to the previous version

On the service's **Deploys** page, select **Rollback** next to the version you want. This also turns automatic deploys
off. Turn them on again in **Settings** when the problem is fixed.

### Change the API key

Do this when the key may have leaked. Make a new key as in step 2. On the service's **Environment** page, replace the value
of `EGY_TICKET_API_KEY` and choose **Save and deploy**. The old key stops working when the new deploy is live.

### If something is wrong

| What you see | What to do |
|---|---|
| The first request fails or takes long | The server was asleep. Try again after a minute. |
| The deploy fails with `server did not start` in the **Logs** | The message says why. Usually the key is missing or has fewer than 32 characters. |
| Status `401` | The key is missing or wrong. Compare it with the one on the **Environment** page. |
| Status `502` or `503` for more than two minutes | Read the **Logs**, then select **Manual Deploy**. |
| The service is suspended | A free amount ran out. It comes back at the start of the next month. |

### Delete it

Render creates a deleted service again when it next applies the Blueprint. So first open the Blueprint's **Settings** and set
**Auto Sync** to **No**. Then delete the service.

## Not done yet

- A rate limit, and a separate key for each user.
- Metrics and alerts.
- Speed on Render itself. The local check says nothing exact about it.
