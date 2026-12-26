# Run the clf-v1 server on an Oracle Always Free Arm VM

> **This needs a credit or debit card.** Oracle asks for one when you sign up. Without a card, use the
> [Render guide](deploy-render.md). That is the current plan, since 2026-12-26.

**Status (2026-12-26): not yet run on Oracle.** The server and Caddy ran together on a Windows computer, with a test
certificate that only that computer trusted ([report](../artifacts/public/deployment-check-caddy-v1.json)). The Arm
image was checked there on an emulated Arm processor ([report](../artifacts/public/container-check-arm64-v2.json)). The
Docker install commands were tried on Arm Ubuntu 24.04 without installing the packages. The Oracle console steps come
from Oracle's documentation, read on the same day; buttons may have other names or places when you do this.

## What you get

- One small VM that runs two containers: the server, and [Caddy](https://caddyserver.com/docs/automatic-https) in front
  of it. They start again by themselves after a crash or a reboot.
- A public HTTPS address. Caddy gets the certificate and renews it.
- **Only ports 80 and 443 are open to everyone.** SSH (port 22) is open to your own address only. The server's own port
  is never published: only Caddy can reach it, over a private Docker network.
- **Every request needs your API key** in the `X-API-Key` header. Only the two health checks, `/healthz` and `/readyz`,
  answer without it. `/readyz` also shows how many requests are running and waiting.

**What it does not protect against.** There is no rate limit, so anyone can still slow the server down with many
requests, and everyone you give the key to has full use of it. Send synthetic tickets only, never real customer data.

The container serves `clf-v1` only. It has no language model, so `--label-model prompt-v1` stops with
`No module named 'torch'`.

## What is free

| Item | Always Free limit | This guide uses |
|---|---|---|
| Arm VM, shape `VM.Standard.A1.Flex` | 2 OCPUs and 12 GB of memory in total | 1 VM with 2 OCPUs and 12 GB |
| Disk | 200 GB in total, at least 47 GB per VM | 1 boot volume of the default size |
| Outgoing data | 10 TB a month | Very little |

- Free resources exist **only in your home region**. You choose it when you sign up.
- Older guides say 4 OCPUs and 24 GB. That is no longer the free amount.
- **Oracle may take back an idle VM.** It counts as idle when, over 7 days, processor use (95th percentile), network use
  and memory use are all below 20%. This server needs so little that a quiet VM will probably count as idle. Nothing on it
  is unique, so [create it again](#if-oracle-takes-the-vm-back).

Source: [Oracle's Always Free page](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm).
Check it before you start, because the limits have changed before.

## Part 1: In your browser and on your computer

Only you can do this part. It needs your account and your card.

### 1. Create the Oracle account

Sign up at [oracle.com/cloud/free](https://www.oracle.com/cloud/free/). Oracle asks for a card to check who you are.
Choose a home region near Egypt.

### 2. Make an SSH key

In PowerShell on your computer. Choose a passphrase when it asks:

```powershell
ssh-keygen -t ed25519 -f "$HOME\.ssh\oracle_egy"
```

Show the public half. You paste this text into Oracle in step 4:

```powershell
Get-Content "$HOME\.ssh\oracle_egy.pub"
```

Never share or commit the other file, `oracle_egy`. It is the private key.

### 3. Create the network

1. In the Oracle console, open the menu, then **Networking**, then **Virtual cloud networks**.
2. Select **Start VCN Wizard**, then **Create VCN with Internet Connectivity**.
3. Name it `egy-ticket-vcn`, keep the other values, and create it.

The wizard opens SSH (port 22) to everyone. You change that next.

Open the new network, then **Security Lists**, then **Default Security List for egy-ticket-vcn**. Add the first two
rules under **Ingress Rules**, and change the source of the port 22 rule that is already there:

| Source | IP protocol | Destination port | Why |
|---|---|---|---|
| `0.0.0.0/0` | TCP | 80 | Caddy proves that it owns the domain, and sends visitors to HTTPS |
| `0.0.0.0/0` | TCP | 443 | HTTPS |
| Your own public address, followed by `/32` | TCP | 22 | SSH, for you only |

**Add nothing for port 8000.** To see your own public address, run this in PowerShell on your computer:

```powershell
(Invoke-RestMethod https://checkip.amazonaws.com).Trim()
```

Home addresses change. If SSH stops working later, put your new address in the port 22 rule. You can also delete that
rule when you are not using SSH, and add it again when you need it: the server keeps running without it.

### 4. Create the VM

Open the menu, then **Compute**, then **Instances**, then **Create instance**.

| Field | Value |
|---|---|
| Name | `egy-ticket-server` |
| Image | **Ubuntu**, version **24.04** (Canonical Ubuntu 24.04) |
| Shape | **Virtual machine**, **Ampere**, `VM.Standard.A1.Flex`, 2 OCPUs, 12 GB |
| Network | `egy-ticket-vcn` and its **public** subnet |
| Public IPv4 address | Assign automatically |
| SSH keys | Paste the public key from step 2 |
| Boot volume | Keep the default size |

Before you create it, check that the shape says **Always Free-eligible**.

If Oracle says **out of host capacity**, the region has no free Arm machines at that moment. Try another availability
domain, or try again later.

When the VM is running, copy its **public IP address**. The commands below call it `YOUR_VM_IP`.

### 5. Point a domain at the VM

A certificate needs a domain name. Use your own domain, or a free subdomain from [DuckDNS](https://www.duckdns.org/).
Create an **A record** with the VM's public IP address. The commands below call the name `YOUR_DOMAIN`.

Check it in PowerShell. It must print the VM's address before you go on:

```powershell
(Resolve-DnsName YOUR_DOMAIN -Type A).IPAddress
```

Every certificate is listed in public logs, so strangers will find the name within minutes. That is normal, and it is
why the server asks for a key.

## Part 2: On the VM

### 6. Connect

In PowerShell on your computer:

```powershell
ssh -i "$HOME\.ssh\oracle_egy" ubuntu@YOUR_VM_IP
```

Type `yes` the first time. **Run everything else in part 2 inside this window.** It is Bash, not PowerShell.

### 7. Install Docker

These are [Docker's own steps for Ubuntu](https://docs.docker.com/engine/install/ubuntu/), plus Git:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Check that it works:

```bash
sudo docker run --rm hello-world
```

### 8. Get the code and write the settings

```bash
git clone https://github.com/Xmen3em/Egyptian-Arabic-AI-projects.git ~/egy-ticket-serving
cd ~/egy-ticket-serving/deploy/oracle
```

This creates a random API key and stores it with the other settings in a file that only you can read. **Put your own
domain in the first line**, without `https://`:

```bash
DOMAIN=YOUR_DOMAIN
install -m 600 /dev/null .env
cat > .env <<EOF
DOMAIN=$DOMAIN
EGY_TICKET_API_KEY=$(openssl rand -hex 32)
TAG=$(git rev-parse --short HEAD)
EOF
```

Git ignores `.env`. Never commit it or send it to anyone. `TAG` is the Git commit, so you can always see which version
runs.

### 9. Start the server and Caddy

```bash
sudo docker compose up --build --detach --wait
```

The first build takes a few minutes. The command ends when the server is healthy and Caddy runs. If a setting is
missing, it stops and names it. [compose.yaml](../deploy/oracle/compose.yaml) holds the options for both containers, and
[Caddyfile](../deploy/oracle/Caddyfile) holds Caddy's settings.

**Never add `ports` to the `app` service.** Docker's ports bypass the VM's own firewall. That is also why you do not have
to open 80 and 443 in Ubuntu itself.

### 10. Check it

```bash
sudo docker compose ps
```

The `app` line should say `(healthy)` and show `8000/tcp` with no address before it. Only the `caddy` line shows
addresses, for ports 80 and 443. Then ask the server through HTTPS, with your own domain:

```bash
curl https://YOUR_DOMAIN/readyz
```

The certificate can take a minute the first time.

| Address | Needs the key | What it tells you |
|---|---|---|
| `/healthz` | No | The web server answers. |
| `/readyz` | No | The classifier can label tickets: status 200 and `"ready":true`. Otherwise 503. Docker's health check uses this one. |
| `/v1/versions` | Yes | Exactly which model, rule and settings are running. |

Docker shows `(unhealthy)` after three failed checks in a row, but it does not restart the server for that. Look at the
logs and restart it yourself.

Show the key, and copy it for part 3:

```bash
grep EGY_TICKET_API_KEY .env
```

## Part 3: Use it from your computer

### 11. Check that only the web ports are open

In PowerShell on your computer:

```powershell
foreach ($port in 80, 443, 8000) { "$port open: $((Test-NetConnection YOUR_VM_IP -Port $port -WarningAction SilentlyContinue).TcpTestSucceeded)" }
```

Expect `True`, `True` and `False`. If port 8000 is open, stop and look for a rule or a `ports` line that should not be
there.

### 12. Send one ticket

Type or paste the key when it asks. It stays in this window only:

```powershell
$env:EGY_TICKET_API_KEY = Read-Host "API key"
```

```powershell
Invoke-RestMethod https://YOUR_DOMAIN/v1/triage:stream -Method Post -Headers @{"X-API-Key" = $env:EGY_TICKET_API_KEY} -ContentType "application/json; charset=utf-8" -Body '{"text": "الفلوس اتخصمت مرتين والـ order لسه مش ظاهر", "task": "urgency"}'
```

The answer has an `accepted` event and a `completed` event with the label. Without the key, or with a wrong one, the
server answers `401`.

**Always write `https://`.** With `http://`, your computer sends the key unencrypted before Caddy can redirect it.

### 13. Check every published answer

From the project folder on your computer, in the same window:

```powershell
.venv\Scripts\python -m evaluation.check_deployment --base-url https://YOUR_DOMAIN --output artifacts/public/deployment-check-oracle-v1.json
```

It first checks that the server refuses callers without the right key. Then it sends the 149 validation tickets for both
tasks and compares each answer with the published one. Expect `answers equal to the published ones: 298/298`. This checks
the deployment, not the model's quality. Commit the report: it is the evidence that the server works on the real VM. It
does not contain the key.

## Look after it

Run these on the VM, in `~/egy-ticket-serving/deploy/oracle`.

### Update

```bash
grep TAG .env
git pull
sed -i "s/^TAG=.*/TAG=$(git rev-parse --short HEAD)/" .env
sudo docker compose up --build --detach --wait
sudo docker compose restart caddy
```

Note the tag that the first line prints: it is the version to go back to. The last line makes Caddy read its settings
again. The server is down for a few seconds.

### Go back to the previous version

List the versions on the VM, then put the old tag in `.env` and start it. Nothing is built again:

```bash
sudo docker image ls egy-ticket-serving
sed -i "s/^TAG=.*/TAG=PREVIOUS_TAG/" .env
sudo docker compose up --detach --wait
```

### Change the API key

Do this when the key may have leaked. The old key stops working when the last command ends:

```bash
sed -i "s/^EGY_TICKET_API_KEY=.*/EGY_TICKET_API_KEY=$(openssl rand -hex 32)/" .env
sudo docker compose up --detach --wait
```

### If something is wrong

| What you see | What to do |
|---|---|
| `ssh` times out | Check the public IP address, that the VM is running, and that the port 22 rule has your current address. |
| `Permission denied (publickey)` | Use the user `ubuntu` and the private key file from step 2. |
| `sudo docker compose ps` says `Restarting` | Read `sudo docker compose logs --tail 50 app`. A missing or weak API key, or a missing or changed model file, stops the server on purpose, with a message that says which. |
| `(unhealthy)` | Read the same logs, then `sudo docker compose restart app`. |
| The browser or `curl` says the certificate is wrong or missing | Read `sudo docker compose logs --tail 50 caddy`. Check that the domain points to this VM and that ports 80 and 443 are open. |
| Status `401` | The key is missing or wrong. Compare it with the one in `.env`. |
| Status `502` | Caddy works and the server does not. Read the `app` logs. |

### If Oracle takes the VM back

The VM holds no data of its own: the code and the model file are in Git. Do steps 4 to 9 again with the same network and
SSH key. The new VM has a new IP address, so change the domain's A record, and step 8 creates a new API key.

### Delete it

In the console, open **Compute**, then **Instances**. In the VM's **Actions** menu, select **Terminate**, and also select
**Permanently delete the attached boot volume**. Otherwise the disk stays and uses your free 200 GB. This cannot be
undone.

## Not done yet

- A rate limit, and a separate key for each user.
- Automatic deployment from GitHub, metrics and alerts.
- Speed on the real VM. Times from the emulated check say nothing about it.
