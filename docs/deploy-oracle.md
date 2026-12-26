# Run the clf-v1 server on an Oracle Always Free Arm VM

**Status (2026-12-26): not yet run on Oracle.** The container was built and checked for Arm on a Windows computer that
emulates an Arm processor ([report](../artifacts/public/container-check-arm64-v1.json)). The Docker install commands
were tried on Arm Ubuntu 24.04 without installing the packages. The Oracle console steps come from Oracle's
documentation, read on the same day; buttons may have other names or places when you do this.

## What you get

- One small VM that runs the server in Docker. It starts again by itself after a crash or a reboot.
- **Only you can reach it**, through an SSH tunnel. It is not a public website.

Keep it that way for now. The API has no login, no rate limit and no HTTPS, so anyone who could reach it could use it
or overload it. Send synthetic tickets only, never real customer data.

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

The wizard opens SSH (port 22). **Do not open port 8000, 80 or 443.** The tunnel does not need them.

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

### 5. Optional: allow SSH only from your address

In the network's default security list, change the source of the port 22 rule to your own public address followed by
`/32`. Home addresses change. If SSH stops working later, update the rule in the console.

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

### 8. Build the image

```bash
git clone https://github.com/Xmen3em/Egyptian-Arabic-AI-projects.git ~/egy-ticket-serving
cd ~/egy-ticket-serving
TAG=$(git rev-parse --short HEAD)
sudo docker build --tag egy-ticket-serving:$TAG .
```

The tag is the Git commit, so you can always see which version runs.

### 9. Start the server

```bash
sudo docker run --detach --name egy-ticket-server --restart unless-stopped \
  --publish 127.0.0.1:8000:8000 \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges --memory=512m \
  --log-opt=max-size=10m --log-opt=max-file=3 \
  egy-ticket-serving:$TAG
```

**Keep `127.0.0.1` in the `--publish` line.** Without it the port listens on every address of the VM, and Docker's ports
bypass the VM's own firewall.

The other options make the container's files read-only, take away privileges it does not need, and limit its memory and
log size.

### 10. Check its health

```bash
sudo docker ps
```

The status should say `(healthy)` within a minute. Then ask the server itself:

```bash
curl -s http://127.0.0.1:8000/readyz
```

| Address | What it tells you |
|---|---|
| `/healthz` | The web server answers. |
| `/readyz` | The classifier can label tickets: status 200 and `"ready":true`. Otherwise 503. Docker's health check uses this one. |
| `/v1/versions` | Exactly which model, rule and settings are running. |

Docker shows `(unhealthy)` after three failed checks in a row, but it does not restart the server for that. Look at the
logs and restart it yourself.

## Part 3: Use it from your computer

### 11. Open the tunnel

In a new PowerShell window. It shows nothing while it works; leave it open:

```powershell
ssh -i "$HOME\.ssh\oracle_egy" -N -L 18000:127.0.0.1:8000 ubuntu@YOUR_VM_IP
```

`http://127.0.0.1:18000` on your computer is now the server on the VM. The port is 18000 so that you do not reach a
server on your own computer by mistake.

### 12. Send one ticket

In another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:18000/v1/triage:stream -Method Post -ContentType "application/json; charset=utf-8" -Body '{"text": "الفلوس اتخصمت مرتين والـ order لسه مش ظاهر", "task": "urgency"}'
```

The answer has an `accepted` event and a `completed` event with the label.

### 13. Check every published answer

From the project folder on your computer:

```powershell
.venv\Scripts\python -m evaluation.check_deployment --base-url http://127.0.0.1:18000 --output artifacts/public/deployment-check-oracle-v1.json
```

It sends the 149 validation tickets for both tasks and compares each answer with the published one. Expect
`answers equal to the published ones: 298/298`. This checks the deployment, not the model's quality. Commit the report:
it is the evidence that the server works on the real VM.

## Look after it

### Update

On the VM:

```bash
cd ~/egy-ticket-serving
sudo docker ps --format '{{.Image}}'
git pull
TAG=$(git rev-parse --short HEAD)
sudo docker build --tag egy-ticket-serving:$TAG .
sudo docker rm --force egy-ticket-server
```

Note the image that the second line prints: it is the version to go back to. Then run the command in
[step 9](#9-start-the-server) again. The server is down for a few seconds between the two.

### Go back to the previous version

List the versions on the VM:

```bash
sudo docker image ls egy-ticket-serving
```

Set `TAG` to the old one, remove the container, and run the command in [step 9](#9-start-the-server) again:

```bash
TAG=PREVIOUS_TAG
sudo docker rm --force egy-ticket-server
```

### If something is wrong

| What you see | What to do |
|---|---|
| `ssh` times out | Check the public IP address, that the VM is running, and the port 22 rule if you did step 5. |
| `Permission denied (publickey)` | Use the user `ubuntu` and the private key file from step 2. |
| `sudo docker ps` says `Restarting` | Read `sudo docker logs --tail 50 egy-ticket-server`. A missing or changed model file stops the server on purpose, with a message that names the file. |
| `(unhealthy)` | Read the same logs, then `sudo docker restart egy-ticket-server`. |
| The tunnel says `Address already in use` | Another program uses port 18000. Choose another number in steps 11 to 13. |

### If Oracle takes the VM back

The VM holds no data of its own: the code and the model file are in Git. Do steps 4 and 6 to 9 again with the same network
and SSH key. The new VM has a new IP address.

### Delete it

In the console, open **Compute**, then **Instances**. In the VM's **Actions** menu, select **Terminate**, and also select
**Permanently delete the attached boot volume**. Otherwise the disk stays and uses your free 200 GB. This cannot be
undone.

## Not done yet

- Public access. Before that, the server needs API keys, a rate limit and HTTPS.
- Automatic deployment from GitHub, metrics and alerts.
- Speed on the real VM. Times from the emulated check say nothing about it.
