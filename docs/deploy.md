# Deploying to a virtual machine

The whole app runs on **one machine with Docker** via `docker-compose.yml`:

```
internet ──► Caddy (:80 / :443, automatic HTTPS) ──► Streamlit UI ──► FastAPI ──► PostgreSQL
                                                                         │
                                                                         └─► host Docker ──► sandbox container per code run
                                                                                             (no network, read-only, non-root)
```

**Why a VM and not Render, Railway or Vercel?** The safety of this app depends on
running generated code in a locked-down Docker container. Platform-as-a-service
hosts run *your* container but don't let it start more containers, so the
sandbox would silently fall back to an unisolated process. A VM with Docker
keeps the real sandbox. (Vercel also can't host a long-running Streamlit
server.) The alternative would be a hosted sandbox service such as E2B behind
the existing runner interface (`app/executor/runners.py`).

## 1. Get a VM

Any provider works. Recommended minimum: **2 vCPUs, 4 GB RAM, 20 GB disk**,
Ubuntu 24.04 LTS (pandas, the sandbox and Postgres together need a few GB of
RAM under load). Many providers have free tiers or student credits (e.g. the
GitHub Student Developer Pack); check current offers yourself, they change often.

Open ports **22** (SSH), **80** and **443** in the provider's firewall. Nothing
else needs to be public: the API and database are only reachable inside Docker.

Optional but recommended: point a domain (or a free subdomain from a dynamic
DNS service) at the VM's IP with an `A` record, so Caddy can get an HTTPS
certificate.

## 2. Install Docker

```bash
curl -fsSL https://get.docker.com | sh
```

```bash
sudo usermod -aG docker $USER && newgrp docker
```

(Official instructions: https://docs.docker.com/engine/install/ubuntu/)

## 3. Get the code and configure it

```bash
git clone https://github.com/Pratheek125/ai-data-analyst-agent.git && cd ai-data-analyst-agent
```

```bash
cp .env.example .env
```

Edit `.env`:

| Setting | Value |
|---|---|
| `LLM_PROVIDER`, `GEMINI_API_KEY` (or another provider) | your model and key |
| `POSTGRES_PASSWORD` | a long random string: `openssl rand -hex 24` |
| `SITE_ADDRESS` | your domain (e.g. `analyst.example.com`) for HTTPS, or `:80` for plain HTTP |
| `DATA_DIR` | keep `/srv/ai-analyst` (or another absolute path) |
| `LANGFUSE_*` | optional, for tracing |
| `SQL_IMPORT_ALLOW_PRIVATE_HOSTS` | keep `false` on a public server |

## 4. Start it

```bash
docker compose up -d --build
```

The first build takes a few minutes. Check the status:

```bash
docker compose ps
```

```bash
docker compose logs -f api
```

Open `https://your-domain` (or `http://<VM IP>`). Caddy requests the HTTPS
certificate on the first request to the domain; it renews it automatically.

## Updating

```bash
git pull && docker compose up -d --build
```

## Operating it

- **Data**: uploads and runs live in `DATA_DIR` on the host; conversations in
  the `pgdata` Docker volume. Uploads (and their conversations) are deleted
  automatically after `UPLOAD_TTL_HOURS`.
- **Backups**: `docker compose exec postgres pg_dump -U analyst analyst > backup.sql`
- **Logs**: `docker compose logs --tail 200 api ui caddy`
- **Costs**: rate limits (`RATE_LIMIT_*`) cap how fast one visitor can spend your
  LLM budget, but a public demo has no login. Set a spending limit or quota on
  your LLM provider account too.

## Security notes

- The API container gets the host's **Docker socket** so it can start sandbox
  containers. Access to the Docker socket is equivalent to root on the host,
  so only our API code has it; the generated code runs in containers that
  don't. A stricter setup would move sandbox launching into a separate, minimal
  service, or use a rootless/remote Docker daemon.
- Containers share the host kernel. For hostile multi-tenant use, run the
  sandbox under gVisor (`runsc`) or use a microVM-based sandbox service.
- There is no authentication. For a private deployment, add Caddy's
  `basic_auth` directive to `docker/Caddyfile`.
- Keep the VM patched (`sudo apt update && sudo apt upgrade`) and allow only
  ports 22/80/443.

## Running the stack on your own computer

The same command works locally on Linux. On **macOS** set `DATA_DIR` to a folder
under your home directory (Docker Desktop only shares certain folders). On
**Windows**, run it inside **WSL 2** with the repository in the WSL filesystem:
the "same path on host and in container" trick needs Linux paths. Without
Docker, use the two-terminal setup from the README instead.
