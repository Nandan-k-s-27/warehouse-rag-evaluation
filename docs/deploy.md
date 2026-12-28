# Running the public demo

One Linux server runs the whole demo. All data and documents are made up. **Do not put real data on this setup:** the
demo logins are public.

## What you need

- A server with 2 CPUs, 4 GB of memory and 20 GB of disk (the app used about 700 MB in a local test).
- Docker Engine with the Compose plugin, version 2.24 or later.
- A domain name whose DNS record points to the server, and ports 80 and 443 open. Close everything else except SSH.
- A Claude API key made for this demo, with a monthly spend limit set in the Claude Console.

## Start

```bash
git clone https://github.com/Nandan-k-s-27/warehouse-rag-evaluation.git && cd warehouse-rag-evaluation
cp deploy/env.example .env && chmod 600 .env   # then fill it in
docker compose -f compose.yaml -f compose.prod.yaml up --build -d
```

The first start downloads about 400 MB of models and gets a TLS certificate.

## Check it

```bash
docker compose -f compose.yaml -f compose.prod.yaml ps        # everything healthy, setup exited with 0
curl -s https://$DOMAIN/v1/ask -H "Authorization: Bearer demo-staff" -H "Content-Type: application/json" \
  -d '{"question":"What is the return window for electronics?"}'
```

The reply must name a `claude-` model. A 503 "A model service did not respond" means the key or the request is wrong:
read `logs api`.

**Do this once before you share the link.** The Claude path has only been tested against a fake server. Score the
development questions with your key from a development machine (about USD 3 to 4, see [cost.md](cost.md)):

```bash
ANSWERS_ANSWERER=claude uv run python -m evaluation.run --split dev --label claude-first --judge --max-usd 5
```

## Limits

| Limit | Default | Where |
|---|---|---|
| Claude spend in a day, all visitors | USD 2 | `ANSWERS_DAILY_SPEND_LIMIT_USD` in `.env` |
| Questions from one address | 6 a minute | `deploy/nginx.conf` |
| Questions from everybody, for each demo login | 60 a minute | `ANSWERS_REQUESTS_PER_MINUTE` in `.env` |
| Questions worked on at once | 8 | fixed |

At about USD 0.02 for each document answer (an estimate), USD 2 is about 100 answers. One determined visitor can use up
the day's budget; after that, document questions are refused until midnight in India and figures still work.

## Run it

```bash
alias demo='docker compose -f compose.yaml -f compose.prod.yaml'
demo logs -f api                              # one JSON object for each line
demo exec api python -m answers.cli health    # declines, errors, latency and cost by day
git pull && demo up --build -d                # update
demo down                                     # stop; the data stays
```

There are no backups: `setup` recreates the data and the index. Only the log of answers would be lost. Point an uptime
monitor at the page; `restart: unless-stopped` restarts a stopped process but tells nobody.

## Not covered

No company sign-in, no alerts, one server with no failover, and no load test. Questions are sent to Anthropic to write
document answers, and the page says so.
