---
title: Collecting Data from APIs
order: 2
summary: REST APIs, JSON, authentication, pagination, rate limits, retries and caching - a robust API client from scratch.
level: beginner
minutes: 40
why: Most live data (weather, finance, social media, internal company services, LLMs) is served through APIs. A good client handles pagination, errors and rate limits so your dataset is complete and your key doesn't get banned.
background: REST was described by Roy Fielding in 2000. Today almost every service exposes a JSON-over-HTTPS API, usually with API-key or OAuth authentication.
use_cases:
  - Pulling stock prices, weather or exchange rates for forecasting
  - Collecting GitHub/Reddit/news data for NLP
  - Reading data from internal microservices
  - Enriching records (geocoding, company info)
where_used:
  - 01-house-prices
code:
  - mlscratch/download.py:_http_get
demo: demo.py
pros:
  - Structured, documented, usually legal to use within terms
  - Fresh data on demand
cons:
  - Rate limits and quotas
  - Pagination and schema changes must be handled
  - Keys must be kept secret (environment variables, never in git)
workflow: |
  flowchart LR
    A[Read API docs] --> B[Get API key → env variable]
    B --> C[Request page 1]
    C --> D{HTTP status}
    D -->|200| E[Parse JSON, store records]
    D -->|429 / 5xx| F[Wait: back-off, Retry-After] --> C
    E --> G{Next page?}
    G -->|yes| C
    G -->|no| H[Save raw JSON + DataFrame]
---

An API hands you data that no file download contains: current, filtered and structured. It also fails in ways a file never does. The network drops, the server answers "too many requests", the result arrives in 34 pages, and the same call returns different rows tomorrow. A collection script that ignores this works on the first ten calls and dies at call 400, three hours in. This lesson covers the protocol, the three pagination styles, and a client that survives a long run.

## HTTP in five minutes

A **request** has four parts: a **method** that says what you want done, a URL that names the resource, **headers** that carry metadata such as credentials and content type, and an optional body. `GET` reads and is safe to repeat. `POST` creates something, and repeating it can create it twice. That distinction matters the moment you add retries, because a client that times out does not know whether the server acted before the connection dropped.

The **response** carries a three-digit **status code**, headers and a body, which for the APIs in this course is JSON. The first digit is the class, and the class tells your client what to do. A 2xx means parse the body. A 4xx means the request itself is wrong, and sending it again unchanged will fail again; the exception is 429, which means the request was fine but arrived too soon. A 5xx means the server failed, which is often temporary, so a retry after a wait is reasonable.

| Code | Meaning | What your client should do |
|------|---------|----------------------------|
| 200 | OK | parse the body |
| 301/302 | moved | follow the redirect |
| 400 | bad request | fix your parameters |
| 401 / 403 | not authenticated / not allowed | check the key / permissions |
| 404 | not found | skip or stop |
| **429** | **too many requests** | wait (`Retry-After` header) and retry |
| 5xx | server error | retry with exponential back-off |

## Authentication

Most data APIs identify you with an **API key**, a secret string sent in a header on every request, usually `Authorization: Bearer <key>` or `X-API-Key: <key>`. The key decides your rate limit and what you may read. Send it in a header, not in the URL: URLs are written to server logs, proxy logs and browser history, and a key in a query string leaks to all of them. Read it from the environment with `os.environ["MY_API_KEY"]`, so that the script fails immediately with a `KeyError` when the variable is missing, and the secret never appears in the code.

A key committed to a git repository is compromised even if you delete it in the next commit, because it stays in the history; the only fix is to revoke it and issue a new one. APIs that act on behalf of a user (a person's Google or GitHub data) use **OAuth 2** instead: the user approves your application once, and you exchange that approval for a short-lived access token, which limits the damage of a leak to the token's lifetime and scope.

## Pagination patterns

No API returns 100,000 records in one response. Results come in pages, and the three styles differ in how the next page is addressed. **Page-number** pagination uses `?page=2&per_page=100`, and you loop until a page comes back empty. **Offset/limit** pagination uses `?offset=200&limit=100`, which is the same idea with explicit arithmetic. **Cursor** pagination has the response tell you where to go next, either as an opaque token or as a full URL in a header such as GitHub's `Link: <...>; rel="next"`.

The first two break when the data changes while you page through it. If a new record is inserted at the top after you fetch page 1, every later record shifts down by one, and page 2 starts with a record you already have. A deletion shifts the other way and you skip a record without any error. A cursor encodes a position in the ordering (for example "after id 5812"), so inserts and deletes elsewhere do not move it. Use cursor pagination whenever the API offers it, and with the other styles sort by a stable key such as creation time and remove duplicate ids after collecting.

## A robust client

The function below is the pattern in `demo.py`, without the cache. It retries only what a wait can fix: 429 and 5xx. Any other error status goes to `raise_for_status()`, which raises immediately, because a 400 or 404 will not improve.

```python
def get_json(session, url, params=None, max_retries=5):
    for attempt in range(max_retries):
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("Retry-After", 2 ** attempt))   # exponential back-off
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json(), r
    raise RuntimeError(f"gave up on {url}")
```

The wait is the server's `Retry-After` value when it sends one, and otherwise $2^{\text{attempt}}$ seconds: 1, 2, 4, 8 and 16, a total of 31 seconds over five attempts. This is **exponential back-off**. Doubling matters because a fixed short wait keeps hammering a server that is already overloaded. When many clients fail at the same moment they also retry at the same moment, so production clients add a random offset to each wait, called jitter. Three smaller choices carry as much weight. `timeout=30` is required because `requests` has no default timeout and a stalled connection otherwise blocks forever. A `requests.Session` keeps the TCP and TLS connection open between calls instead of negotiating a new one each time. And the loop is bounded, so a permanent outage ends in an exception instead of an infinite loop.

The demo adds a disk cache: it hashes the URL and the sorted parameters with SHA-256, stores the JSON under that key, and returns the stored copy on the next call. During development you rerun the script dozens of times while fixing the parsing code, and the cache means only the first run spends your rate limit. Its cost is staleness: a cached response never updates, so delete the cache directory when you want fresh data, and keep the raw JSON it holds as your record of what the API said.

## Worked example: budgeting the calls

Plan the calls before writing the loop. The demo searches GitHub repositories, and GitHub's documentation gives three limits that apply without a key: 60 requests per hour for most endpoints, 10 requests per minute for search, and at most 1,000 results for any one search query, with `per_page` up to 100. Collecting all 1,000 results with the default 30 per page takes $\lceil 1000/30 \rceil = 34$ calls, which at 10 per minute cannot finish in under 3 minutes. With `per_page=100` it takes 10 calls and fits in one minute. The page size is the cheapest optimisation available.

The demo asks for 3 pages of 30. Its first run prints 30 repositories per page and "network calls: 3, cache hits: 0" for 90 rows. The second run makes zero network calls. If a query matches more than 1,000 repositories you cannot page past the cap, so you split the query into ranges that each stay under it, for example by creation date, and collect each range separately.

## From JSON to a DataFrame

A raw response holds far more than you need, in a nested shape. Each GitHub repository record has dozens of fields, with the owner and the licence as nested objects. The demo passes the list of records to `pd.json_normalize`, which turns nested keys into dotted column names, then keeps six columns: `full_name`, `stargazers_count`, `forks_count`, `created_at`, `owner.type` and `license.spdx_id`. Repositories without a licence have `null` there, which becomes `NaN` in the table and is the first missing-value decision of the project.

Timestamps arrive as ISO 8601 strings such as `2010-08-17T09:43:38Z`. `pd.to_datetime` converts them to timezone-aware datetimes, and only then can the demo compute each repository's age and its stars per year. Record the collection time as a column or in the file name. Star counts change every hour, so two pulls a week apart are two different datasets, and a result you cannot date cannot be reproduced.

## What engineers get wrong first

The first mistake is retrying everything. A loop that retries a 401 five times with back-off spends 31 seconds to learn what the first response already said, and a loop that retries a `POST` after a timeout can submit the same record twice. Retry only reads and only temporary failures; for writes, use the API's idempotency mechanism if it has one.

The second is transforming data in the same step that fetches it. If the parsing code has a bug, the only way to fix the dataset is to call the API again, and the data may have changed or the rate limit may be spent. Save the raw response first, then parse from disk. The third is ignoring the rate-limit headers until a 429 arrives. Most APIs report the remaining quota on every response, and a client that slows down as the quota approaches zero finishes sooner than one that runs into the limit and is made to wait.

## In production

GitHub's REST API shows how a large provider enforces this. Its documentation states the limits (60 requests per hour unauthenticated, 5,000 per hour with a personal access token) and reports the current state on every response in the headers `x-ratelimit-remaining` and `x-ratelimit-reset`. A request over the limit receives a 403 or a 429, which is why the demo's client treats a 403 whose body mentions "rate limit" as retryable while a plain 403 is a permission error. The documentation also warns that an integration which keeps sending requests while rate limited may be banned. Read the remaining-quota header after each call, sleep until the reset time when it reaches zero, authenticate even for public data to get the higher limit, and never retry in a tight loop.

## Exercises

1. Run the demo; it pages through GitHub's public API with no key. Change `per_page` and predict the number of network calls before you run it. Delete `outputs/api_cache` first, or you will measure the cache.
2. The demo caches by a hash of the URL and parameters. Add an expiry: ignore a cached file older than one day.
3. Use an API you care about (for example Open-Meteo weather, which needs no key) and build a daily table for one city, saving the raw JSON before you transform it.
