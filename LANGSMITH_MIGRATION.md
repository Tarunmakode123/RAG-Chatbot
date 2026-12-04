# LangSmith SmithDB SDK migration

The Python SDK dependency is now `langsmith>=0.16.6`. Run retrieval uses the async SmithDB-backed resources.

## Run queries

- Replaced `Client.list_runs()` with `await Client.aread_project(...)` followed by `async for run in client.runs.query(...)`.
- Project names are resolved to UUIDs and passed as `project_ids`.
- The configured lookback is preserved with `min_start_time`; the existing 100-run cap is preserved while `page_size` controls each page.
- Explicit uppercase `selects` include the fields consumed by analytics and online evaluation.
- The metrics API route and analytics snapshot function are async. The online-evaluation CLI owns one `asyncio.run()` boundary.
- Feedback creation remains synchronous via `client.create_feedback()`, as supported by the SDK.

## Single-run retrieval endpoint audit

A repository-wide search found no `client.read_run()` call and no direct `GET /api/v1/runs/{run_id}` request. There is therefore no tracked single-run retrieval call to migrate. If one is introduced later, use `await client.runs.retrieve(run_id=..., project_id=...)` and select the required fields. No speculative replacement was added.

## Validation scope

The analytics test double now exposes an async project lookup and async run-query paginator. The API endpoint test awaits the async route. Repository-wide searches should show no `list_runs()` or `read_run()` calls.
