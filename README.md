\# Automated MLOps \& Live Feature Drift Alerting Daemon



A production-ready statistical monitoring daemon built with \*\*Python\*\*, \*\*NumPy\*\*, \*\*SciPy\*\*, \*\*FastAPI\*\*, \*\*Prometheus\*\*, and \*\*Docker\*\* that continuously tracks live model feature streams against training baselines and automatically trips a fallback circuit breaker when statistical drift thresholds are breached.



\## Overview \& How It Works



1\. \*\*Asynchronous Ingestion (`POST /ingest`)\*\*: Live inference feature vectors are ingested with minimal latency into an async-safe sliding-window tracker (`SlidingWindowTracker`).

2\. \*\*Sliding-Window Distribution Tracking\*\*: Each feature maintains a bounded window (`window\_size` samples) mapped onto configured histogram bin edges (or auto-initialized bins for unseen features) and compared against normalized training baseline probabilities.

3\. \*\*Statistical Drift Computation\*\*: On every `evaluation\_interval\_samples` (once at least `min\_samples` are present), the daemon computes:

&#x20;  - \*\*KL-Divergence\*\* ($D\_{\\mathrm{KL}}(P\_{\\text{current}} \\parallel P\_{\\text{baseline}})$ in nats) via `scipy.special.rel\_entr` with epsilon smoothing and renormalization.

&#x20;  - \*\*Population Stability Index (PSI)\*\* ($\\sum (P\_{\\text{current}} - P\_{\\text{baseline}}) \\ln(P\_{\\text{current}} / P\_{\\text{baseline}})$).

&#x20;  - \*\*Shannon Entropy \& Entropy Shift\*\* ($H(P) = -\\sum p\_i \\ln p\_i$ in nats and $\\vert{}H(P\_{\\text{current}}) - H(P\_{\\text{baseline}})\\vert{}$) via `scipy.stats.entropy`.

4\. \*\*Structured Alerting \& Circuit-Breaker Fallback\*\*: When the number of drifted features reaches `drifted\_features\_to\_trip`, the daemon logs structured alerts, increments alert counters, transitions the circuit breaker (`CLOSED` -> `OPEN` -> `HALF\_OPEN` -> `CLOSED`), and flips routing decisions (`use\_fallback = true`) toward the conservative fallback predictor endpoint.

5\. \*\*Prometheus Telemetry (`GET /metrics`)\*\*: Exposes counters and gauges for request volume, drift evaluations, alerts by severity, routing decisions, per-feature KL/PSI/entropy metrics, and circuit-breaker state.



\## Architecture



```text

Live Traffic ---> POST /ingest ---> DriftDaemonEngine

&#x20;                                      ├── SlidingWindowTracker (deque + histogram)

&#x20;                                      ├── Statistics (KL-Divergence, PSI, Shannon Entropy)

&#x20;                                      ├── FallbackCircuitBreaker (CLOSED / OPEN / HALF\_OPEN)

&#x20;                                      └── PrometheusMetricsExporter (/metrics)

