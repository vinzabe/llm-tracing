# Security Policy

## Reporting a Vulnerability

Please report security issues privately to **g@abejar.net**.

Do not file public GitHub issues for vulnerabilities. Include reproduction
steps and any relevant logs or artifacts. We aim to acknowledge reports
within 72 hours.

## Scope

- PII detector evasion or false-negative regressions
- Drift / hallucination detector evasion
- Span attribute injection leading to log poisoning
- Dependency CVEs in `presidio-analyzer`, `opentelemetry-*`,
  `sentence-transformers`, or transitive packages
