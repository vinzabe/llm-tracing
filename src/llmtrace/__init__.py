"""llmtrace — LLM observability that does not become your biggest PII spill.

Tracing LLM calls means recording prompts, and prompts contain whatever your users
typed: names, emails, card numbers, API keys pasted by mistake. The standard
approach — log everything, redact later in the pipeline — means the raw data
already landed in your log store, your backups, and your vendor's systems.

This library redacts **at capture time**: a span's prompt/completion are scrubbed
before the span object is ever persisted or exported, so raw PII never reaches
disk. It also does the boring-but-necessary part properly: per-model token and cost
accounting with a budget guard that can stop a runaway loop.
"""
__version__ = "1.0.0"
