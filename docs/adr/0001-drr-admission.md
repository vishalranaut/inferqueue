# ADR 0001: Deficit Round-Robin + Token-Budget Batching

## Status
Accepted

## Context
FIFO queues allow large-prompt tenants to monopolize GPU batch slots and trigger OOMs.

## Decision
Schedule tenant queues with Deficit Round-Robin (DRR) weighted by token cost (`prompt + max_new_tokens`) and enforce KV-cache block admission before queuing.

## Consequences
Prevents tenant starvation and rejects unservable requests immediately at admission time.
