# Antigravity Sync Protocol

## Purpose

This document defines the minimum machine-readable change sync layer for AutoBTCTrading.
The goal is to let Antigravity and other local agents understand important project changes
without relying on raw repository diffs alone.

## Reader Order

Consumers should read project metadata in this order:

1. `sync-state/latest_change.json`
2. The referenced file under `change-manifests/`
3. `sync-state/version_manifest.json`
4. Any paths listed under `contracts_changed`
5. Only then inspect code-level diffs or implementation files

## Directory Responsibilities

### `contracts/`

Stores stable machine-readable contracts for runtime payloads and shared interfaces.
These files should change only when the payload contract actually changes.

### `change-manifests/`

Stores one JSON document per meaningful change batch.
Each manifest should explain:

- what changed
- why it matters
- whether it is breaking
- whether restart, migration, or replay is required
- what a downstream consumer should read next

### `sync-state/`

Stores the current project sync pointers.

- `version_manifest.json`: current project-level version map
- `latest_change.json`: single pointer to the newest manifest
- `pending_actions.json`: operational checklist items
- `consumer_state.example.json`: example schema for external consumers to track ack state

## Change Manifest Rules

Every backend, contract, schema, or runtime-pipeline change should create a new manifest when
at least one of the following is true:

- message payload shape changes
- storage schema changes
- ledger semantics change
- model metadata changes
- service restart is required
- replay, migration, or backfill is required
- the change affects how another tool should interpret the repo

Recommended fields:

- `change_id`
- `created_at`
- `summary`
- `scope`
- `modules_changed`
- `contracts_changed`
- `breaking_change`
- `requires_restart`
- `requires_migration`
- `requires_replay`
- `manual_actions`
- `agent_read_hint`

## Versioning Guidance

Use pragmatic versioning:

- bump `contracts` when payload contracts change
- bump `execution_pipeline` when execution semantics change
- bump `ml_pipeline` when model I/O, feature definitions, or training artifacts change
- bump `backend_api` when service-level external behavior changes

## Current Status

This is the minimum viable sync layer.
It is intentionally file-based so it works with the current Antigravity MCP setup:

- `filesystem` can read it
- `GitKraken/GitLens` can inspect related diffs
- `memory` can persist follow-up context

No daemon, webhook, or external service is required for the first iteration.
