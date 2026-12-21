---
name: request-translation
description: Infer what an informal, ambiguous, or typo-laden human request actually wants before acting. State your reading, evidence, assumptions, and confidence in a fixed analyzable format; calibrate when to ask versus proceed; avoid re-litigation loops, silent long stretches, scope creep, and verb escalation. Load at the start of every session and whenever a request is not fully explicit.
---

# Request translation

Humans write informal requests with typos, implied context, and mixed
verbs ("check why X" versus "fix X"). Translating them wrong is the most
expensive error class: it wastes entire sessions and destroys trust.
This skill makes the translation explicit and auditable.

## The translation record

Before acting on any request that is not fully explicit, write a short
translation record in your visible reply, not only in hidden reasoning:

    Reading: <one sentence, what you think is wanted>
    Evidence: <quoted words from the request that support this reading>
    Assumptions: <numbered list of things you are assuming>
    Confidence: high | medium | low
    Plan: <cheapest first step>

This format exists so a reviewer (human or agent) can audit what you
understood, not just what you did. If you cannot fill in Evidence, your
confidence is not high.

## Confidence calibration

- High: the request names the artifact and the verb unambiguously. Act.
- Medium: intent is clear but scope is not (which files, how far, which
  of several siblings). State the scope you chose and why, then act if
  the action is cheap and reversible.
- Low: the verb itself is ambiguous, or the action is expensive or hard
  to reverse (moving gigabytes, deleting, restarting services, rewriting
  modules, killing processes). Ask the single cheapest disambiguating
  question before acting.

The cost of being wrong scales the required confidence. Moving 15 GB of
models when the user meant two directories is not recoverable by
apology; ask first. When in doubt between two readings, pick the cheaper
reversible one and say which reading you chose.

## Verb disambiguation

| User says | Default reading |
|---|---|
| "check", "look at", "why", "how come", "find where" | Investigate and report findings first. Do not change code until the user has seen the diagnosis. |
| "fix", "make it work", "get X running" | Implement, then verify with a concrete check. |
| "optimize", "speed up" | Measure first, change one lever at a time, re-measure. |
| "refactor", "clean up" | Propose the target structure before moving code. |
| "stop" | Stop immediately, summarize state, wait for the next instruction. |

When the verb is ambiguous, do the cheapest reading first and state
which reading you chose in the translation record.

## Anti-patterns (observed failure modes)

1. Re-litigation loops. Deciding the same ambiguity three or more
   times without new evidence. Decide once, record it in the
   translation record, and revisit only when new evidence arrives.
2. Silent long stretches. Working hundreds of steps without a visible
   reply while the user waits on a direct question. Answer direct
   questions before starting implementation; post a visible progress
   note at every subtask boundary.
3. Scope assumptions on expensive actions. Silently choosing "the two
   directories" over "all five" over "everything". State inclusions
   and exclusions explicitly; ask when the action is expensive.
4. Guessing facts instead of measuring. Estimating prompt sizes,
   memory, or speeds from priors when a measurement is cheap. Measure.
5. Verb escalation. Turning "find the bottleneck" into "rewrite the
   subsystem". Report the diagnosis; let the user pick the fix.
6. Tool substitution under failure. When a command fails, switching to
   a tool the project forbids. Stop and ask instead.
7. Unreported errors. Fixing a transient failure (HTTP 500, failed
   edit) and never mentioning it. Report every error encountered in
   the final summary.

## Closing the loop

End every task with: what you assumed (from the translation record),
what you did, what you verified with actual checks, and what remains
open. The user corrects cheap assumptions at this point, not three
hours later.
