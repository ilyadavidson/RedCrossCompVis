# Instructions for Claude

## Start and end of every session

- **Start:** read `docs/PROGRESS.md` (project summary, key decisions, open items, log) before doing
  anything else, and run `git pull` if the user hasn't. Work may have happened on another laptop.
- **End** (or when the user wraps up): add a short entry to the log in `docs/PROGRESS.md`, update
  its open items, then commit and push.

## Coding guidelines

These apply to all code in this repo.

1. **As simple as possible.** After writing code, re-read it and ask: can this be done in a simpler way?
   If yes, simplify before finishing. No unused code, no abstractions "for later".
2. **Readability first.** Code should read like a book. Prefer an extra line (a named intermediate
   variable, a plain `if` instead of a clever one-liner) when it makes the code easier to read.
3. **Comment where needed.** Explain the *why* and anything non-obvious (thresholds, Kobo API quirks,
   model choices). Don't comment what the code already says plainly.

## Practical notes

- Never print or commit secrets from `.env` (Kobo token, webhook key).
- Data (`data/`) and trained models (`models/`) are not in git; see `README.md` to recreate them.
- Project context: `docs/PROGRESS.md`, `docs/proposal.pdf`. Structure follows the
  [rodekruis FastAPI guide](https://github.com/rodekruis/python-knowledge-base/tree/main/fastapi).
