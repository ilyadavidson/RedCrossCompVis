# Coding guidelines for this project

These apply to all code in this repo.

1. **As simple as possible.** After writing code, re-read it and ask: can this be done in a simpler way?
   If yes, simplify before finishing. No unused code, no abstractions "for later".
2. **Readability first.** Code should read like a book. Prefer an extra line (a named intermediate
   variable, a plain `if` instead of a clever one-liner) when it makes the code easier to read.
3. **Comment where needed.** Explain the *why* and anything non-obvious (thresholds, Kobo API quirks,
   model choices). Don't comment what the code already says plainly.

Project context: see `README.md` and `docs/proposal.pdf`. Structure follows the
[rodekruis FastAPI guide](https://github.com/rodekruis/python-knowledge-base/tree/main/fastapi).
