# How to work on this project

## Language
- Talk to me in Arabic. Code, comments, commit messages and PRs in English.
- Keep code simple and readable: I read it myself. Explain non-obvious lines in short comments.

## Workflow (every change)
1. Never commit to the default branch. Start a new branch for each feature or fix.
2. Write tests first (TDD), then the code. Run the full test suite before saying anything works.
3. When a feature is done, get it reviewed once (a reviewer subagent), fix what it finds, run the tests again.
4. **Before merging anything, give me a version to try:**
   - build a ready-to-use package (installer, zip, exe, or a preview link — whatever fits this project),
   - send it to me with a short list of what to test, step by step,
   - say plainly what was NOT tested (e.g. things only my PC can check).
5. Push the branch and open a PR so the work is saved, but **never merge until I say "موافق، ادمج"** after testing.
6. Never publish a release, change repo settings, or delete branches/files on GitHub without my explicit approval.

## Safety
- Never put my name, email or other personal data in code, commits, or requests to outside services.
- Don't commit secrets, `.env` files, or large binaries. Check `.gitignore` rules match only what they should (a rule like `engines/` also hides `internal/engines/`; use `/engines/` for the top-level folder).
- If something is blocked (network, permissions), tell me what and why; don't work around it.

## Reporting
- After each step, tell me in a few lines: what changed, test results, and what I need to do next.
