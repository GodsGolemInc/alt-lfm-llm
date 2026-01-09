# Repository Guidelines

## Project Structure & Module Organization
This repository is currently empty at the root level. When adding content, keep a predictable layout, for example:
- `src/` for application/library code
- `tests/` or `__tests__/` for automated tests
- `assets/` for static files (images, fixtures, etc.)
- `scripts/` for tooling or developer utilities
If the project is intended to stay minimal, document any nonstandard layout choices here as they are introduced.

## Build, Test, and Development Commands
No build or test commands are defined yet. Once tooling is added, list the primary workflows here with short explanations, such as:
- `npm run dev` for local development
- `npm test` for the test suite
- `make build` for release builds
Keep this section current with actual scripts or make targets so contributors can run the project quickly.

## Coding Style & Naming Conventions
There are no enforced style rules in the repository yet. When you introduce a language or framework, add:
- Indentation rules (e.g., 2 spaces for JS/TS, 4 spaces for Python)
- File naming (e.g., `kebab-case` for JS modules, `snake_case` for Python)
- Formatting/linting tools (e.g., `prettier`, `eslint`, `ruff`) and how to run them
Prefer consistent naming across directories and avoid mixed conventions.

## Testing Guidelines
No test framework is configured yet. When tests are added, document:
- Framework name (e.g., `pytest`, `jest`, `go test`)
- Test file naming (e.g., `test_*.py`, `*.spec.ts`)
- How to run unit vs. integration tests
Clarify any coverage expectations if you adopt them.

## Commit & Pull Request Guidelines
There is no commit history to infer conventions. Until a pattern emerges:
- Use concise, imperative commit messages (e.g., "Add API client")
- Keep commits scoped to a single logical change
For pull requests, include a short summary, testing notes, and any relevant screenshots or logs.

## Security & Configuration Tips
If you add secrets or configuration files, keep them out of version control and document required environment variables in a future `README.md` or `.env.example`.
