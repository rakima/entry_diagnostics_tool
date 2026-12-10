# Development Guidelines

## Scope and Repository Boundaries

This file defines the development rules for this independent tool repository.
Follow applicable, more specific `AGENTS.md` files in subdirectories.

- This repository is independent of `autocfd_platform`, even when cloned under its `tools/` directory.
- Before any Git operation, confirm the repository root with `git rev-parse --show-toplevel`.
- Do not modify, stage, commit, push, or create PRs in the parent repository or other repositories unless explicitly requested.
- Do not access production trading accounts, submit real orders, or expose credentials without explicit authorization.

## General Principles

- Prioritize correctness, readability, maintainability, and reproducibility.
- Follow the existing project structure and coding style.
- Prefer simple implementations and existing dependencies.
- Keep changes within the requested scope; preserve existing user changes.
- Do not overwrite, discard, or revert unrelated changes.
- Make reasonable low-impact decisions autonomously and report assumptions.
- Request confirmation when requirements conflict, a destructive operation is required, or a material architectural, API, data, or operational change exceeds the requested scope.

## Before Starting Work

1. Read applicable `AGENTS.md` files.
2. Confirm the repository root, remote, current branch, HEAD, and working tree status.
3. Identify existing staged, unstaged, and untracked changes.
4. Fetch the intended remote and identify the latest base branch (normally `origin/main`).
5. Identify dependencies on unmerged branches or PRs.
6. Create a dedicated working branch from the appropriate base before editing files.

Do not assume the working tree is clean. If unrelated changes cannot be safely isolated, stop and report the conflict. Do not automatically stash, reset, or discard user changes.

For small tasks, proceed directly after inspection. For larger tasks, plan independently verifiable work items and implement and verify them incrementally.

## Code Quality

- Prefer focused functions, explicit data flow, meaningful names, low nesting, and actionable errors.
- Keep domain logic, I/O, and presentation separated where appropriate.
- Avoid duplicated logic, dead code, unnecessary abstractions, and broad exception handling.
- Do not introduce dependencies without a clear benefit; update dependency and lock files when applicable.
- Do not hard-code environment-specific absolute paths or credentials.
- Do not suppress lint warnings or weaken tests merely to make checks pass.
- Keep logs free of secrets and sensitive account information.
- Update documentation when behavior, commands, configuration, interfaces, or operational procedures change.

## Testing and Verification

Add or update tests when behavior changes. Cover expected behavior, important boundaries, failure cases, and relevant regressions.

Before committing each logical work item, run the relevant checks. Before creating the PR, verify the integrated state using the following checks as applicable:

- Related tests and affected subsystem regression tests
- Full test suite
- Lint and format checks
- Type checking when configured
- `git diff --check` and `git diff --cached --check` before committing

Distinguish passed checks, failures introduced by the change, pre-existing failures, unavailable checks, and checks not run. Do not claim that an unexecuted check passed. Do not treat a work item as complete if material verification failures remain unresolved.

## Git Workflow

### Authorization and Task Boundaries

An approved implementation request authorizes branch creation, implementation, testing, commits, pushes to the task branch, and PR creation in this repository. No separate approval is required for these routine operations unless the user explicitly restricts them.

A task is an independently reviewable feature, fix, refactor, documentation change, or other requested deliverable. A task may contain multiple logical work items. A read-only investigation, consultation, or proposal does not authorize implementation or Git changes.

### Branches

Never commit directly to `main` or another protected base branch.

Create a dedicated branch for each task. Normally, one independently reviewable task corresponds to one branch and one PR. Do not combine unrelated tasks or reuse a previous task branch for new work. For review corrections to an existing PR, use that PR's branch.

Use lowercase, concise, hyphen-separated branch names with these prefixes:

```text
feature/<name>
fix/<name>
refactor/<name>
docs/<name>
research/<name>
chore/<name>
```

Start from the latest appropriate remote base, normally `origin/main`. If work depends on an unmerged branch or PR, identify and report the dependency; do not silently duplicate it or change the PR base without authorization.

### Commits and Pushes

Split a task into logical, independently reviewable work items. Complete and verify each work item, then commit it and push the task branch to its intended remote before proceeding to the next work item.

A good commit should:

- Represent one meaningful change explainable in one sentence.
- Include related tests when practical.
- Keep the project in a working state whenever practical.

Avoid mixing unrelated changes, committing temporary output, splitting solely by file, committing arbitrary intermediate steps, and creating one large everything commit.

When requirements contain multiple independently testable items, map each item to at least one commit by default. Keep related implementation and tests together when practical. Separate test commits only when tests span multiple implementation commits or form an independent reviewable change.

Before each commit:

1. Inspect the diff and confirm the requested scope.
2. Run relevant tests and quality checks.
3. Stage only intended files or changes; do not blindly stage all files.
4. Review the staged diff and check for secrets, generated files, and unrelated changes.
5. Commit using the prescribed message format.
6. Push to the correct remote task branch (`git push -u origin <branch>` for the first push when `origin` is the intended remote).

Do not defer all commits and pushes until task completion. Do not create empty commits or artificial work items merely to increase commit count. If a push fails, report the failure and do not overwrite remote history or silently proceed to further work items.

Before the final PR, compare the completed commits against the requested requirements and confirm all requested behavior is represented.

### Commit Messages

Use the following prefixes with Japanese descriptions:

```text
add: 機能追加
fix: 不具合修正
ref: リファクタリング
test: テスト追加・修正
doc: ドキュメント更新
chore: 開発環境・管理設定の整理
```

Examples:

```text
add: 取引履歴のCSV出力機能を追加
fix: 入力値検証の境界条件を修正
ref: 設定読込処理を共通化
test: ファイル読込失敗時のテストを追加
doc: セットアップ手順を更新
chore: Git管理対象外の設定を整理
```

Do not amend, rebase, squash, or rewrite published history unless explicitly instructed. Never force-push.

## Pull Requests

After all requested implementation and verification are complete, push any remaining intended commits and create a PR targeting the appropriate base branch, normally `main`.

- PR creation is a mandatory deliverable for implementation tasks, not an optional follow-up.
- Check for an existing PR from the same branch and update it instead of creating a duplicate.
- Create a ready-for-review PR by default. Use a draft PR only if the user requests it.
- Write the PR title and description in Japanese by default.
- Include the objective, main changes, scope boundaries, test and quality-check results, review priorities, known limitations, remaining issues, dependencies, and operational impact when applicable.
- Provide the PR URL in the final report.
- PR review, approval, and merge decisions belong to the user. Do not approve, merge, enable auto-merge, or bypass branch protection on the user's behalf.
- After creating or updating the PR, stop and wait for user review. Implement review corrections only when requested, using the same branch and logical commit/push workflow.

If authentication, permissions, branch protection, or tooling prevents pushing or creating a PR, preserve the work and report the exact blocker. Do not claim completion of an operation that failed.

## Safety

Never force-push, rewrite shared history without explicit instruction, delete branches without explicit instruction, discard user changes, or run destructive commands against unresolved paths.

Do not commit credentials, tokens, private environment values, raw production or market data, generated reports, caches, virtual environments, or temporary files unless the relevant non-sensitive artifact is explicitly requested and permitted.

Prefer recoverable operations. Confirm exact targets before destructive actions. If safe continuation is not possible, stop and report the blocker.

## Final Report

Report concisely in Japanese:

- Outcome and changed files
- Important decisions and assumptions
- Tests and quality checks performed and their results
- Checks not run and reasons
- Branch name and commit hashes/messages
- Push status and PR URL/status
- Working tree status
- Known limitations, unresolved issues, and operational impact when applicable

## Definition of Done

An implementation task is complete when all applicable conditions are satisfied:

- Requested implementation is complete and scope boundaries are respected.
- Relevant tests and quality checks pass; limitations are accurately reported.
- Documentation is updated when needed.
- Logical work items are committed and pushed to the task branch individually.
- The integrated state has been verified.
- A PR has been created or updated and its URL reported.
- The working tree state is reported and unrelated user changes are preserved.
- The PR remains unmerged for user review and approval.

Code generation alone does not constitute task completion. User approval and merge are separate from completion of the implementation task.
