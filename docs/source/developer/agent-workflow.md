# Agent Workflow

## Before Starting

1. Read [docs/source/developer/index.md](index.md), then the relevant thematic page(s).
2. **Search before writing** — `grep -r "keyword" myosuite/` and check [library-usage.md](library-usage.md). Compare behavior and constraints before reusing or extending an implementation.
3. Plan non-trivial work in `tasks/todo.md`. Follow [Agentic coding](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md#agentic-coding) to decide when to involve maintainers.

## Work Loop

1. Implement following [engineering-standards.md](engineering-standards.md).
2. Verify correctness (tests, diffs). Run the commands in [AGENTS.md](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md).
3. Update any wiki page affected by the change.
4. If this change is going into a PR to `dev` introducing a new feature or a
   critical/breaking change, append an entry to [docs/source/developer/log.md](log.md). Routine
   fixes, refactors, and doc edits don't need a log entry.

## After a User Correction

Update `tasks/lessons.md` with the pattern to avoid repeating it.

## Subagent Strategy

- One focused task per subagent — subagents have no memory of sibling sessions.
- Always scope subagent prompts with: *"Search for existing implementations of X before writing anything new."*
- Use subagents for research, exploration, and parallel analysis to keep the main context clean.

## Wiki Maintenance

Update wiki pages when a change affects: repository structure, architecture contracts, coding standards, or agent operating assumptions. Keep edits factual and incremental.
