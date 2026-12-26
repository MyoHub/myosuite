# Agent Workflow

1. **Understand the change.** Identify the supported behavior. Reproduce bugs before editing. Read the relevant [developer guide](index.md).
2. **Check reuse and scope.** Search MyoSuite, myo_sim and relevant [libraries](library-usage.md). Apply [AGENTS.md](https://github.com/MyoHub/myosuite/blob/dev/AGENTS.md#agentic-coding) before coding. Resolve routine details independently and obtain required decisions first.
3. **Implement one change.** Update affected callers, tests and documentation together. Add a [developer log](log.md) entry for new features or critical or breaking changes targeting dev.
4. **Verify the diff.** Run the required verification and affected tests. For bugs, repeat the same reproduction. For stacked PRs, set `MYO_REVIEW_BASE` to the fetched parent branch ref before running `scripts/review/local_review.sh`.
5. **Review and hand off.** Have a separate reviewer compare the diff against the actual PR base using [REVIEW.md](https://github.com/MyoHub/myosuite/blob/dev/REVIEW.md). Link evidence once, update the same summary after fixes and apply the human approval gates.
