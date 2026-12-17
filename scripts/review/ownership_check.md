Apply the complexity and ownership checks in the repository-root REVIEW.md to the actual PR diff and base. Check the PR description, linked evidence or commit messages against the source.

For each relevant change, identify the owner and existing primitives. Check applicable upstream APIs and any required prior agreement under AGENTS.md rule 3. Report missing evidence separately from demonstrated defects. If required upstream access is unavailable, state what remains unverified.

For each finding, cite the affected location, consequence and smallest correction. Group repeated instances. Use the verdict definitions in REVIEW.md. Missing required evidence yields unverified unless a confirmed blocking violation already warrants fail.
