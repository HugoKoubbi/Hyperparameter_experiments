# Instructions for coding agents

These instructions apply to Claude Code, Codex, and other coding agents working in this
repository. The human researcher owns scientific decisions and cluster-job launches.

Choose the workflow by the requested outcome; do not blend planning, implementation, job
operations, and analysis into one unbounded task. Use `docs/AI_EXPERIMENT_WORKFLOW.md` for the
research and experiment lanes, and `docs/USER_GUIDE.md` for implementation and cluster procedures.

## Before changing anything

1. Read `README.md`, the relevant sections of `docs/USER_GUIDE.md`, and the applicable
   experiment/spec documents. Check `PROGRESS.md` for current status and unresolved choices.
2. Inspect the worktree and preserve existing user changes, including generated results.
   Do not reset, overwrite, or clean files just because they look generated.
3. Turn the request into a small, testable task. If the scientific question, comparison, or
   intended behavior is ambiguous in a way that changes the result, ask before choosing.
   Do not expand the scope to "improve" unrelated code.

## For experimental work

- Start from an experiment brief in `docs/AI_EXPERIMENT_WORKFLOW.md` for any new scientific
  question or campaign. State the hypothesis, measurable prediction, primary outcome, control,
  changed factor, fixed factors, seed plan, compute budget, and decision rule before a large run.
- For a new research direction, first summarize relevant local work and, when useful, primary
  external literature or code. Include contradictory and negative evidence, not just supporting
  examples. Keep a bounded research brief in the conversation unless the work belongs in an
  existing campaign record.
- Treat exploration and confirmation separately. A plot or promising seed is not confirmation.
  Keep the comparison fair; change one factor at a time unless a planned factorial design says
  otherwise. Record deviations rather than silently changing the plan.
- Check the actual code and saved run metadata before asserting what a seed, metric, config, or
  checkpoint means. Do not infer independence, pairing, determinism, or completed work from a
  seed number or a job submission alone.
- Do not launch expensive, remote, or cluster experiments unless explicitly asked. Prefer a
  config/report check, dry run, and small local smoke test first.
- A changed experiment config is a new run, not a resume. Never edit a config or code underneath
  a running job chain; follow `docs/USER_GUIDE.md` for resume and cluster procedures.
- Separate observed results, interpretation, and speculation. Cite the exact config, run, metric,
  code, or document supporting each important claim. State uncertainty and limitations; never
  invent outcomes, citations, or validation.

## For code changes

- Make the smallest change that satisfies the request. Follow nearby patterns and keep scientific
  definitions in their existing authoritative modules.
- Add or update focused tests for behavior changes. Run the smallest relevant test command, then
  the broader suite when appropriate. For model/config changes, use the CPU smoke-test guidance
  in `docs/USER_GUIDE.md` before recommending a cluster run.
- Do not alter tracked results, figures, datasets, or unrelated configs unless requested.
- In the handoff, report what changed, the exact checks run and their outcomes, and anything not
  verified. Do not say a command passed unless it was run and passed.
