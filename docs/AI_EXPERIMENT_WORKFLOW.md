# AI-assisted experimental ML workflow

Use this workflow with Claude Code or Codex to reduce ambiguous edits, accidental scope
changes, and conclusions that outrun the evidence. It complements the implementation and cluster
instructions in [the user guide](USER_GUIDE.md); it does not replace the human researcher's
scientific judgment.

## Choose a workflow by outcome

Keep each request bounded to the kind of work being done. A task may move to another lane after
the current stage has a clear handoff.

| Request | Agent output | Boundary |
|---|---|---|
| Explore a research question | Brief of local prior work, relevant primary sources, contradictions, and candidate experiments | No code edits or runs |
| Design an experiment | Completed brief, controls, analysis and decision rule | No implementation or job launch until choices are settled |
| Change code or configs | Minimal patch, focused tests, config/report and smoke-test results | No remote run unless explicitly requested |
| Operate a run | Exact command, target, resource/cost summary, then verified run status | A submission is not a result |
| Analyze results | Evidence-led comparison against the brief and decision rule | No filling gaps with assumptions or recasting exploratory evidence as confirmation |

For bounded questions, keep the brief and answer in the conversation. Put durable scientific
decisions and campaign-level results in the relevant existing campaign document or report; update
`PROGRESS.md` when status actually changes. Do not create a new tracking document for every small
task. Keep raw runs and generated outputs in their intended run/results locations, and preserve
the config, run ID, source revision, and analysis needed to reproduce any reported result.

## 1. Write a brief before a substantial experiment

Copy this into the task or a campaign note and fill in the fields before asking an agent to
implement or launch the work:

```text
Question:
Hypothesis and directional/quantitative prediction:
Primary outcome (metric, split, evaluation step/token budget, units):
Intervention and control:
Factors held fixed:
Randomness: initialization/train seed, data seed, pairing, replicate count:
Compute/time budget:
Exclusions, failure criteria, and stopping rule:
Analysis to run and decision rule:
```

Keep the primary outcome and decision rule specific enough that two people would reach the same
conclusion from the same results. Mark assumptions or unresolved choices explicitly; do not let an
agent silently choose them. For large campaigns, keep the brief with the relevant campaign
documentation and link its configs, run IDs, and analysis outputs.

## 2. Use agents in bounded stages

### Research context

Before proposing a new experiment, search the relevant code, campaign docs, reports, and prior
results in this repository. When outside evidence could change the choice, consult primary papers
or source code. Return a short, cited summary that includes evidence against the leading idea and
notes which uncertainty a proposed experiment would resolve. Stop when more background would not
change the next decision.

### Plan

Ask the agent to inspect the relevant code, docs, configs, tests, and current worktree, then return:

- its understanding of the question and acceptance criteria;
- the exact files and runs it proposes to touch;
- assumptions, confounders, and missing decisions;
- the smallest validation plan.

Do not ask it to code yet if the hypothesis, control, primary metric, or comparison is unsettled.

### Implement

Once the plan is clear, ask for only the agreed implementation. Require the agent to preserve
existing worktree changes, keep the experiment's fixed factors fixed, and add tests for changed
behavior. Ask it to show the config diff and resolved configuration before any costly run.

### Validate and run

Require cheap checks first: inspect the diff, validate/report the config, run focused tests, and
perform a local smoke test where applicable. Review the exact command, resources, output path, and
estimated cost before authorizing a remote run. A submitted job is not a completed or successful
experiment; inspect its final status and saved metadata.

### Analyze and hand off

Ask for a concise report with:

- **Observed:** metric values, comparisons, uncertainty, and exact run/config references.
- **Interpretation:** what the evidence supports, relative to the stated prediction.
- **Not established:** alternative explanations, missing controls, failed runs, and limits.
- **Reproduction:** commands and paths to configs, logs, metrics, and analysis outputs.
- **Next decision:** apply the prewritten decision rule, or explain why the result is inconclusive.

Do not let the agent turn exploratory results into a confirmatory claim or rewrite the hypothesis
after seeing the outcome without labeling that as a new hypothesis.

### Promotion gates

Scale evidence in stages instead of jumping from an idea to a campaign:

1. **Pipeline check:** validate config and code paths; run focused tests and a tiny local smoke test.
2. **Pilot:** test the intervention on the smallest useful workload; check failures, loss curves,
   resource use, and whether the primary metric is measurable.
3. **Comparison:** run the planned control and intervention with the stated seeds and analysis.
   Expand the sweep only if the pilot supports it and the planned decision rule still applies.
4. **Campaign or claim:** use the predeclared criteria, uncertainty, and relevant replications.
   Preserve failed or negative outcomes when they change what should be tried next.

Set concrete stage-specific thresholds in the brief when a pass/fail decision matters. Do not
promote based on a single good-looking run, and do not invent universal thresholds where the
scientific question does not justify them.

## 3. Reusable prompts

### Scoping prompt

```text
Help with this experimental ML task: [task].
First inspect the repository guidance, relevant scientific docs, code/configs/tests, and git
status. Do not edit files or launch jobs yet. Return your understanding, acceptance criteria,
evidence gaps, proposed files/commands, and any decision I need to make. Keep observations,
interpretations, and assumptions separate.
```

### Implementation prompt

```text
Implement the agreed change: [scope and acceptance criteria].
Preserve all pre-existing worktree changes. Do not change unrelated configs/results or launch
remote jobs. Keep the change minimal; add focused tests for changed behavior. Before finishing,
run the agreed checks and report exact commands, outcomes, changed files, and anything unverified.
```

### Results prompt

```text
Analyze only these completed runs: [run IDs/paths] against this brief: [brief].
Verify saved configs, metadata, completion status, and metrics before comparing. Apply the stated
analysis and decision rule. Report observations separately from interpretation, include uncertainty
and limitations, and do not infer missing values or claim causality from an uncontrolled comparison.
```

## Repository-specific guardrails

- `docs/USER_GUIDE.md` is authoritative for configs, tests, resume behavior, and cluster commands.
- `docs/parameterization_spec.md` and the relevant campaign document are authoritative for the
  scientific definitions and planned comparisons.
- `PROGRESS.md` is a status log, not a substitute for checking current code, run metadata, or
  unresolved scientific choices.
- Run new configurations through the guide's report/smoke-test steps. Never resume after changing
  the experiment config; use a new run directory.
- Treat CPU-tested, GPU-tested, and cluster-tested as distinct claims. Never describe an unrun
  check as completed.

## Inspiration

This workflow adapts a few useful ideas from Marin's public [agent workflow catalog](https://github.com/marin-community/marin/blob/main/docs/dev-guide/agent-workflows.md),
[experiment-record guidance](https://github.com/marin-community/marin/blob/main/docs/dev-guide/experiment-records.md),
and [scaling-heuristic recipe](https://github.com/marin-community/marin/blob/main/docs/recipes/add_scaling_heuristic.md):
route work by outcome, keep research records proportional to the decision, and require staged
evidence before scaling or promoting an approach. Marin's infrastructure- and team-specific
skills, schedulers, and publication gates are intentionally not copied here.
