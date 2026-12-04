---
name: diagnose-rolling-batch
description: Identify a recurring solver failure from labeled training cases and stage-level execution evidence.
---

Review the discovery panel. Group errors by what went wrong between the question, the available evidence, the generated output and the scorer. Read the original case cards for your evidence, including the gold and actual outputs. Use the trace pages when attributing a fault to an intermediate stage. A gold answer describes the evaluation target; check whether the evidence available to the solver supported it.

Propose one mechanism supported by at least two distinct failed cases. Pick a successful control when one exists, and explain what a change must preserve. Name the one or two editable modules implicated, the behavior expected on another question and an observation that would contradict your diagnosis. Distinguish observations from interpretations. If the evidence is mixed or the available modules cannot address it, return skip and explain why.
