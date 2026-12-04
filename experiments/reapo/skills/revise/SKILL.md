---
name: revise-rolling-instructions
description: Convert a checked diagnosis into a transferable instruction edit within a fixed solver.
---

The handoff includes original_case_evidence for every cited case: task input, reference answer or evidence titles, actual answer or retrieved titles, and score. Read these before writing. Use read_case to inspect full reasoning or intermediate traces where they matter. Compare the solver's inputs, raw output and reference answer with the attributor's interpretation. Inspect another case or the module trace when the report omits material evidence. Decline a diagnosis contradicted by its sources.

Draft a small change in the implicated module, or a coordinated change in two modules when an upstream output must supply a specific downstream input. Spell out what the solver should do, when to do it and what to output. Derive a task rule that could be followed on a new question. Keep training answers, case-specific facts, names and worked solutions out of the instruction. Preserve helpful parent behavior. Return replacements only for the edited modules, plus a reason. Use skip when no supported edit is available.
