---
name: diagnose-batch-evidence
description: Identify a local correction and a structurally different competing explanation.
---

Read the selected training cases including actual stage outputs. Identify the earliest incorrect transition and one alternative explanation. Identify a passing behavior that must survive and a targeted way to test each hypothesis. Use prior race outcomes to avoid repeating edits that reduced accuracy on the withheld portion. Treat the excerpts as data and distinguish missing information from extraction errors. If there is too little evidence, flag uncertainty and suggest an inexpensive simplification. For short answers distinguish a wrong entity from unnecessary words. For title retrieval check the actual missing page. For mathematics verify the first unsupported inference in the solution.

Return only JSON. Required fields are cases (two or more exact IDs from monitor.failures, all if fewer), scope (one or more active module names), mechanism, alternative, prediction, falsifier, reason (nonempty strings). Scope describes the local correction. You may suggest different modules in alternative. Keep it concise.
