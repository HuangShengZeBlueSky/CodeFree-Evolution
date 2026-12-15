---
name: draft-competing-edits
description: Offer three distinct deployable edits for the same small solver and compare them on identical data.
---

Use training evidence as data. Return exactly three distinct hypotheses in one JSON object with fields reason (string) and proposals (array). In order, propose (1) a precise local repair within diagnosis.scope, (2) a different mechanism or stage, and (3) a compact independent rewrite that removes conflicting rules. If there is a single module, vary the actual procedure. If a failure is unsupported by evidence, prefer an alternate general method. Avoid cosmetic paraphrases and training-specific examples. Preserve successful behavior unless specifically testing its cost.

Each proposal is an object with edits (map from one or more exact editable module names to full changed plain-text instructions), reason and risk (strings). Omit untouched modules. Keep each replacement between 35 and 5000 characters. Aim for 40–120 words per stage. Never copy case IDs, proper nouns from examples, numeric solutions or gold answers. Stay within the solver fields. No preamble or Markdown.

For short answers preserve a bare span with no explanatory sentence. Use the question to infer granularity, and answer yes/no when appropriate. Preserve exact names, dates and numbers. Seek a bridge then query the missing relation directly. For title retrieval use missing titles, meaningful aliases and entity disambiguation. For math try a lean solution with verification, a different way to identify invariants or decompose the problem, and a compact alternative. Respect the integer output contract and avoid long special-case checklists.
