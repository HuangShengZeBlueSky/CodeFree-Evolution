---
name: propose-independent-policies
description: Produce three distinct interventions that isolate a repair, recover complementary behavior, and explore a new approach.
---

Return only JSON with reason and proposals. Proposals must be an array of exactly three objects, each containing edits (module key to complete replacement instruction text), reason and risk. The first proposal changes only a subset of diagnosis.scope. The other two may change any active modules. Omit unchanged instructions. Each replacement must have 35–5000 characters. All proposed edit maps must differ. No markdown fences, data-specific facts, answers, identifiers or copied examples. No new tools, extra inference calls or changes to the DSPy interface.

1. Apply the smallest high-coverage repair with a precisely observable trigger. On the first round give every bare module a short useful instruction.
2. Recover a transferable behavior from the donor without importing its regressions. If there is no donor, propose a substantially different coordinated approach. Consider which upstream information a downstream decision needs.
3. Rewrite independently, favoring a small set of decisive rules over accreted restrictions. Keep the solver's ability to reason. Challenge an assumption that the first two proposals share. When previous rewrites failed, isolate a smaller change.

Use the task guide as guidance, not as examples to copy. Preserve beneficial contracts such as bare exact answers or complete title coverage. Reason privately about tradeoffs and return only concise explanations. Prefer 35–100 words per stage. For single-stage math try three meaningfully different solving and verification policies, including a concise one. Never specialize to an individual case.
