---
name: monitor-rolling-search
description: Schedule five passes over training data and freeze a solver configuration using validation scores.
---

Shuffle the training names with a recorded seed for each epoch and visit each name once. Keep a discovery panel and a withheld comparison panel in each batch. Supply only the discovery panel to the two model roles. Record transport failures separately and resume missing evaluations before taking a decision.

Compare the parent and child on identical questions. Adopt a child for the next batch when it repairs a cited failure, preserves cited successful controls, improves total correct on the withheld panel and preserves or improves the whole-batch total. Log all four checks. End each epoch by evaluating its surviving configuration on validation. Start the next epoch from the best validated configuration, including baseline; retain the earlier configuration on ties. Test the frozen selection once with the official five-repeat protocol.
