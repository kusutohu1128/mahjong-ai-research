# Failure analysis: why 'more training' was not the answer

## The observed problems

1. **Imitation without strength:** v4 to v5 improved agreement with Mortal's non-forced actions, but the shared mini-league did not improve average rank.
2. **Action-support mismatch:** In S09, expanding legal-action support altered policy output immediately, before learning. Roughly 0.398 probability mass moved outside prior support in an observed diagnostic, and 729 of 2,734 greedy-ID choices changed. This confounded subsequent optimization.
3. **S14 support-preserving initialization:** Reducing total initial probability outside former support to 0.001 preserved previously recorded decisions on a fixed replay. A plausible fix for initial collapse; also a plausible limitation on discovering new actions. Whether it blocks useful long-run exploration remains unproven.
4. **Weak policy change:** S17/S18 recorded nonzero gradients and changed weights but only about 1.8–2.4% change in modal action ID on selected fixed observations from short to extended training. No reliable rank gains followed.
5. **Q-loss vs playing strength:** FS3's loss fell while one model's fixed-opponent mean rank worsened dramatically after 512 training hanchan. FS4 investigated update, target, replay and representation alignment; tested cases did not isolate a single root cause.
6. **Frozen-body mitigation:** FS5/FS6 materially reduced the FS3 regression, suggesting changes to model update scope matter, but neither gave convincing initial-benchmark improvement.
7. **Critic variance vs benefit:** FS8's gradient variance result supports a mechanism worth testing, not a playing-strength claim. The actual rank effect requires its own study.

## Experiment-control problems documented in the archive

- S24 consumed substantial GPU time before fully ruling out more basic return/objective alignment issues. The Nov 17 critical review says technical feasibility had been a stronger justification than the expected information gain warranted.
- At least one earlier recovery involved shared optimizer tensors that advanced the clock of a reference state unexpectedly. A deep-copy separation corrected the inspected comparison.
- FS8B had a preventable capacity-string rewrite error, an outdated entry-point assertion, and a registry reconciliation gap. These were corrected without erasing failed costs or failed-audit evidence.
- FS9's planned remaining-cost projection incorrectly treated a one-time archive/replay check as a recurring cost for every remaining batch. That could prevent useful work before training. Its GPU reservation/admission strategy also had overly tight pre-allocation slack.
- Too many separate run-specific controllers, duplicated helper logic, and repeated full-inventory checks increased engineering overhead. The recommendation was to repair specific proven failure points, not rewrite the entire platform before learning.

## No unsupported causal stories

The observations are consistent with several hypotheses:

- High-variance terminal rewards make useful credit assignment difficult.
- On-policy collection hardly samples previously suppressed valid actions.
- The constrained action head lacks necessary representational flexibility.
- Training distribution / stochastic behavior and greedy evaluation are misaligned.
- Value or Q targets are insufficiently aligned with actual hanchan ranking.

**None of these is proven to be the unique cause.** In particular, lowering critic MSE, seeing a smaller gradient variance, or finding small KL does not identify a single root cause.

## Anti-patterns to avoid

- Automatically extending training only because gradients and checkpoints look healthy.
- Selecting the best root, best opponent, or intermediate checkpoint after reviewing results.
- Treating a symmetric four-self-play-table mean rank of 2.5 as evidence of competitive strength.
- Claiming rank improvement from a tiny LLM rule-quiz, a single hand, or a pretty browser interface.
- Adding further tests unless they answer a decision that matters.

The Nov 17 critical review explicitly returned FS9 to design and cost revision. The next experiment should be justified by a **fixed question, meaningful effect threshold, uncertainty tolerance, all-in compute budget and acceptance/stop rules**.
