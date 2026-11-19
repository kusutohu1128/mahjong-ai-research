# Experimental results and evidence quality

**Observation cutoff: 2026-11-17.** Every number below is transcribed from the completed, dated study reports in the private research archive. No independent experiment or statistical recalculation was performed for this publication. Mean ranks are lower-is-better; comparisons **must not** be combined across different opponents, seeds or study conditions.

## 1. Student model: imitation is not strength

| Study | Outcome | What it does not prove |
| --- | --- | --- |
| v4, 202M student | Teacher agreement on non-forced moves: **37.1%**; mean rank **3.812** in one 16-hanchan Mortal-three-opponent evaluation | General competitive ability |
| v5, one DAgger-style data aggregation pass | Teacher agreement **45.5%**; in a shared 32-hanchan evaluation v4 and v5 each averaged **3.906** | Better teacher imitation becoming better play |

The 3.812 v4 result and the 3.906 joint comparison use different conditions and are not a before/after effect estimate. V5's dataset included student-visited states, teacher decisions, and hand-level split controls.

## 2. Self-play on the 202M student

### Earlier L05/L06 training

Two approaches on the prior training path (about 151M trainable parameters) each had three training roots of 512 hanchan. Combined **3,072 training** and **4,096 development evaluation** hanchan, including predetermined intermediate and endpoint assessments. The evaluation opponents were simpler fixed policies and C0; not the final Mortal-strength comparison.

| Method | 3-root mean rank difference from C0 | Conditional exploratory 95% interval |
| --- | ---: | --- |
| A, fixed baseline | **−0.0188802** | [−0.0364583, −0.0013021] |
| B, learned value baseline | **−0.0136719** | [−0.0345052, +0.0071615] |

The predetermined practical improvement gate of −0.05 was not reached. **No candidate selected.**

### S24, completed 2026-11-16

S24 froze the approximately 202M-parameter C0 body and trained a **119,635-parameter native action head**. A used a fixed 17-feature baseline; B used a detached-state online MLP critic. Each had 3 training roots × 512 training hanchan × 128 updates; six distinct trained variants total, not 3,072 games of training for one model. There were **1,792 development evaluations** against S42 and Mortal582500, with common 32-wall-block conditions and seat rotations.

| Policy | Mean rank across study evaluation |
| --- | ---: |
| Initial C0 | 3.101562 |
| A1 | 3.113281 |
| A2 | 3.105469 |
| A3 | 3.074219 |
| B1 | 3.128906 |
| B2 | 3.089844 |
| B3 | 3.113281 |

| Paired contrast | Mean rank difference | Exploratory 95% interval |
| --- | ---: | --- |
| A − initial | **−0.003906** | [−0.098958, +0.092448] |
| B − initial | **+0.009115** | [−0.066439, +0.092448] |
| B − A | **+0.013021** | [−0.067741, +0.089844] |

Prespecified candidate gate: mean improvement at most −0.05, at least 2 of 3 roots improving, remaining root regression at most +0.05; B also needed to beat A on corresponding conditions. **Selection: none.** No favorable root or intermediate checkpoint was substituted after looking at results. Entire S24 completed, including 102 logical checkpoints and native replay / archive verification.

## 3. Frozen public-Mortal baseline: FS experiments

FS studies use a **different model lineage and evaluation regime** from S24. Their shared public starting point has stronger initial performance in these selected evaluations. Native Q updates and PPO-style rank-policy learning are distinct methods.

### FS3: longer Q training worsened playing strength

A single preselected R1 series extended native Q/aux training to 512 hanchan. On the same two opponents / 24 shared wall blocks / four seat rotations, the 192 hanchan per evaluated policy gave:

| Policy | Mean rank |
| --- | ---: |
| Frozen initial | **2.437500** |
| R1 after 128 training hanchan | 2.468750 |
| R1 after 512 training hanchan | **3.609375** |

512 − initial = **+1.171875 rank**, exploratory 95% interval **[+1.026042, +1.312500]**. This is a substantial regression in this preselected root and development setting. It does not invalidate all Q learning or prove a specific root cause. An observed training loss reduction did not preserve playing strength.

### FS5 and FS6: reducing updates avoids severe regression, not yet improvement

These use a **shared 64-hanchan development set**, unlike FS3's 192-per-policy result. Do not mix the raw means between those tables.

| Method | Shared 64-case mean rank | Difference from initial |
| --- | ---: | ---: |
| Initial public Mortal | **2.500000** | 0 |
| FS3 full-body native Q training, same checkpoints | 3.656250 | +1.156250 |
| FS5 body frozen, Q/aux updated | **2.578125** | +0.078125 |
| FS6 body lr 1e−6, Q/aux lr 1e−5 | **2.609375** | +0.109375 |

FS5 vs FS3 full-update difference: **−1.078125**, exploratory 95% interval [−1.328125, −0.828125]. FS6 vs FS3: **−1.046875**, interval [−1.296875, −0.765625]. Both mitigate the large regression. Neither was selected as stronger than initial, and both are limited development comparisons.

### FS7B / FS7C: learn from the player's final rank

PPO-style training from public initial with fixed body and a rank-based terminal reward, 3 roots × 64 training hanchan, 96 accepted epochs in total. FS7C used **512 development evaluation hanchan** for 4 policies (128 each), two fixed peers, common 16 blocks and four seats.

| Policy | Mean rank |
| --- | ---: |
| Frozen initial | 2.492188 |
| R1 | 2.476562 |
| R2 | 2.539062 |
| R3 | 2.445312 |

Three-root average difference from initial **−0.005208**, exploratory 95% interval **[−0.067708, +0.075521]**. No consistent improvement, no selected checkpoint. The rank policy **changed some complete game trajectories**; action changes are not evidence that those changes are better.

### FS8 / FS8B: a more useful baseline mechanism, not yet a stronger model

A frozen public auxiliary net predicted a rank expectation from public information. On 48 diagnostic games / 12 wall blocks, estimated first-epoch raw gradient variance for this fixed baseline relative to zero baseline was:

| Measure | Value |
| --- | ---: |
| Baseline0 variance trace | 0.254115806 |
| Frozen auxiliary variance trace | 0.177448924 |
| Variance ratio | **0.698299435** |
| Exploratory 95% interval | **[0.574975, 0.827930]** |

FS8B then exercised **actual optimizer updates** and fully saved/read-back two small test checkpoints, with 28 independently checked conditions passing after an audit registry fix. **No full new training / strength evaluation was performed in FS8B.** The 0.698 variance ratio is not a rank improvement or a guaranteed 30% reduction in required compute.

### FS9: staged, not executed

Proposed comparison: **three independent 64-hanchan training roots**, zero vs frozen-aux baseline; new 384 development evaluations combined with 512 inherited FS7C evaluations, giving 896 cases in the proposed analysis. Six full composite checkpoints were proposed. FS9's prepared worker was **not executed** and a later critical review found flawed one-time-cost extrapolation, tight runtime admission, and insufficient predeclared decision sensitivity. Existing 100 CU authorization was not an authorization to run a new 104-CU proposal.

## 4. Hosted decision agents: separate from the self-trained model

A few small real-API comparisons with Jev and GPT-6 Luna, and a 100-perspective committee-based decision prototype, were run. They involve **no weight updates** and should not be combined with self-play rank curves. The 100-question rule comprehension experiment recorded **69/100** on form A, **62/100** on form B without extra explanation, and **71/100** on form B with selected rule context. Rotating option order changed many responses. See [LLM agents](LLM_AGENTS.md).

## 5. How to interpret the studies

- A four-seat rotation of one wall seed is **one correlated block**, not four independent seeds.
- Improvement on the development opponents is **not** holdout improvement or world-class play.
- Bootstrap intervals are exploratory and may not account for selection over multiple earlier experiments.
- Native trace auditing proves specific legal actions and score/state consistency, **not** general correctness or stronger strategy.
- A completed/verified checkpoint proves repeatable engineering state within the tested limits, **not** beneficial optimization.
- The raw complete model artifacts and private run evidence are not distributed in this publication.
