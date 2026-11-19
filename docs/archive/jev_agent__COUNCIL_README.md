# Mahjong council

`council.py` declares 100 specific perspectives in ten committees. Every independent specialist receives the same projected public state, computed evidence, and all original legal choices. It sees no other votes. Representatives see only their own committee's ballots. Disagreeing committees receive one additional categorical hypothesis request. Up to three actual contested actions go to three challenge judges; if all specialists and representatives agree there is no contest, so challenges are skipped. A separate diagnosis and a final arbiter complete reconciliation. Diagnoses are categories, not generated reasons or established explanations; no chain-of-thought is requested. Ties in the two reported pluralities are resolved by original legal-action order and do not dictate the final choice.

The public ledger includes observations on forced moves, and a forced move triggers no council requests. The existing engine projection converts seat and round winds to 0–3; the council retains that representation. The evidence extractor fails closed on unsupported or inconsistent states, including calls whose earlier public discard was not observed. Reaction actions have no hypothetical discard metrics: the raw public state and available evidence remain visible. Effective copies are upper bounds, not wall counts; shanten does not ensure yaku; genbutsu only concerns ron against the specified opponent. The council does not read hidden hands, wall, seed or Mortal predictions. Traces contain action descriptions and facet ballots, not raw hands, request payloads or credentials. `--no-reconciliation` stops after 100 votes and chooses plurality; it is an ablation, not the reconciled policy.

Run offline from the project root, with its environment activated:

```sh
python -m unittest discover -s jev_agent/tests
python -m jev_agent.council_duel --one-decision --seed 42 --seat 0 --out council_seed42_mock.jsonl
```

The following command is for the operator to run, not executed by this implementation task:

```sh
python -m jev_agent.council_duel --live --one-decision --seed 42 --seat 0 --max-calls 300 --max-input-tokens 1000000 --max-cost-usd 0.15 --out council_seed42_live.jsonl
```

Use `--one-hand` for one completed hand and omit both mode flags for a full East game. Every run creates a new JSONL basename exclusively under `jev_agent/runs`. There is no whole-decision time limit; each HTTP request has at most five seconds and zero retries. Live mode requires explicit caps, no higher than 12,000 attempts, 25 million input tokens and $3. The transport reserves estimated tokens before each request, stops on missing usage or error, and reports usage and a list-price cost estimate; actual provider billing is not guaranteed to stay below the reservation. A hand or game can exhaust caps before completion, and failed calls may have unknown usage. A first-hand score is not a final ranking, and one game cannot establish playing strength.
