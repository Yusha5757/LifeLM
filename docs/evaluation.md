# Evaluation

Run the [published aggregate validation](../research/scripts/check_aggregates.py) from any working directory after installing the research requirements.

```bash
python -m pip install -r research/requirements.txt
python research/scripts/check_aggregates.py
```

The validator checks matched checkpoint and benchmark coverage, head-intervention design, context contrasts and the recorded decoding denominator. The [research tables](../research/data/) keep candidate likelihood and generation outcomes separately. The public report lists experiment design, corrections and scope. Samples from the original private training corpus and frozen per-example evidence require separate privacy and redistribution review.

The [legacy inference harness](../lifelm_v02_week_3/inference/) and [Playground tests](../playground/server/tests/) provide additional engineering-level regression coverage.

The recovered [supplementary evaluation implementation](../legacy/campaigns/supplementary/) includes design, scoring, interventions, worker scheduling and aggregation. Its historical run used prepared inputs and frozen checkpoint identities. The [original intervention code](../legacy/campaigns/campaign/) and the [published aggregate validator](../research/scripts/check_aggregates.py) support different levels of reproduction.
