# Research

**Yusha Ali (2026). Causal Interventions and Behavior in LifeLM, a 99.6 Million Parameter Language Model.** Independent technical research report. [Version 1.0](https://doi.org/10.5281/zenodo.25364437) · [Concept DOI](https://doi.org/10.5281/zenodo.25364436)

The original and supplementary evaluation campaigns compared 17 historical checkpoints, tested mechanisms under interventions, and examined model sensitivity to provided context. Papers, figures, manuscript sources, validation scripts and six independently extractable support archives are available via Zenodo.

| Evidence | Scope |
| --- | --- |
| Matched benchmarks | 187 rows across 11 benchmarks and 17 checkpoints. Checkpoint ranks vary with task. |
| Attention heads | 640 aggregate rows in the supplementary head table covering 61,440 cases. Directions and significance vary across interventions and tasks. |
| Context | 72 clean cells reported positive mean candidate margins. The separately recorded subset of 864 decodes yielded zero strict or answer-line exact matches. |
| Assisted inference | Deterministic tools and constrained scoring are recorded separately from native generation in [Table S6](../research/data/S6_assisted_results_copy.json). |
| Historical loss | Approximately 74% of one observed combined-loss improvement came from EOS. See [Table S15](../research/data/S15_historical_training_loss_audit.json) for the run scope and method. |

Intervention findings concern the tested model, prompts and interventions. Candidate likelihood measures teacher-forced preferences among alternatives. The small model's free-form generations remain unreliable. The [validation guide](evaluation.md) repeats aggregate checks from the published records.

[Paper PDF](https://zenodo.org/records/25364437/files/LifeLM_Yusha_Ali_Paper.pdf?download=1) · [Supplement PDF](https://zenodo.org/records/25364437/files/LifeLM_Yusha_Ali_Supplement.pdf?download=1) · [Figures](../research/figures/) · [Supplementary evaluation implementation](../legacy/campaigns/supplementary/)
