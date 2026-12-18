# Evaluation methodology

Use the [published report and supplement](https://doi.org/10.5281/zenodo.25364437) for final protocols, design changes and coverage. The [research dashboard](https://lifelm.vercel.app/research) shows a selection of those public aggregates.

## Campaign separation

The original and supplementary experimental campaigns had different coverage and run conditions. The supplement reconciles counts, including pilots, to saved metadata and records failed and incomplete jobs. Published headline counts are descriptive. Multiple jobs and observations can share prompts, model checkpoints, seeds and derived comparisons.

## Metrics and checkpoints

- **Multiple-choice accuracy** reports the fraction of matched items where scoring ranks the correct candidate first. Read each benchmark's scoring definition in the report.
- **Bits per byte** converts summed negative log-likelihood from nats to bits and divides by the number of bytes in the evaluated text.
- **NLL** uses either the sum over a target sequence or the mean per target token. Intervention units are identified in the saved tables.
- **Free-generation outcomes** distinguish strict exact match and answer-line exact match from teacher-forced candidate scoring and deterministic tool output.

The [matched benchmark table](../../research/data/S1_matched_benchmarks_all_checkpoints.csv) records the denominators for the 17 checkpoint comparisons. HellaSwag was unavailable in both campaigns because of a duplicate identifier. Consult the supplement for coverage changes across benchmark families.

## Interventions and context

The [checkpoint runner and intervention code](../../legacy/campaigns/campaign/) and [supplementary evaluation source](../../legacy/campaigns/supplementary/) preserve head zero and mean ablation, component and pair interventions, clean-to-corrupt patching, and the generation and scoring logic. In a separately recorded context study, 864 decoded cases produced zero strict-exact and zero answer-line-exact answers. The architecture's native window is 2,048 tokens.

See [the public evaluation guide](../../docs/evaluation.md) to validate saved aggregates. This process confirms the published table relationships and counts. Raw campaign replay requires the frozen eligible inputs and checkpoint artifacts used in the original study.
