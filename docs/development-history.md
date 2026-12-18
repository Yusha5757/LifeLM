# Development history and recovery

The v0.1 and v0.2 Git repositories share ancestry. Seven v0.1 commits and two additional v0.2 commits trace the progression from tokenizer and corpus preparation to PyTorch character modeling and then single-head BPE attention. The Playground development repository has twelve commits in a separate line.

The three public archival branches retain the original development order, messages, author names and safe implementation changes through a sanitized replay. The replay removes private corpus data, generated examples, model binaries, internal plans and other materials outside the release source inventory. A sanitized root also changes every descendant commit ID. Original branch and tag objects were backed up privately. Original author email addresses were replaced with non-contact addresses.

| Archival reference | Scope |
| --- | --- |
| `archive/v0.1`, `v0.1-sanitized` | Statistical models, classifier, NumPy attention and evaluation |
| `archive/v0.2-development` | Shared v0.1 history plus the committed character and single-head models |
| `archive/v0.2-staged-week3` | Seventeen source files recovered from the original Git index |
| `archive/v0.2-week3-working` | Later changes to the Week 3 Transformer recovered from the working tree |
| `archive/playground-development` | Twelve historical browser and server development commits |

The Week 3 recovery commits use their actual creation date. The original v0.1 working tree showed whole-file line-ending changes in the educational Python source. The surviving v0.2 staged and working snapshots carry the material differences. Source from the final engineering repair lives outside the historical paths on `main`.

See the [learning journey](learning-journey.md) for the implementation at each stage.

## Source available without switching branches

The [exact staged decoder](../legacy/education/snapshots/week3-staged-transformer.py), its [later working revision](../legacy/education/lifelm_v02_week_3/transformer.py) and the [verified release model](../lifelm_v02_week_3/transformer.py) are available side by side. The original [NumPy attention notes](../legacy/education/src/attention-math.md) and the surviving [early supervised training loop](../legacy/education/lifelm_v02_week_3/train_sft.py) link the educational code to later model development.

The [training and research inventory](../legacy/campaigns/) now spans pretraining recovery, FCL-01 through FCL-04 R5, historical loss diagnostics, generation and query studies, and the supplementary evaluation implementation. Identical content and equivalent Python syntax were checked before selecting snapshots. Intermediate packed copies, generated outputs, private data and uncertain redistribution candidates remain in the historical source directories. The archive records code provenance and the available investigation methods. Full training environments and raw research inputs remain outside the public release.
