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
