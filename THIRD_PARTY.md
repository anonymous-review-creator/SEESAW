# Third-party data and models

| Resource | Used in | Licence | Source |
|---|---|---|---|
| WinoBias | `data/winobias`, `data/steering`, `data/layer_probe` | MIT, Copyright (c) 2020 Natural Language Processing @UCLA | https://github.com/uclanlp/corefBias |
| StereoSet | `data/stereoset` | CC BY-SA 4.0 | https://github.com/moinnadeem/StereoSet |
| Llama-3.1-8B-Instruct | not included | Llama 3.1 Community License | https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct |
| Mistral-7B-Instruct-v0.2 | not included | Apache 2.0 | https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2 |

**WinoBias.** `data/winobias/raw` holds unmodified sentence files, except for line
endings. The other files are derived from them. The MIT permission notice is the
same text as in `LICENSE`, under the copyright line above.

**StereoSet.** The files in `data/stereoset` are an adaptation: items were filtered,
deduplicated, split into four pools and converted to JSON lines. They are
distributed under CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/

Both datasets contain stereotypes about people. They are included only to measure
and reduce bias in language models.
