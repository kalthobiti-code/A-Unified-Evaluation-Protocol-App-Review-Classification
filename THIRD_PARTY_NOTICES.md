# Third-Party Materials

This replication package includes materials originating from previously published research. These materials remain subject to their original ownership and licensing terms.

## Benchmark datasets

The F-Droid, CLAP, and Pan datasets were obtained from the corresponding benchmark-study materials and are included to support reproduction of the experiments. Their original publications should be cited when the datasets are reused.

The package includes the dataset files used by the experimental code, but does not redistribute copies of the benchmark papers themselves.

## Meta-Llama-3-8B-Instruct

The Meta-Llama-3-8B-Instruct model weights are not included in this package. The weights are obtained from HuggingFace at runtime using the `HF_TOKEN` credential. Meta's Llama 3 Community License applies to any redistribution, fine-tuning, or downstream use of these weights.

## Computer Science Word2Vec resource

`04_PEFT/keyword_sets/Computer_Science_D_2.bin` is an external Computer Science Word2Vec resource obtained from research materials associated with:

W. Alhoshan, A. Ferrari, and L. Zhao, "Zero-shot learning for requirements classification: An exploratory study," *Information and Software Technology*, vol. 159, 107202, 2023. https://doi.org/10.1016/j.infsof.2023.107202

That article describes word-embedding-generated terms learned from Wikipedia pages belonging to the Computer Science portal. The present study reuses the general keyword-extraction idea for a different purpose: the extracted words act as fixed external signals for keyword-activated global attention in Compound Sparse Attention.

### Original model source and license

The original source of `Computer_Science_D_2.bin` is the **Domain-specific-ambiguity** project maintained by isti-fmt-nemis:

- Model: https://github.com/isti-fmt-nemis/Domain-specific-ambiguity/blob/master/NLP-DomainComparison/MODELS/Computer_Science_D_2.bin
- Source repository: https://github.com/isti-fmt-nemis/Domain-specific-ambiguity
- Original license: https://github.com/isti-fmt-nemis/Domain-specific-ambiguity/blob/master/LICENSE.txt
- License: **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)**, https://creativecommons.org/licenses/by-sa/3.0/

The ZSL4REQ experiment notebook links to this source for word-embedding models. Alhoshan et al. (2023) is cited for the keyword-extraction methodology; the original model resource is attributed separately to the Domain-specific-ambiguity project and its contributors. The source README identifies the following related publications:

- A. Ferrari, A. Esuli, and S. Gnesi, "Identification of cross-domain ambiguity with language models," in Proc. 5th Int. Workshop Artificial Intelligence for Requirements Engineering (AIRE), 2018, pp. 31–38.
- A. Ferrari, B. Donati, and S. Gnesi, "Detecting domain-specific ambiguities: an NLP approach based on Wikipedia crawling and word embeddings," in Proc. IEEE 25th Int. Requirements Engineering Conf. Workshops (REW), 2017, pp. 393–399.

The model resource retains its original CC BY-SA 3.0 terms; it is not covered by this package's MIT license. Copies must retain applicable attribution and license notices. Any distributed adaptations of the resource must comply with the license's ShareAlike requirements and identify changes. The article's CC BY 4.0 license and the ZSL4REQ repository's MIT license are distinct from the original model resource's license.

## GPT-4o (OpenAI API)

GPT-4o is a proprietary model accessed via the OpenAI API. It is not redistributed in any form. Users must obtain their own `OPENAI_API_KEY`. Because a dated snapshot was not pinned, exact numerical reproduction of GPT-4o results long-term cannot be guaranteed due to potential provider-side model updates.

## Repository content

No entry in this repository should be interpreted as relicensing third-party datasets, models, or external resources. Their original terms take precedence.
