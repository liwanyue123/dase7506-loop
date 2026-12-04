# Assistance and reused material

This is an individual DASE7506 project by Wanyue Li, student ID 3030111401.

Cursor, using a Grok model, and a separate GPT session helped write the training code, choose follow-up runs, check the logs, and draft the report. The runs themselves were trained on the local machine. The report states the claims that those logs support, including the comparisons that do not improve.

The transformer block follows the usual pre-norm design. The loop notation follows Saunshi et al., arXiv:2502.17416. WikiText-2 and the BPE-2048 tokenizer come from the course MP1 release. The WikiText-2 test split was not used for training, selection, or the numbers in the report. The Qwen control starts from the public model `Qwen/Qwen2.5-0.5B` at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Its weights are not redistributed here.

No external agent is required to rerun the code in this repository.
