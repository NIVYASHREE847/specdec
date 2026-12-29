# specdec draft heads

Trained EAGLE-style draft heads (FP16) for the code in this repository. They hold only our own head
weights, not the Qwen model. Files are split because of GitHub's size limit:

    cat head_1.5b.pt.part* > head_1.5b.pt && sha256sum -c --ignore-missing SHA256SUMS

* `head_1.5b.pt`: target Qwen/Qwen2.5-1.5B-Instruct, step 10976
* `head_3b.pt` (added when present): target Qwen/Qwen2.5-3B-Instruct, step 7399. Qwen2.5-3B itself has a
  research licence; check it before any commercial use.

Training text: HuggingFaceH4/ultrachat_200k.
