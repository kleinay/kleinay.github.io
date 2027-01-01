# The Five Percent That Carries the Facts: Retrieval Heads in Long-Context LLMs

*8 min read - 1,990 words*

A 7B-parameter decoder sees a 32K-token document, a question whose answer is a single sentence buried somewhere in the middle, and a single generation position at which it must start producing the answer. It produces the right one. The intuitive model of what just happened — "the model integrated all 32K tokens and surfaced the relevant one" — was always too diffuse to be mechanistically useful, and it turns out to be wrong in a very specific, very operational way. Fewer than five percent of the model's attention heads did the actual lifting, and their role is narrow enough to name, detect, and selectively break.

This is the retrieval-heads picture developed by Wu, Wang, Xiao, Peng and Fu (ICLR 2025 oral). It is a clean mechanistic claim about a very practical capability, which means both its setup and its limits are worth stating carefully before reaching for the downstream methods that now depend on it.

## Why this matters now

Two classes of engineering decision hang on where factual recall lives inside an LLM. The first is architectural: KV-cache compression, sliding-window sparse attention, token eviction, and state-space hybrids are almost always judged on language-modelling loss, which they preserve — yet they degrade long-context factual recall out of proportion, because they evict exactly the attention those few heads need. The second is methodological: a flurry of training-free long-context methods published in 2025 — ATTRIEVAL, MuDAF, Sentinel — use the retrieval-head identification procedure itself as a pre-processing step. If the identification is fragile, the methods layered on top inherit that fragility.

## The object being studied

Fix a transformer with $L$ layers and $H$ heads per layer. For an input of $n$ tokens, let $A^{(\ell, h)} \in \mathbb{R}^{m \times n}$ be the attention matrix of head $h$ in layer $\ell$ over a generation window of $m$ tokens, so that $A^{(\ell, h)}_{t, i}$ is how much attention the $t$-th generated token pays to source token $i$.

Take a needle-in-a-haystack instance: a long context $X$ containing a contiguous needle $N \subset \{1, \dots, n\}$ (a sentence planted inside filler), a question whose ground-truth answer is the needle text, and the model's generated answer $Y$. Restrict $Y$ to the subsequence of generated tokens that verbatim copy from $N$. For each head, define

$$\mathrm{score}(\ell, h) \;=\; \frac{1}{|Y|} \sum_{t \in Y} \mathbb{1}\bigl[\arg\max_{i} A^{(\ell, h)}_{t, i} \in N\bigr].$$

This is the fraction of copy-tokens at which head $(\ell, h)$ places its argmax attention weight inside the needle. Average over a few hundred haystacks with varied filler and needle positions, and call any head with average score above $0.1$ a retrieval head.

Three findings follow.

**Sparsity.** Across Llama-2, Llama-3, Mistral, Yi, and Qwen long-context variants, fewer than 5% of heads cross the threshold. The score distribution is bimodal: most heads are essentially at zero; a thin tail sits comfortably above $0.1$.

**Universality.** The identified set is stable across prompts, needle positions, and input lengths, and the intersection across model families is non-trivial — roughly the upper-middle layer ranges carry the capability.

**Intrinsicness.** The heads are already present in the short-context base model. Continued pretraining to extend the context window to 32K or 128K keeps the same heads in the same role; it does not train fresh retrieval heads. This is the single most consequential observation in the paper, because it implies that long-context fine-tuning, to first order, is a matter of making existing retrieval heads usable at longer distances, not of building a new capability.

The causal test is a masking ablation. Replace the output of the top-$k$ retrieval heads with zeros (or with a random sample from their activations on unrelated inputs) and re-run. Needle-in-a-haystack accuracy drops toward chance. Ablate $k$ random non-retrieval heads of the same total capacity and accuracy is essentially unchanged. The telling observation is not that accuracy falls — many ablations fall — but that under retrieval-head ablation the model still writes fluent text. It just writes the wrong answer: a grammatical, topical, hallucinated completion. Fluency and factuality are dissociable at the head level, and the head level is narrower than one might expect.

## What this explains, beyond needle-in-a-haystack

Two downstream claims flow from the same object.

**Chain-of-thought reasoning.** Multi-hop questions over documents with intermediate entities (MuSiQue-style) degrade under retrieval-head ablation even when candidate "reasoning" heads are untouched. The retrieval heads are not doing the reasoning; they are feeding intermediate facts into whichever circuit does. Starve them and the downstream reasoning pipeline runs on an empty scratchpad.

**Why some KV-compression methods lose factuality.** Methods like H2O evict "unimportant" tokens from the cache using heuristics built from attention scores averaged over all heads. But the retrieval heads need *their* specific source token — the needle — in cache, and averaged scores drown out their signal. The same compression that preserves perplexity destroys recall, and the gap is quantifiable: perplexity moves by a fraction of a point while accuracy on retrieval-sensitive subsets collapses. Retrieval-head-aware caching — keep the needle alive according to the heads that actually look at it — closes much of the gap for a modest bookkeeping overhead.

This is also where the follow-up engineering enters. ATTRIEVAL (Zhang, Srinivasa, Liu and Shang, 2025) uses attention weights from the model's own generated chain-of-thought — not from the answer tokens — to score source tokens, aggregate across heads that behave like retrieval heads, and splice the top-ranked source back into the prompt before the final answer. Training-free, model-internal, and self-evidently parasitic on the retrieval-head story: on 32K-context deduction benchmarks the authors report $+47\%$ accuracy over vanilla prompting and $+11\%$ on MuSiQue. The gain is largest when the task requires using an implicit intermediate fact that the model "noticed" (attended to) during reasoning but did not surface in the answer.

## A concrete anchor: score the heads yourself

The computation is shorter than the discussion. For a Hugging Face model that exposes attentions, identifying retrieval-head candidates on one haystack is essentially:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "meta-llama/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
m   = AutoModelForCausalLM.from_pretrained(
    name, torch_dtype=torch.bfloat16, device_map="auto",
    attn_implementation="eager",       # required to get attention tensors back
)

def needle_span(ids, needle_ids):
    s, nd = ids[0].tolist(), needle_ids[0].tolist()
    for i in range(len(s) - len(nd) + 1):
        if s[i:i + len(nd)] == nd:
            return set(range(i, i + len(nd)))
    return set()

needle = "The treasure is hidden under the third willow east of the creek."
prompt = filler_before + " " + needle + " " + filler_after + "\n\nQ: Where is the treasure?\nA:"
ids       = tok(prompt, return_tensors="pt").to(m.device).input_ids
needle_id = tok(needle, return_tensors="pt", add_special_tokens=False).input_ids
N = needle_span(ids, needle_id.to(ids.device))

out = m.generate(
    ids, max_new_tokens=40, do_sample=False,
    output_attentions=True, return_dict_in_generate=True,
)

L, H = m.config.num_hidden_layers, m.config.num_attention_heads
score = torch.zeros(L, H); copy_count = 0
gen = out.sequences[0, ids.shape[1]:]
needle_ids_set = set(needle_id[0].tolist())

for t, step in enumerate(out.attentions):      # step[l]: (1, H, 1, src_len)
    if gen[t].item() not in needle_ids_set:
        continue                               # only verbatim-copy tokens count
    copy_count += 1
    for l, A in enumerate(step):
        argmax = A[0, :, 0, :].argmax(dim=-1)  # (H,)
        hits = torch.tensor([i.item() in N for i in argmax], dtype=torch.float32)
        score[l] += hits

score = score / max(copy_count, 1)
retrieval_heads = (score > 0.1).nonzero(as_tuple=False)
```

Run this across a few hundred haystacks with varied needle positions and filler sources (PG-19, C4, the model's own pretraining mix if you have it) and the identified set stabilises. Two traps are worth knowing. First, `attn_implementation="eager"` is required, because the fused FlashAttention kernels do not return attention weights. Second, restricting to tokens that verbatim copy from the needle matters: including paraphrased or continuation tokens conflates retrieval with in-context lexical matching and inflates the count of non-retrieval heads.

## What to do differently

**For inference optimisation.** If KV compression or sparse attention is on the table, do not judge it on perplexity. Judge it on a partitioned benchmark — subsets the retrieval heads need versus subsets they do not. The heads are a discrete resource: keep their cache whole or pay in factuality. Retrieval-head-aware policies are worth the small bookkeeping cost.

**For long-context finetuning.** If you are extending a context window from 4K to 64K, the evaluation that catches whether you broke the existing retrieval heads is not perplexity on long documents; it is needle-recall accuracy at positions those heads already handled at 4K. A retrieval-head accuracy curve over position makes a good standing diagnostic.

**For mechanistic interpretability on chat models.** The retrieval-head identification procedure depends on having verbatim copy tokens in the output. Instruct-tuned models paraphrase. The score needs a soft version — e.g. replacing the copy-only indicator with a weighted average of the rank the head assigns to needle tokens — and it needs calibration against the strict version on base models. Do not assume the strict-score retrieval-head set transfers unchanged to the chat variant; verify.

## Limits and open questions

The characterisation is specific to a task template: a needle copied into a long context, with a question whose answer copies back out. It identifies heads that do this operation. Whether the same heads carry retrieval for tasks where the needle must be transformed rather than copied — translating the needle, doing arithmetic on retrieved numbers, synthesising across two needles — is an empirical question whose current answers are mixed. Some of the work spills onto reasoning heads and the handoff between "retrieved" and "used" is not cleanly mapped.

A second limit concerns direction of causation in masking experiments. Masking a head zeroes its output at inference; it does not remove the head during training. The ablation shows the head is necessary at inference in the configuration tested, not that it is the only possible locus of the capability. Targeted fine-tuning after masking can move the role into other heads, which has been reported anecdotally but not characterised at scale. MuDAF (Liu et al., 2025) pushes in the opposite direction with contrastive training that concentrates the retrieval signal on the query-relevant document; the fact that such training works at all is consistent with the role being partially portable.

A third: the "intrinsic" claim holds across the autoregressive Transformer families tested. Models trained with different objectives or architectures — state-space hybrids, diffusion language models — show weaker retrieval-head signatures on the strict score. Whether the circuit is an artefact of next-token prediction pressure specifically or of autoregressive training in general is not yet cleanly answered.

Finally, an open methodological question for interpretability more broadly: how does retrieval-head detection integrate with SAE-style feature interpretation? A retrieval head is a head; its "feature" is the direction in residual-stream space that its output writes. Whether that direction corresponds to a clean SAE feature, to a superposition of features, or to something better described as a pointer operation rather than a feature at all is open. The answer probably shapes what SAE-based long-context attribution should look like.

## Further reading

- **Retrieval Head Mechanistically Explains Long-Context Factuality** — Wu, Wang, Xiao, Peng & Fu, ICLR 2025 (oral). <https://arxiv.org/abs/2404.15574>. The primary source: definition of the retrieval score, the five-percent sparsity finding, universality across five model families, and the masking experiments that dissociate fluency from factuality.
- **Attention Reveals More Than Tokens: Training-Free Long-Context Reasoning with Attention-guided Retrieval** — Zhang, Srinivasa, Liu & Shang, 2025. <https://arxiv.org/abs/2503.09819>. ATTRIEVAL. The clearest demonstration that attention aggregated from the model's chain-of-thought — not its final answer — is the useful retrieval signal; introduces a deduction benchmark where the gain is largest.
- **MuDAF: Long-Context Multi-Document Attention Focusing through Contrastive Learning on Attention Heads** — Liu, Wu, Yang, Ding, Liang, Gong & Zhang, 2025. <https://arxiv.org/abs/2502.13963>. A training-time counterpart: contrastively pushes retrieval-head-like heads to attend to the query-relevant document in multi-doc QA. Useful for seeing how the intrinsic mechanism responds to mild finetuning pressure.
- **Sentinel: Decoding Context Utilization via Attention Probing for Efficient LLM Context Compression** — Zhang, Li, Huang, Cheng, Guo, Zhu, Wang, Wang & Xiao, 2025. <https://arxiv.org/abs/2505.23277>. Extends the attention-probing idea to a lightweight compression policy using a small proxy model. A good concrete example of "which heads care about which tokens" used as a compression primitive.

--- WAB-STATE ---
covered: retrieval-heads-long-context-attention-mechanistic
area: NLP / LLM frontiers
mode: frontier
next-candidates:
  - Inverse Hessian attribution beyond EK-FAC: what TRAK and datamodels reveal about where influence methods disagree
  - Grokking after the phase transition: weight-norm dynamics and the 2025 delayed-generalisation measurements
  - Mutual-information critiques of probing: why probe accuracy and representation content come apart
