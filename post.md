# The Mediator Carries the Effect: Causal Mediation Inside the Transformer

*9 min read - 2,135 words*

Mechanistic interpretability has settled on an everyday workflow. You run the model on a "clean" prompt, run it again on a "corrupted" one that differs in exactly the quantity you care about, and splice an internal activation from one run into the other. The output moves, or it does not, and that move is reported as the component's contribution. Papers on indirect-object identification, gender bias, retrieval heads and sparse-autoencoder features all do some version of this. The ritual has a name borrowed from mid-twentieth-century epidemiology: it is causal mediation analysis. The borrowing is not decorative. What activation patching estimates has a precise definition, with precise identification assumptions, and the recent methodological fights about it — which direction to patch in, which metric to average, why backup heads vanish — are fights that mediation theorists would recognise.

This post walks through the mapping. It assumes a reader who has seen Pearl's notation once but does not keep the chart on the desk.

## Why this matters now

The 2026 interpretability literature spends a surprising amount of energy on what sound like methodological footnotes: Gaussian noise versus symmetric token replacement, logit difference versus probability versus KL, residual-stream patching versus per-head patching. Underneath those choices is an unstated ambition — to identify a single causal estimand that cleanly attributes a model's behaviour to one component. Vaidyanathan et al.'s "Curse of Multiple Mediators" (2026, arXiv:2606.27510) makes the sharper claim: when more than one component carries the effect, the standard patching number is not only noisy but biased toward a quantity that *includes* a between-component interaction term. The recommended fix depends on which estimand you meant to compute. Writing the estimand down is cheap and clarifies the fights.

## What a natural effect is

Fix two inputs $x$ (clean) and $x'$ (corrupted). Let $M$ be a putative mediator: a scalar or vector-valued function of the internal state at some location in the network — a single neuron, an attention head's output, a slice of the residual stream, a projection onto an SAE direction. Let $Y$ be a scalar readout — the logit on a target token, the log-probability, a KL divergence. In potential-outcome notation, write $M(x)$ for the value $M$ takes when the input is $x$, and $Y(x, m)$ for the readout when the input is $x$ *except that we set the mediator to the value $m$*. The ordinary clean behaviour is then $Y(x) \equiv Y(x, M(x))$.

Pearl (2001) defines three quantities. The **total effect** is
$$\mathrm{TE}(x', x) = Y(x) - Y(x').$$
The **natural direct effect** is
$$\mathrm{NDE}(x', x) = Y(x, M(x')) - Y(x'),$$
the readout under clean input while the mediator is held to the value it would have had under the corrupted input — "what remains of the clean behaviour if $M$ is the only thing that stays corrupted". The **natural indirect effect** is its mirror,
$$\mathrm{NIE}(x', x) = Y(x', M(x)) - Y(x'),$$
the corrupted input with the mediator carried over from clean — "what you get if $M$ is the only thing you fix". Under the sequential-ignorability assumption we will return to, Pearl's identity is
$$\mathrm{TE}(x', x) = \mathrm{NDE}(x', x) + \mathrm{NIE}(x, x').$$
The asymmetric subscript on the NIE is not a typo. The decomposition is additive exactly once, running in one direction; the symmetric sum $\mathrm{NDE}(x', x) + \mathrm{NIE}(x', x)$ generally does not equal the TE in nonlinear models. The gap is where the interaction between $M$ and the rest of the network lives.

## What activation patching estimates

The two standard patching protocols map onto these effects directly. **Noising** (clean to corrupted): run the model on the clean input $x$, overwrite $M$ with its corrupted value $M(x')$, continue forward, read $Y$. The computed quantity is $Y(x, M(x'))$, and the contrast against the clean baseline is the NDE: a measure of how much the behaviour *survives* breaking $M$. **Denoising** (corrupted to clean): run on $x'$, overwrite $M$ with $M(x)$, continue forward, read $Y$. The contrast against the corrupted baseline is $Y(x', M(x)) - Y(x')$, the NIE: a measure of how much behaviour $M$ *can rescue*. These are different estimands. Heimersheim and Nanda (arXiv:2404.15255) spell out the distinction as necessity versus sufficiency, and recommend denoising for first-pass circuit discovery because the NIE is the fraction of the effect carried by $M$ in isolation, rather than the fraction left over when $M$ is removed.

Vig et al.'s 2020 paper, the work that imported the vocabulary into NLP, is a canonical worked example. Their $x$ was a "set-gender" prompt like "The nurse said that he…", $x'$ was a gender-neutral version, and $Y$ was the odds ratio on a gendered continuation. Mediators were single neurons and attention heads. They reported that the TE on GPT-2 could be approximated by the sum of NDE and NIE at a small cluster of heads — a handful out of 144 — and that the heads with large NIE were few, synergistic, and layer-specific. The success of the decomposition was the finding: the model's bias factored through a handful of mediators.

## When the decomposition fails

Activation patching inherits Pearl's identification conditions. The standard condition — sometimes called sequential ignorability — is that, after conditioning on observed covariates, no unmeasured variable both affects $M$ and affects $Y$. In a transformer, the "covariates" include every upstream activation; the assumption that no unmeasured thing influences both $M$ and the output is substantive, because the residual stream is the unmeasured thing. In practice the failure shows up two ways.

The first is **multiple mediators**. Decompose the network's components as $M_1, \ldots, M_k$ along some grouping (heads, layers, residual directions). Vaidyanathan et al. (2026) show that single-component patching estimates
$$\widehat{\mathrm{NIE}}_i \;=\; \underbrace{\text{component-specific effect}}_{\text{what you wanted}} \;+\; \underbrace{\text{interaction with } M_{-i}}_{\text{the curse}}.$$
The interaction term scales with the distance between clean and corrupted activations and is negligible only in the locally affine regime. On the GPT-2 indirect-object-identification circuit (Wang et al. 2023, arXiv:2211.00593) they report that backup heads — components whose causal role is conditional on the state of other components — are either invisible or artificially inflated under naive patching. The patching number does not lie; it is just answering a question that mixes two things the reader wants kept apart.

The second is **self-repair**. McGrath et al. (2023, arXiv:2307.15771) describe the "hydra effect": ablating an attention layer causes a later layer to compensate. Under the mediation model this is a violation of the no-interference assumption between mediator and non-mediator state: breaking $M_i$ changes $M_{j\neq i}$'s realised value through a residual-stream pathway you did not instrument. Single-head patching therefore under-ranks heads whose role is normally shared with a backup. The fix is **path patching** or distributed interventions (Geiger et al., arXiv:2301.04709), which constrain the downstream components to their un-patched values and, in Pearl's language, estimate a *path-specific effect* rather than an all-paths NIE.

## A worked check

Consider a two-neuron scalar network $Y = u + v + \alpha\, u\, v$, with $u = \phi(x)$, $v = \psi(x)$ and a scalar input $x \in \{0,1\}$. Choose $\phi(0)=\psi(0)=0$ and $\phi(1)=\psi(1)=1$. The total effect is $\mathrm{TE}(0,1) = 2 + \alpha$. Patching only $u$ from the $x=1$ run into a run on $x=0$ gives $Y(0, u{=}1) = 1 + 0 + \alpha \cdot 1 \cdot 0 = 1$, so $\widehat{\mathrm{NIE}}_u = 1$. Patching only $v$ gives the same. Their sum is $2$, missing the $\alpha$. The joint intervention $Y(0, u{=}1, v{=}1) = 2 + \alpha$ recovers the TE and exposes the gap. The interaction lives in the product $uv$; no single-mediator patch can see it.

```python
def readout(x, patch=None, alpha=0.5):
    u, v = float(x), float(x)
    if patch:
        u, v = patch.get("u", u), patch.get("v", v)
    return u + v + alpha * u * v

TE    = readout(1) - readout(0)                          # 2.5
NIE_u = readout(0, patch={"u": 1}) - readout(0)          # 1.0
NIE_v = readout(0, patch={"v": 1}) - readout(0)          # 1.0
NIE_j = readout(0, patch={"u": 1, "v": 1}) - readout(0)  # 2.5
print(TE, NIE_u + NIE_v, NIE_j)
```

This is the arithmetic the multiple-mediators result formalises in full networks. A transformer's $\alpha u v$ is, roughly, a composition between a head that writes to a subspace and a downstream MLP that reads from it; the interaction is small when that subspace is unused anywhere else, and conspicuous when it is not.

## What this implies in practice

Four things change once the estimand is written down before the patch is run.

First, direction matters. Denoising (NIE) and noising (NDE) are not two views of one thing; they are two quantities, and asking which is bigger is the first reality check a reported patching number should survive. A head with a large NDE and a small NIE is necessary but not sufficient; the reverse means sufficient but not necessary; both small means the head is a bystander; both large means it is the mediator the write-up is probably describing.

Second, single-component patching is a per-component statement only in the locally affine regime. Outside it, add joint patching and path patching to the sweep. The additional cost is linear in the number of candidate pairs, which is cheap compared to the cost of being wrong about a circuit.

Third, the choice of $M$ is a modelling commitment with its own trade-offs. Mueller et al.'s 2026 survey "The Quest for the Right Mediator" (Computational Linguistics 52(1); arXiv:2408.01416) organises the taxonomy: neurons are cheap but noisy, attention heads are interpretable but entangled, residual-stream slices are high-level but conflate, SAE features promise sparsity but introduce dictionary bias. Each has its own identification cost.

Fourth, the Zhang–Nanda methodological audit (ICLR 2024, arXiv:2309.16042) is best read as a mediation audit. Gaussian-noise corruption violates the "clean and corrupted differ in a well-defined covariate" premise because it pushes the model off-distribution, so the estimand being identified is not the one named in the write-up. Symmetric token replacement keeps the input on the data manifold and preserves the mediation interpretation.

## Limits and open questions

Several things remain contested. Sequential ignorability inside a transformer is almost never literally true: the residual stream carries unmeasured mediators, and layer-norms and MLPs interact with every intervention. Whether the violation is small enough for a given estimand depends on the circuit's locality, and we do not yet have a theory that says when. Path-specific effects require stronger identification than natural effects, and the standard nonparametric approaches assume no "recanting witness" — a mediator through which both direct and indirect paths pass — which is exactly the thing the residual stream enables. The field also lacks a clean theory of what a sparse-autoencoder feature *is* as a mediator: a subspace projection is not idempotent across prompts, so $M(x)$ is not a well-defined quantity in Pearl's sense without additional constraints.

None of this tells you what to do with your patching number. It tells you what the number is. That is a smaller claim than "we identified the circuit", and a smaller claim than most write-ups make, but it is a claim you can check.

## Further reading

- **Direct and Indirect Effects** — Pearl, UAI 2001. <https://ftp.cs.ucla.edu/pub/stat_ser/r389-reprint.pdf>. The paper that defined the natural-effect decomposition; the operational statement is in the mediation-formula section of the UCLA reprint.
- **Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias** — Vig, Gehrmann, Belinkov, Qian, Nevo, Sakenis, Huang, Singer, Shieber, NeurIPS 2020 / arXiv 2020. <https://arxiv.org/abs/2004.12265>. First import of Pearl's framework into NLP interpretability; the clearest tutorial example of how TE, NDE and NIE are instantiated for language models.
- **Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small** — Wang, Variengien, Conmy, Shlegeris, Steinhardt, ICLR 2023. <https://arxiv.org/abs/2211.00593>. The IOI circuit on which most 2024–2026 methodological results are reproduced; reads like a case study in mediator choice.
- **Towards Best Practices of Activation Patching in Language Models: Metrics and Methods** — Zhang, Nanda, ICLR 2024. <https://arxiv.org/abs/2309.16042>. Systematic ablation of methodological choices; read the corruption-type and metric sections alongside Pearl's identification conditions.
- **How to Use and Interpret Activation Patching** — Heimersheim, Nanda, 2024. <https://arxiv.org/abs/2404.15255>. The practitioner's companion; the necessity–sufficiency framing maps cleanly to NDE–NIE.
- **The Hydra Effect: Emergent Self-Repair in Language Model Computations** — McGrath, Rahtz, Kramár, Mikulik, Legg, 2023. <https://arxiv.org/abs/2307.15771>. The clearest empirical demonstration of between-mediator interaction and why single-component patching under-ranks backup components.
- **Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability** — Geiger et al., JMLR 2025. <https://arxiv.org/abs/2301.04709>. Interchange interventions and distributed alignment search; the formal generalisation of patching to subspaces.
- **The Quest for the Right Mediator: A History, Survey, and Theoretical Grounding of Causal Interpretability** — Mueller et al., Computational Linguistics 52(1), 2026. <https://arxiv.org/abs/2408.01416>. Taxonomy of mediator types and their identification trade-offs; the natural starting point before choosing $M$.
- **The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching** — Vaidyanathan et al., NeurIPS 2026. <https://arxiv.org/abs/2606.27510>. The 2026 derivation of the decomposition bias, with the IOI-circuit audit.

--- WAB-STATE ---
covered: causal-mediation-for-mechanistic-interpretability
area: Interpretability & mechanistic interpretability
mode: foundation
next-candidates:
  - Nyström approximation versus random Fourier features: when the spectrum pays the bill
  - Distributed alignment search and the identifiability of a subspace as a mediator
  - Path-specific effects and the recanting-witness problem in transformers
