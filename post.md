# When Greedy Earns Its Keep: Submodular Maximisation and the 1 − 1/e Guarantee

*7 min read - 1,801 words*

An MSc student asked to build a coreset for instruction tuning, or to pick diverse in-context examples, or to summarise a document by choosing a handful of sentences, usually reaches for a greedy algorithm. Rank candidates by marginal utility; take the best one; recompute and repeat. The move is reflexive enough that it is rarely justified. It deserves to be.

For a clean subclass of problems the justification is sharp: when the objective is monotone and submodular, the greedy algorithm comes within a factor of $1 - 1/e \approx 0.632$ of the best possible subset. The guarantee is not asymptotic; it holds for every instance. And no polynomial-time algorithm can do strictly better in general, under standard complexity assumptions. The constant $1 - 1/e$ is the gate every submodular method passes through, and understanding where it comes from — and where it does not apply — explains the engineering choices the modern coreset and summarisation literature settles on by default.

## What submodular means

A set function $f : 2^V \to \mathbb{R}$ is submodular if, for every $A \subseteq B \subseteq V$ and every $v \notin B$,

$$f(A \cup \{v\}) - f(A) \;\ge\; f(B \cup \{v\}) - f(B).$$

This is diminishing returns: adding $v$ to a smaller set helps at least as much as adding it to a larger one. The equivalent symmetric form is $f(A) + f(B) \ge f(A \cup B) + f(A \cap B)$. Write $\Delta_f(v \mid S) := f(S \cup \{v\}) - f(S)$ for the marginal gain. Submodularity is equivalent to $\Delta_f(v \mid A) \ge \Delta_f(v \mid B)$ for $A \subseteq B$.

Say $f$ is monotone if $f(A) \le f(B)$ whenever $A \subseteq B$: adding never hurts. Many objectives in ML are both: entropy of a subset of random variables, coverage of a collection of sets, mutual information of sensor measurements, facility-location objectives, k-medoid-style representativeness, and the representativeness-plus-diversity composites used in summarisation. Many are not: some variance-reduction criteria used in active learning, and any objective with signed contributions that admit a cancelling pair. Checking both conditions before quoting the guarantee is cheap and often skipped.

## The theorem and why it holds

Fix a cardinality budget $k$. Let $S^\star = \arg\max_{|S| \le k} f(S)$ be the best feasible subset and $S_i$ the greedy algorithm's set after $i$ picks. The Nemhauser–Wolsey–Fisher theorem (1978) states

$$f(S_k) \;\ge\; \left(1 - \left(1 - \tfrac{1}{k}\right)^k\right) f(S^\star) \;\ge\; \left(1 - \tfrac{1}{e}\right) f(S^\star).$$

The proof is a one-line induction once the right inequality is in hand. For any $i < k$, submodularity gives

$$f(S^\star) - f(S_i) \;\le\; \sum_{v \in S^\star} \Delta_f(v \mid S_i) \;\le\; k \cdot \Delta_f(v_{i+1} \mid S_i),$$

where $v_{i+1}$ is the greedy pick: it maximises the marginal gain over all candidates, including those in $S^\star$. The first inequality is where the structure does the work. Write $S^\star = \{u_1, \ldots, u_k\}$ and telescope $f(S^\star \cup S_i) - f(S_i)$ as $\sum_{j} \Delta_f(u_j \mid S_i \cup \{u_1, \ldots, u_{j-1}\})$. Submodularity replaces each term by $\Delta_f(u_j \mid S_i)$, and monotonicity gives $f(S^\star) \le f(S^\star \cup S_i)$, so the sum of current-state marginals over $S^\star$ upper-bounds the gap to the optimum. Rearranging,

$$f(S^\star) - f(S_{i+1}) \;\le\; \left(1 - \tfrac{1}{k}\right)\bigl(f(S^\star) - f(S_i)\bigr).$$

Iterating from $i = 0$ and using $(1 - 1/k)^k < 1/e$ gives the theorem. The argument needs monotonicity (to drop negative marginals), submodularity (to bound the gap by a single current marginal), and the cardinality constraint. With a general matroid constraint the greedy bound degrades to $1/2$, which is itself tight for plain greedy.

Feige (1998) proved the matching hardness: unless $\mathrm{P} = \mathrm{NP}$, no polynomial-time algorithm achieves a $(1 - 1/e + \varepsilon)$ approximation for max $k$-coverage. Max $k$-coverage is an instance of monotone submodular maximisation, so the hardness transfers. The constant $1 - 1/e$ is not a failure of ambition; it is the ceiling for anything tractable in the oracle model.

## A worked instance

Consider max $k$-coverage. The ground set $V$ is a collection of subsets of a universe $U$, and the objective is $f(S) = |\bigcup_{T \in S} T|$: choose $k$ sets to cover as many items as possible. This $f$ is monotone and submodular, and greedy at each step picks the set that adds the most new elements.

```python
import numpy as np

rng = np.random.default_rng(0)
U, m = 2000, 500                                      # 2000 items, 500 candidate sets
inc = (rng.random((m, U)) < 0.03).astype(np.uint8)    # each set covers ~3%

def greedy(k):
    S, covered = [], np.zeros(U, dtype=bool)
    for _ in range(k):
        gains = (inc & ~covered).sum(axis=1)
        gains[S] = -1                                 # don't reselect
        v = int(np.argmax(gains))
        S.append(v)
        covered |= inc[v].astype(bool)
    return S, int(covered.sum())

S, cov = greedy(20)
print(cov, "/", U)                                    # typically ~940/2000
```

An exhaustive search over $\binom{500}{20} \approx 2.4 \times 10^{35}$ subsets is out of reach; the greedy solution is guaranteed to lie within $1 - 1/e$ of whatever that optimum is. Empirically, on generic instances like this, greedy sits well above 90% of the LP upper bound — the worst-case constant is loose for most inputs and tight only on carefully constructed ones (set covers where every element appears in exactly two candidate sets and the optimum is a perfect partition).

## Making it scale

Naive greedy evaluates $f$ on $\Theta(nk)$ candidate sets, each evaluation potentially expensive (a forward pass, a shortest-path computation, a determinant). Two accelerations are standard.

**Lazy greedy** (Minoux, 1978). Submodularity implies marginal gains only decrease as $S$ grows. Maintain a priority queue of stale upper bounds on each candidate's gain. On each round, pop the top, re-evaluate its current gain; if that re-evaluated gain is still at least the second-best stale bound, select it without touching the rest. In practice this skips most of the queue after the first few rounds, often reducing cost by one to two orders of magnitude, and it returns identically the same solution as naive greedy — no approximation loss.

**Stochastic greedy** (Mirzasoleiman et al., 2015). Trade a small approximation slack for linear runtime. At each iteration, sample $s = \lceil (n/k) \ln(1/\varepsilon) \rceil$ elements uniformly at random from the remaining candidates and pick the best in the sample. Total function evaluations: $O(n \log(1/\varepsilon))$ — independent of $k$. The expected approximation is $(1 - 1/e - \varepsilon)$. The intuition is a one-line probability: the chance that $s$ random elements miss every element of $S^\star \setminus S_i$ is at most $(1 - |S^\star \setminus S_i|/|V \setminus S_i|)^s$, which the choice of $s$ drives below $\varepsilon$. The $(1-1/e)$ induction then goes through with an $\varepsilon$-slack per step, summing to the stated bound. Reported experiments across sensor placement, exemplar clustering and recommendation match lazy greedy's utility while scaling to inputs where lazy greedy is no longer viable.

## Where this lives in NLP and ML

Lin and Bilmes (2011) gave a family of monotone submodular objectives of the form

$$f(S) \;=\; \sum_{i \in V} \min\!\bigl(c_i(S),\; \alpha \cdot c_i(V)\bigr) \;+\; \lambda \sum_{\ell = 1}^{K} \sqrt{\sum_{j \in P_\ell \cap S} r_j},$$

mixing a saturated-coverage term (how well $S$ covers the corpus, capped by an $\alpha$-fraction of the whole) with a concave-over-clusters diversity reward (a square-root over cluster-indexed partitions $\{P_\ell\}$). Greedy maximisation of this objective beat prior state of the art on DUC 2004–2007 generic and query-focused summarisation and cast several earlier heuristics as special cases. The design discipline the paper enforces — keep every term monotone submodular so the $1 - 1/e$ guarantee survives their nonnegative sum — is still a template for building composite subset objectives today.

Modern large-model training has revived the same ideas for data selection. INGENIOUS (Renduchintala et al., 2023) picks informative subsets for language-model pre-training by facility-location on gradient features, running greedy over streaming batches and reporting substantial compute savings at marginal accuracy cost. TAGCOS (Zhang et al., 2024) formulates instruction-tuning coreset selection as submodular maximisation over gradient clusters and uses stochastic-greedy at a scale of millions of examples; the submodular framing is what makes a near-optimal coreset computable in a single pass. In-context learning has drawn the same move at inference time: facility-location over sentence embeddings, greedy-ly maximised under a budget of $k$ demonstrations, has become a recurring baseline for example selection and typically outperforms diversity-only or similarity-only heuristics. Which algorithms work at this scale is tethered to which objectives remain monotone and submodular: surrogates that break either condition lose both the theorem and, often, the empirical reliability the theorem promised.

## Limits worth stating

The $1 - 1/e$ story depends on the objective being submodular. Many ML objectives built from neural-model behaviour are only "approximately submodular" — weakly submodular, with a submodularity ratio $\gamma \in (0, 1]$. Greedy's guarantee then degrades to $1 - e^{-\gamma}$, which can be far below 0.632 and offers no reliability when $\gamma$ is small or unknown. The empirical coreset literature often assumes $\gamma$ close to one without measuring it; the estimators that do exist are expensive and brittle.

Non-monotone submodular maximisation is a different regime. Deterministic $1/2$ is the best achievable, local-search and double-greedy routines replace plain greedy, and the $1 - 1/e$ intuition stops carrying over. Matroid and knapsack constraints, routine in applications, also change the guarantee: $1/2$ for a single matroid under plain greedy, $1 - 1/e$ recoverable via the continuous greedy of the multilinear relaxation (Vondrák, 2008), knapsack via a density-greedy variant with a scaling argument. Picking the right algorithm requires an eye on the constraint class; defaulting to plain greedy outside the cardinality case is a common source of silent approximation loss.

## Further reading

- **An analysis of approximations for maximizing submodular set functions — I** — Nemhauser, Wolsey & Fisher, *Mathematical Programming* 14, 1978. <https://doi.org/10.1007/BF01588971>. The origin of the $1 - 1/e$ bound for monotone submodular maximisation under a cardinality constraint, with the induction sketched above and the companion matroid analysis.
- **A Threshold of ln n for Approximating Set Cover** — Feige, *Journal of the ACM* 45(4), 1998. <https://doi.org/10.1145/285055.285059>. Establishes the matching inapproximability: no polynomial-time algorithm beats $1 - 1/e$ for max $k$-coverage unless $\mathrm{P} = \mathrm{NP}$, closing the approximability gap for monotone submodular maximisation in the oracle model.
- **Lazier Than Lazy Greedy** — Mirzasoleiman, Badanidiyuru, Karbasi, Vondrák & Krause, AAAI 2015. <https://arxiv.org/abs/1409.7938>. Stochastic-Greedy's $(1 - 1/e - \varepsilon)$ guarantee in $O(n \log(1/\varepsilon))$ function evaluations, with the sampling argument that makes submodular maximisation effectively linear-time.
- **A Class of Submodular Functions for Document Summarization** — Lin & Bilmes, ACL 2011. <https://aclanthology.org/P11-1052/>. The submodular objectives that reframed extractive summarisation as combinatorial optimisation and gave a principled way to combine coverage with diversity.
- **INGENIOUS: Using Informative Data Subsets for Efficient Pre-Training of Language Models** — Renduchintala et al., 2023. <https://arxiv.org/abs/2305.06677>. Submodular facility-location for selecting LM pre-training subsets; a clean application of greedy at pre-training scale.
- **TAGCOS: Task-agnostic Gradient Clustered Coreset Selection for Instruction Tuning Data** — Zhang et al., 2024. <https://arxiv.org/abs/2407.15235>. Instruction-tuning coreset selection cast as submodular maximisation over gradient clusters, solved with stochastic greedy.

--- WAB-STATE ---
covered: submodular-maximization-greedy-one-minus-one-over-e-guarantee
area: Data mining
mode: foundation
next-candidates:
  - Flow matching vs score matching: the 2026 reconciliation and what it says about diffusion
  - LLM-as-judge calibration: the 2026 meta-evaluation wave on reference-free scoring in NLG
  - The influence function: a diagnostic for data attribution that most practitioners mis-apply
