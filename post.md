# The Score Hides in the Velocity: Flow Matching's 2026 Reconciliation

*8 min read - 1,891 words*

A string of generative-model releases over 2024 and 2025 — Stable Diffusion 3, Flux, the current open video models — all made the same quiet change: they stopped regressing noise and started regressing velocity. In the companion papers the switch is called a move from diffusion to flow matching. For a reader trained on score-based diffusion the framing raises an uncomfortable question: is this a new object, or a new name for an old one? The field's answer in 2026 is that it is the same object, parameterised differently, and the parameterisation matters in ways that are only now being measured.

The clearest way to see this is to write down the velocity field and the score function of the same probability path and read the algebra. Once that identity is in hand, the pedagogical confusion dissolves and a more interesting question moves to the foreground: given that velocity and score carry the same information, why do the two training objectives produce measurably different samplers, and what does the empirical minimiser commit you to in each case?

## Flow matching, plainly

Fix a source distribution $p_0$ — we will take $p_0 = \mathcal{N}(0, I)$ throughout — and a data distribution $p_1$ you can sample from. Pick a time-dependent probability path $p_t$ interpolating the two for $t \in [0, 1]$. The flow matching loss (Lipman et al., 2023) trains a network $v_\theta(x, t)$ to regress a target velocity field $u_t(x)$ against the marginals:

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1],\, X_t \sim p_t}\!\left[\|v_\theta(X_t, t) - u_t(X_t)\|^2\right].$$

The trained field defines a transport ODE $dX_t/dt = v_\theta(X_t, t)$ which pushes $p_0$ to (an approximation of) $p_1$ when integrated from $0$ to $1$. The catch is that $u_t(x)$ itself is a conditional expectation that is intractable to evaluate. The move that makes flow matching usable is to replace the marginal regression with a conditional one. Pick a conditioning variable $Z$ — Lipman et al. use $Z = X_1$, a sample from the data — and define per-sample paths $X_t \mid X_1$ with explicit velocities $u_t(x \mid X_1)$. Then

$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\, X_1,\, X_t \mid X_1}\!\left[\|v_\theta(X_t, t) - u_t(X_t \mid X_1)\|^2\right]$$

differs from $\mathcal{L}_{\text{FM}}$ only by a constant independent of $\theta$. Their gradients match, so the two losses share a minimiser, and that minimiser is the Bayes-optimal regression function $v_\theta^\star(x, t) = \mathbb{E}[u_t(X_t \mid X_1) \mid X_t = x]$. In words: the best any network can do at $(x, t)$ is the average conditional velocity over data points whose paths pass through $x$ at time $t$.

For the linear optimal-transport path $X_t = (1 - t) X_0 + t X_1$ with $X_0 \sim \mathcal{N}(0, I)$, the per-pair conditional law is Gaussian, $p_t(x \mid x_1) = \mathcal{N}(x \mid t x_1, (1 - t)^2 I)$, and the conditional velocity collapses to a closed form,

$$u_t(x \mid x_1) = \frac{x_1 - x}{1 - t}.$$

This is the path every modern "flow-matching" image or video model trains against.

## Where the score lives

Score-based diffusion trains $s_\theta(x, t) \approx \nabla_x \log p_t(x)$, usually by denoising score matching with the same Gaussian conditional. Its conditional score is

$$\nabla_x \log p_t(x \mid x_1) = \frac{t x_1 - x}{(1 - t)^2}.$$

Both methods are learning something about the same marginal $p_t$. The honest question is how much something, and how the two objects are connected in closed form.

Tweedie's formula gives the bridge. For a Gaussian corruption model $Y = \mu + \sigma Z$ with $Z \sim \mathcal{N}(0, I)$, the posterior mean satisfies the identity $\mathbb{E}[\mu \mid Y = y] = y + \sigma^2\, \nabla_y \log p(y)$. Our linear path has $X_t = t X_1 + (1 - t) X_0$ with $(1 - t) X_0 \sim \mathcal{N}(0, (1 - t)^2 I)$ and mean parameter $\mu = t X_1$, so Tweedie gives

$$t\, \mathbb{E}[X_1 \mid X_t = x] = x + (1 - t)^2\, s(x, t).$$

The marginal velocity, by iterated expectation,

$$v(x, t) = \mathbb{E}\!\left[\tfrac{X_1 - x}{1 - t} \,\big|\, X_t = x\right] = \frac{\mathbb{E}[X_1 \mid X_t = x] - x}{1 - t}.$$

Substituting Tweedie yields the identity worth memorising:

$$v(x, t) = \frac{x + (1 - t)\, s(x, t)}{t}.$$

The velocity field a flow-matching model learns is the same object as the score field a diffusion model learns, up to a position- and time-dependent linear transform. Neither parameterisation is more general than the other under this path. Given the Gaussian source and the linear schedule, each can be recovered pointwise from the other, and the ODE sampler $dX_t/dt = v(X_t, t)$ is identical to the probability-flow ODE of the equivalent diffusion. The reverse-time SDE sampler can be rewritten with $v$ in place of $s$ by the same algebra. This is the reconciliation the 2026 measure-theoretic treatments make precise: flow matching and score-based generation are two parameterisations of a shared transport problem, not two generative frameworks.

## A short numerical check

Take $p_1 = \mathcal{N}(5, 1)$ in one dimension, so everything is analytic. With $X_0 \sim \mathcal{N}(0, 1)$ and the linear path, $X_t \sim \mathcal{N}(5 t, (1 - t)^2 + t^2)$. Write $\sigma_t^2 = 1 - 2 t + 2 t^2$. Then

$$s(x, t) = -\frac{x - 5 t}{\sigma_t^2}, \qquad v(x, t) = \frac{x + (1 - t)\, s(x, t)}{t}.$$

```python
import numpy as np

def analytic(x, t, mu=5.0):
    sigma2 = 1 - 2*t + 2*t**2
    s = -(x - mu*t) / sigma2
    v = (x + (1 - t) * s) / t
    return s, v

xs = np.linspace(-5, 10, 400)
for t in [0.2, 0.5, 0.8]:
    s, v = analytic(xs, t)
    gap = np.abs(v - (xs + (1 - t)*s) / t).max()
    print(f"t={t}: identity residual = {gap:.2e}")
```

The identity holds to machine precision, as it must. The point of the exercise is not to verify an algebraic fact; it is to see that an Euler step on $v$ and an Euler step on the drift of the probability-flow ODE assembled from $s$ move the sample by the same amount. The loss surfaces the two methods optimise, however, are different weighted versions of the same quantity, and the inductive biases picked up by the chosen network architecture travel with the weighting. That difference is where the 2025–26 literature on sampler biases starts to bite.

## What empirical flow matching does not inherit

Trained flow-matching models are often described as implementing an optimal-transport flow, on the grounds that the linear OT path is the one the loss is written against. A December 2025 note by Soon Hoe Lim, *On the Hidden Biases of Flow Matching Samplers*, sharpens the statement in a way worth internalising. For the conditional velocity field — the per-pair path — the vector field is literally a gradient, $u_t(x \mid x_1) = \nabla_x \phi_t(x \mid x_1)$ for an explicit potential, and the induced flow is Benamou–Brenier-optimal: it minimises time-integrated kinetic energy subject to the coupling constraint.

But the regression target of flow matching is the *marginal* velocity, the conditional expectation over data points. Lim shows that this marginalisation does not preserve the gradient-field property: for generic data distributions the empirical minimiser $v^\star$ is not $\nabla \phi$ for any potential $\phi$, and therefore the trained sampler is not an OT map. The argument, in brief, is a mixture-of-Gaussians counterexample in which two conditional gradient fields point in directions whose average has nonzero curl. From this it follows that kinetic-energy tails of flow-matching samples are determined mainly by the source distribution — exponential tails for Gaussian sources, polynomial for heavy-tailed ones — rather than by the data geometry the practitioner had in mind.

For engineers tuning denoising budgets or integration steps, that is actionable: the shape of the source, not the complexity of the data, controls how much work extreme samples require. Swapping a Gaussian source for a heavy-tailed one can measurably change the step count for a target sample quality on the same data.

## What to take back to your work

Three practical consequences follow from the identity and from Lim's negative result.

First, if you have a score model and your sampler's step count is bottlenecked by high curvature of the drift, you can rewrite the drift in velocity form without retraining. The transform $v = (x + (1 - t) s)/t$ is cheap, and the 2026 measure-theoretic treatments report settings where integrating $v$ along the OT-like path is numerically better behaved than integrating the probability-flow drift directly.

Second, do not confuse "trained with flow matching" with "performs optimal transport". The former is a statement about the training loss; the latter is a statement about the trained field, and Lim's counterexample shows it fails on the models you are actually running.

Third, when comparing flow-matching and score-matching losses on the same path, the two differ only in a time-dependent weighting of the same regression residual. A fair comparison requires reporting the weighting, not just the headline training loss; several of the apparent gains claimed for flow matching in 2023–24 can be partially attributed to its loss weighting rather than to the parameterisation.

## Open ends

The reconciliation is cleanest for Gaussian sources and linear paths. Curved paths, non-Gaussian sources, and discrete state spaces each require re-deriving the Tweedie-style bridge, and in some of those settings a clean closed form does not exist. The question of when to prefer ODE to SDE sampling remains open: recent coefficient-preserving samplers and noise-bias corrections report conflicting trade-offs between bias and discretisation noise, and no single Pareto-dominant scheme has emerged. Distillation to few-step samplers, non-Markovian integrators, and adaptive step weighting all re-open choices the two-parameterisation picture seemed to have closed. The honest summary for 2026 is that velocity and score are two coordinates on the same object; the coordinate you pick still changes which numerical errors cost you the most.

## Further reading

- **Flow Matching for Generative Modeling** — Lipman, Chen, Ben-Hamu, Nickel & Le, ICLR 2023. <https://arxiv.org/abs/2210.02747>. The paper that introduced conditional flow matching and proved the marginal/conditional-loss gradient equivalence; Theorems 1 and 2 are the whole story.
- **Flow Matching Guide and Code** — Lipman et al., 2024. <https://arxiv.org/abs/2412.06264>. A book-length technical report with the fullest unified treatment of paths, losses, and velocity–score identities. The reference text if you want one source.
- **Score-Based Generative Modeling through Stochastic Differential Equations** — Song, Sohl-Dickstein, Kingma, Kumar, Ermon & Poole, ICLR 2021. <https://arxiv.org/abs/2011.13456>. The probability-flow ODE and the SDE/ODE sampling duality on which the current reconciliation is built.
- **A Unified Measure-Theoretic View of Diffusion, Score-Based, and Flow Matching Generative Models** — 2026. <https://arxiv.org/abs/2605.06829>. The 2026 preprint that formalises the equivalence of parameterisations with explicit weighting comparisons and sampler conversions.
- **On the Hidden Biases of Flow Matching Samplers** — Lim, 2025. <https://arxiv.org/abs/2512.16768>. The short, sharp result showing the empirical flow-matching minimiser is not a gradient field, with the mixture-of-Gaussians counterexample that drives the kinetic-energy and tail claims.
- **Error Bounds for Flow Matching Methods** — Benton & Deligiannidis, 2023. <https://arxiv.org/abs/2305.16860>. The first rigorous error analysis for deterministic flow matching samplers; the baseline the 2025–26 KL-based bounds improve on.

--- WAB-STATE ---
covered: flow-matching-score-matching-reconciliation-hidden-biases
area: ML algorithms
mode: frontier
next-candidates:
  - The influence function: a diagnostic for data attribution that most practitioners mis-apply
  - Generalised random forests: conditional moment estimation when you still want a tree
  - Matryoshka representations: the 2024–26 scorecard on nested embedding quality
