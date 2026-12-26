#set page(margin: 1in)
#set text(size: 11pt)
#set par(justify: true)
#set math.equation(numbering: "(1)")

= One-trajectory Hamiltonian Monte Carlo

The method uses one Metropolis-corrected leapfrog trajectory per transition.
The number of leapfrog steps is drawn independently of the current state
from a fixed, scale-free inverse-square law with a fixed maximum. Nothing
about the trajectory-length law is learned. The claim is that this single
choice is _robust_: on every scale up to the maximum, it achieves a
constant fraction of the efficiency of a length tuned for that scale, for
both first and second moments. The constant costs a factor that grows
only logarithmically in the maximum length. Among all state-independent
laws on ${1, dots, K}$, the inverse-square law is within about 1% of the
best possible worst-case efficiency over the scales that $K$ covers
(Proposition 3). Any modification can be guarded so that it never costs
more than a chosen factor, on any target (Lemma 4).

== Trajectory-length distribution

Let $K = 2^11$ be the maximum number of leapfrog steps. For
$l in {1, dots, K}$, define
$
 p_K (l) = (1 / l^2) / Z_K,
 quad
 Z_K = sum_(m=1)^K 1/m^2 .
$
The expected number of steps is $bb(E)[L] = H_K \/ Z_K$, where
$H_K = sum_(m=1)^K 1\/m$ is the harmonic number; for $K = 2048$,
$bb(E)[L] approx 4.99$ and $p_K (1) approx 0.61$. The share of expected
leapfrog work spent on length $l$ is
$
 b(l) = (l p_K (l)) / (bb(E)[L]) = (1\/l) / H_K .
$
Work is therefore spread log-uniformly over lengths. Each octave
${2^k, dots, 2^(k+1)-1}$ receives the share
$(H_(2^(k+1)-1) - H_(2^k - 1)) \/ H_K approx (log 2) \/ H_K$,
about $1\/11$ when $K = 2^11$. Whatever the right time scale is, a
fixed fraction of the work is spent within a factor of two of it. This
is the same hedge as the universal restart strategy of Luby, Sinclair
and Zuckerman (1993). The realized cost can differ from these nominal
allocations because of early termination and initial gradient
computations.

== Sampling transition

Write $U(q) = -log pi(q)$, up to an additive constant. With identity
mass matrix, as in the implementation, the Hamiltonian is
$
 H(q,p) = U(q) + 1/2 p^T p.
$
Given a fixed step size $epsilon$:

+ Independently draw $p tilde cal(N)(0,I)$ and $L tilde p_K$.
+ Starting at $(q,p)$, take $L$ leapfrog steps of size $epsilon$ to
  obtain $(q^*,p^*)$.
+ Accept $q^*$ with probability
  $min(1, exp(H(q,p)-H(q^*,p^*)))$; otherwise retain $q$.
  Reject trajectories with nonfinite endpoint energy, terminating
  integration early when nonfinite energy is encountered.

For fixed $L$, the leapfrog map followed by momentum reversal is a
volume-preserving involution on valid trajectories. The Metropolis
correction therefore preserves the Hamiltonian distribution. A
state-independent mixture of these transitions preserves the target
distribution as well. Each transition costs $L$ gradient evaluations,
because the gradient at the endpoint is reused.

== Efficiency on Gaussian directions

=== Idealized model

Consider one direction whose stationary law is $cal(N)(0, sigma^2)$, and
suppose that each leapfrog step advances the phase of the oscillation by
the angle $delta in (0, pi)$ and that every proposal is accepted. For the
exact Hamiltonian flow run for time $epsilon$ per step, $delta = epsilon
\/ sigma$. Because the momentum is refreshed in every transition, the chain
is
$
 x_(n+1) = cos(delta L_n) x_n + sin(delta L_n) sigma xi_n ,
$ <eq:ar>
where $L_n tilde p_K$ and $xi_n tilde cal(N)(0,1)$ are independent of
each other and of the past. For a function $f$, let $tau_f$ be its
integrated autocorrelation time. Its effective sample size per gradient
is then
$
 e_f = 1 / (tau_f bb(E)[L]) .
$
Define
$
 r_1 = bb(E)[cos(delta L)], quad
 r_2 = bb(E)[cos^2(delta L)], quad
 A_1(delta) = (pi delta) / 2 - delta^2 / 4, quad
 A_2(delta) = (pi delta - delta^2) / 2 .
$

#block(inset: (left: 1em))[
*Theorem 1.* Let $K >= 1$ and $delta in (0, pi)$.

+ The lag-$k$ autocorrelations of $x$ and $x^2$ are $r_1^k$ and $r_2^k$.
  Hence $tau_x = (1+r_1)\/(1-r_1)$ and
  $tau_(x^2) = (1+r_2)\/(1-r_2)$.

+ For $i = 1, 2$,
  $
   1 - r_i = (A_i (delta) - T_i) / Z_K,
   quad 0 <= T_1 < 2/K,
   quad 0 <= T_2 < 1/K,
   quad pi^2/6 - 1/K < Z_K < pi^2/6 .
  $
  In particular,
  $
   lim_(K -> infinity) (1 - r_1) = (3 delta) / pi (1 - delta / (2 pi)),
   quad
   lim_(K -> infinity) (1 - r_2) = (3 delta) / pi (1 - delta / pi),
  $
  so that $1 - r_i = (3 delta \/ pi)(1 + O(delta)) + O(1\/K)$ for both
  moments.

+ The effective sample sizes per gradient are
  $
   e_(x) = (A_1(delta) - T_1) / ((1 + r_1) H_K),
   quad
   e_(x^2) = (A_2(delta) - T_2) / ((1 + r_2) H_K).
  $
  If $delta -> 0$ and $K delta -> infinity$, both equal
  $(pi delta) \/ (4 H_K) (1 + o(1))$.

+ If instead $K delta <= pi \/ 2$, then
  $
   (2 delta^2 K) / (pi^2 Z_K) <= 1 - r_1 <= (delta^2 K) / (2 Z_K),
   quad
   (4 delta^2 K) / (pi^2 Z_K) <= 1 - r_2 <= (delta^2 K) / Z_K .
  $
]

*Proof.* (1) Let $cal(F)_n$ be generated by $x_0, dots, x_n$. If
$x_n tilde cal(N)(0, sigma^2)$, then by @eq:ar, conditional on $L_n$,
$x_(n+1) tilde cal(N)(0, sigma^2 (cos^2 + sin^2)) = cal(N)(0, sigma^2)$,
so the chain is stationary. Because $L_n$ and $xi_n$ are independent of
$cal(F)_n$, $bb(E)[x_(n+1) | cal(F)_n] = r_1 x_n$, and iterating gives
$bb(E)[x_(n+k) | cal(F)_n] = r_1^k x_n$. Hence
$"Cov"(x_(n+k), x_n) = r_1^k sigma^2$. For $y_n = x_n^2 - sigma^2$,
$
 bb(E)[x_(n+1)^2 | cal(F)_n]
   = r_2 x_n^2 + (1 - r_2) sigma^2 ,
$
so $bb(E)[y_(n+1) | cal(F)_n] = r_2 y_n$, and the same argument gives
lag-$k$ autocorrelation $r_2^k$. Because $p_K (1) > 0$ and
$0 < delta < pi$, we have $|r_i| < 1$, and
$tau = 1 + 2 sum_(k >= 1) r^k = (1+r)\/(1-r)$.

(2) For $0 <= u <= 2 pi$, the classical Fourier series
$
 sum_(l=1)^infinity (cos(l u)) / l^2 = pi^2 / 6 - (pi u) / 2 + u^2 / 4
$
gives
$
 G(u) := sum_(l=1)^infinity (1 - cos(l u)) / l^2 = (pi u) / 2 - u^2 / 4 .
$
Therefore
$
 Z_K (1 - r_1) = sum_(l=1)^K (1 - cos(delta l)) / l^2
   = G(delta) - T_1,
 quad
 T_1 = sum_(l > K) (1 - cos(delta l)) / l^2 ,
$
and $G(delta) = A_1(delta)$. Because $1 - cos(l u) = 2 sin^2(l u \/ 2)$,
$1 - cos^2(delta l) = (1 - cos(2 delta l)) \/ 2$, and $2 delta < 2 pi$, so
$
 Z_K (1 - r_2) = 1/2 G(2 delta) - T_2 = A_2(delta) - T_2,
 quad
 T_2 = 1/2 sum_(l > K) (1 - cos(2 delta l)) / l^2 .
$
The summands of $T_1$ lie in $[0, 2 \/ l^2]$ and those of $T_2$ in
$[0, 1 \/ l^2]$. Also $sum_(l > K) l^(-2) < integral_K^infinity
u^(-2) dif u = 1\/K$, which gives the bounds on $T_i$ and on
$Z_K = pi^2 \/ 6 - sum_(l>K) l^(-2)$. The limits follow from $T_i -> 0$,
$Z_K -> pi^2\/6$, $(6\/pi^2) A_1 = (3 delta\/pi)(1 - delta\/(2 pi))$, and
$(6\/pi^2) A_2 = (3 delta\/pi)(1 - delta\/pi)$.

(3) Since $bb(E)[L] = H_K \/ Z_K$, part (2) gives
$(1 - r_i) \/ bb(E)[L] = (A_i - T_i) \/ H_K$, and
$e = (1 - r)\/((1 + r) bb(E)[L])$. As $delta -> 0$ with $K delta -> infinity$,
$T_i = O(1\/K) = o(delta)$ and $r_i -> 1$, while
$A_i = (pi delta \/ 2)(1 + O(delta))$.

(4) On $0 <= u <= pi$, $2 u^2 \/ pi^2 <= 1 - cos u <= u^2 \/ 2$, and on
$0 <= u <= pi\/2$, $4 u^2 \/ pi^2 <= sin^2 u <= u^2$. Apply these with
$u = delta l <= delta K$ and use $sum_(l=1)^K l^2 p_K (l) = K \/ Z_K$
and $1 - r_2 = bb(E)[sin^2(delta L)]$. $square$

*Remark (tail term).* By summation by parts and
$|sum_(l=m)^n cos(l delta)| <= 1 \/ sin(delta\/2) <= pi \/ delta$,
$
 |T_1 - sum_(l > K) l^(-2)| <= pi / ((K+1)^2 delta),
$
so $T_1 = 1\/K + O(1\/(K^2 delta))$ once $K delta >> 1$. Numerically,
$K T_1 approx 1$ and $K T_2 approx 1\/2$ in that regime.

*Corollary 2 (Gaussian targets).* Let the target be $cal(N)(mu, Sigma)$,
with eigenpairs $(lambda_j, v_j)$ of $Sigma$, under the idealized model
with $delta_j = epsilon \/ sqrt(lambda_j) in (0, pi)$. All directions
share $L$, but each eigen-coordinate follows @eq:ar with its own
$delta_j$. Distinct eigen-coordinates are uncorrelated at every lag.
Hence, for a linear functional $u^T x$,
$
 tau_(u^T x) = sum_j w_j tau_x (delta_j),
 quad
 w_j = ((u^T v_j)^2 lambda_j) / (sum_i (u^T v_i)^2 lambda_i),
$
and the minimum effective sample size per gradient over linear
functionals is $min_j e_x (delta_j)$. For the squared eigen-coordinates
it is $min_j e_(x^2)(delta_j)$. With $delta_min = epsilon \/ sqrt(lambda_max)$
small and $K delta_min >> 1$, both minima are about
$pi delta_min \/ (4 H_K)$.

*Remark (robustness and its price).* A length tuned to one direction,
$delta L^* = pi\/2$, gives $r_1 = r_2 = 0$ and $e = 2 delta \/ pi$. The
ratio of this oracle to the inverse-square law is
$
 (2 delta \/ pi) / (pi delta \/ (4 H_K)) = (8 H_K) / pi^2
   approx 6.6 quad (K = 2048),
$
which is the _same for every_ $delta$ in the regime $1\/K << delta << 1$.
The price of not knowing the scale is a constant that grows like
$log K$. It is not a quantity that degrades as the scale moves away from a
guess. Against the best uniformly jittered fixed length for each
$delta$ (which can also exploit antithetic correlation), exact
computation gives the following ratios for $K = 2048$:

#align(center, table(
  columns: 3,
  align: (right, right, right),
  [$delta$], [oracle$\/$inverse-square, $x$], [oracle$\/$inverse-square, $x^2$],
  [1.2], [7.1], [7.0],
  [0.2], [7.5], [4.5],
  [0.01], [7.9], [4.6],
  [0.003], [8.5], [4.8],
  [0.001], [13.2], [5.3],
  [0.0003], [39.6], [12.1],
))

*Remark (the cap).* Part (4) shows that once the slowest direction needs
more than about $K$ steps ($K delta_min lt.tilde pi\/2$), $1 - r$ falls
off like $delta^2 K$ and efficiency degrades quadratically in $delta$.
The cap $K$ is therefore a hard ceiling on the condition number that
the sampler handles at full robustness, much like a maximum tree depth
in NUTS. A practical choice is $K >= 10 \/ delta_min$. Within that
range, $K$ affects efficiency only through $H_K approx log K + 0.577$.

*Remark (leapfrog and rejection).* For a harmonic direction with
$epsilon omega < 2$, a leapfrog step is conjugate to a rotation by
$2 arcsin(epsilon omega \/ 2)$, but it conserves a modified energy.
Metropolis-corrected leapfrog therefore rejects some proposals, and
@eq:ar is exact only for the exact flow. When a stable step size keeps
the energy error bounded independently of $L$, rejection multiplies
each $1 - cos(delta l)$ by roughly a common acceptance rate. The
efficiency ratio between length laws, which is the quantity the
robustness claim concerns, is then approximately unchanged.

== Optimality and guarded modifications

=== Efficiency in work coordinates

Describe a length law on ${1, dots, K}$ by its work shares
$b(l) = l p(l) \/ bb(E)_p [L]$, so that $p(l) prop b(l)\/l$, and write
$b_K (l) = (1\/l)\/H_K$ for the inverse-square law. Let
$h_1(u) = 1 - cos u$ and $h_2(u) = sin^2 u$. In the idealized model, for
$i = 1, 2$,
$
 g_i (delta; b) := (1 - r_i) / bb(E)[L]
   = sum_(l=1)^K b(l) (h_i (delta l)) / l ,
$ <eq:work>
because $1 - r_i = sum_l p(l) h_i (delta l)$ and
$p(l) \/ bb(E)[L] = b(l) \/ l$. This quantity is linear in $b$. For a slow
direction, where $r_i -> 1$, it equals twice the effective sample size
per gradient to first order.

=== Near-minimax optimality of the inverse-square law

For a set of scales $D subset (0, pi)$ and a work-share law $b$, define
the worst-case gain over the inverse-square law,
$
 Gamma_D (b) = min_(delta in D, thin i in {1,2})
   (g_i (delta; b)) / (g_i (delta; b_K)) .
$
By @eq:work, $Gamma_D$ is a minimum of linear functions of $b$, so
maximizing it over the simplex is a linear program.

#block(inset: (left: 1em))[
*Lemma (certificate).* Let $mu$ be a probability vector on finitely many
pairs $(delta_j, i_j) in D times {1, 2}$. Then, for every law $b$,
$
 Gamma_D (b) <= max_(1 <= l <= K) sum_j mu_j
   (h_(i_j)(delta_j l)) / (l thin g_(i_j)(delta_j; b_K)) .
$
]

*Proof.* A minimum is at most a weighted average, so
$Gamma_D (b) <= sum_j mu_j g_(i_j)(delta_j; b) \/ g_(i_j)(delta_j; b_K)$.
By @eq:work this equals $sum_l b(l) c_l$, where $c_l$ is the expression
inside the maximum, and $sum_l b(l) c_l <= max_l c_l$. $square$

#block(inset: (left: 1em))[
*Proposition 3 (computer-assisted).* With $D_K = [4\/K, 1.5]$,
$
 sup_b Gamma_(D_K)(b) <= 1.011
 quad "for" K in {256, 1024, 2048}.
$
For $K = 2048$, narrowing the range of scales gives
$sup_b Gamma_([10\/K, 1.5])(b) <= 1.107$ and
$sup_b Gamma_([10\/K, 0.5])(b) <= 1.220$, and there are laws with gains of
at least $1.100$ and $1.212$, respectively.
]

*Method.* Solve the linear program with the constraints imposed on 400
log-spaced values of $delta in D$ for both moments, over candidate
lengths consisting of $1, dots, 64$ and 120 geometrically spaced lengths
up to $K$. Take $mu$ to be the normalized dual weights. Evaluate the
certificate bound over _every_ $l in {1, dots, K}$, so the restriction
to candidate lengths does not affect validity. Because the certificate
uses a subset of $D$, it bounds the gain over the continuum $D$ as well.
The lower bounds come from the primal solutions, checked on 20,000
values of $delta$. The bounds hold up to floating-point error.

*Interpretation.* Over the full range of scales that $K$ supports, no
state-independent law improves on $1\/l^2$ by more than about 1%. Gains
come only from knowing that the relevant scales occupy a narrower range,
and even generous knowledge yields only 10–20%. The gap of $8 H_K \/ pi^2$
to a length tuned for one scale is the price of hedging across
$log_2 K$ octaves. Only knowing the scale itself closes it, and that is
exactly the bet that is fragile when the scale is misjudged. Proposition 3
concerns $(1 - r)\/bb(E)[L]$ and not the effective sample size itself,
which carries the additional factor $2\/(1 + r)$. The two agree to first
order for the slow directions that determine the minimum effective
sample size.

=== Guarded modifications

Let $P_l$ be the transition of the sampling section with the length
fixed at $l$. With full momentum refreshment, $P_l$ is reversible with
respect to $pi$, so it is a self-adjoint operator on $L^2(pi)$ with
spectrum in $[-1, 1]$. For $f in L^2(pi)$ with $"Var"_pi f > 0$, let
$v_f (P)$ be the asymptotic variance of its ergodic average, let
$tau_f = v_f \/ "Var"_pi f$, and let $e_f = 1\/(tau_f bb(E)[L])$.

#block(inset: (left: 1em))[
*Lemma 4 (guard).* Let $b' $ be any work-share law on ${1, dots, K}$,
possibly chosen from warmup data and then frozen, let
$gamma in [0, 1)$, and let $b = (1 - gamma) b_K + gamma b'$. Then, for
every target $pi$ and every $f$ simultaneously,
$
 (1 + tau_f (b)) bb(E)_b [L]
   <= 1 / (1 - gamma) (1 + tau_f (b_K)) bb(E)_(b_K)[L],
$
and consequently
$
 e_f (b) >= (1 - gamma) (tau_f (b_K)) / (1 + tau_f (b_K)) e_f (b_K) .
$
]

*Proof.* Since $p(l) = bb(E)_b [L] b(l) \/ l$,
$
 p_b = (1 - lambda) p_K + lambda p',
 quad
 1 - lambda = (1 - gamma) (bb(E)_b [L]) / (bb(E)_(b_K)[L]),
$
where $p'$ is the length law with work shares $b'$. Hence
$P_b = (1 - lambda) P_K + lambda P'$ with $P_K = sum_l p_K (l) P_l$ and
$P' = sum_l p'(l) P_l$, both reversible. On mean-zero functions,
$P' <= I$ gives
$
 I - P_b >= (1 - lambda)(I - P_K) >= 0 .
$
For a reversible $P$ and mean-zero $f$, the spectral theorem gives
$v_f (P) = -norm(f)^2 + 2 Q(P)$ with
$
 Q(P) = sup_g {2 ⟨f, g⟩ - ⟨g, (I - P) g⟩}
   in [0, infinity],
$
since $sup_g (2 f g - (1 - z) g^2) = f^2 \/ (1 - z)$ for $z < 1$. The map
$A |-> sup_g {2 ⟨f, g⟩ - ⟨g, A g⟩}$ is
decreasing in $A$. Substituting $g = h \/ (1 - lambda)$ shows that the
value at $(1 - lambda) A$ is $1\/(1 - lambda)$ times the value at $A$.
Therefore $Q(P_b) <= Q(P_K) \/ (1 - lambda)$, that is,
$v_f (P_b) + norm(f)^2 <= (v_f (P_K) + norm(f)^2)\/(1 - lambda)$. Dividing by
$"Var"_pi f = norm(f)^2$ gives $1 + tau_f (b) <= (1 + tau_f (b_K))\/(1 - lambda)$.
Multiplying by $bb(E)_b [L]$ and substituting $1 - lambda$ gives the
first claim. The second follows from
$e_f (b) = 1\/(tau_f (b) bb(E)_b [L]) >= 1\/((1 + tau_f (b)) bb(E)_b [L])$.
$square$

*Remark.* The factor $tau\/(1 + tau)$ tends to one for the slowly mixing
functions that determine the minimum effective sample size. Lemma 4
holds for any target, not only Gaussian ones, and for any learned
component $b'$, however poor. Together with Proposition 3, it bounds the
stakes of learning the length law. A guarded learned component can lose
at most a factor $1\/(1 - gamma)$ in the worst case. In the Gaussian
model it can gain at most the value of knowing that the scales occupy
a narrower range, which Proposition 3 puts at 10–20%.

== Stratified length schedules

The results above assume independent draws $L_n tilde p_K$. Under that
assumption, the heavy tail makes the run itself random. In a run of
about $2 times 10^5$ gradients, the number of trajectories with
$L >= 1024$, which are the ones that mix the slowest directions, is
about $12 plus.minus 3.4$. This section proposes keeping the law and
removing that randomness. The motivation is the universal restart
sequence of Luby, Sinclair and Zuckerman, which spends equal work on
each power of two on a deterministic schedule rather than at random.

=== Construction

Let $v_n$ be the base-2 van der Corput sequence, the bit-reversal of
$n$ read as a binary fraction, and let $F_K$ be the distribution function
of $p_K$. Draw $U tilde "Uniform"(0,1)$ once and set
$
 L_n = F_K^(-1) ((U + v_n) mod 1), quad n = 0, 1, 2, dots
$ <eq:strat>

- *Exact marginal.* For every $n$, $(U + v_n) mod 1$ is uniform, so
  $L_n tilde p_K$ exactly. The work shares, the cap and everything said
  above about the law hold for each transition.
- *Stratified counts.* Each aligned block of $2^m$ transitions places
  exactly one point of $(U + v_n) mod 1$ in each interval
  $[j 2^(-m), (j+1) 2^(-m))$. The number of draws at any range of
  lengths among the first $N$ transitions therefore differs from its
  expected value by $O(log N)$, rather than the $O(sqrt(N))$ of
  independent draws. Long trajectories arrive at nearly regular
  intervals instead of as a Poisson stream.
- *Validity.* The schedule depends only on $U$ and $n$, never on the
  state. Every transition preserves $pi$, so the resulting
  time-inhomogeneous chain does too.
- *No resonance.* Luby's sequence itself uses exact powers of two, which
  can resonate with a direction whose period divides them
  ($delta 2^k approx 2 pi m$). In @eq:strat the shift $U$ randomizes the
  length within each stratum, which avoids this.

=== Evidence in the Gaussian model

We simulated the idealized model @eq:ar with 2,000 replicate chains of
40,000 transitions, about $2 times 10^5$ gradients each, once with
independent lengths and once with @eq:strat using an independent $U$
per chain. Effective sample sizes come from the variance of the
mean across replicates, not from autocorrelation estimates. For
independent lengths, the simulated $"ESS"(x)$ matches Theorem 1
(theory: 52, 185 and 1,966).

#align(center, table(
  columns: 3,
  align: (left, right, right),
  [], [independent], [stratified],
  [sd of cost per run], [6,722], [918],
  [number of $L >= 1024$, mean $plus.minus$ sd], [$11.7 plus.minus 3.40$], [$11.9 plus.minus 0.74$],
  [$"ESS"(x)$, $delta = 0.003 \/ 0.01 \/ 0.1$], [54 / 183 / 1,972], [89 / 312 / 3,336],
  [$"ESS"(x^2)$, $delta = 0.003 \/ 0.01 \/ 0.1$], [56 / 205 / 1,894], [69 / 241 / 2,528],
))

Stratification improves the effective sample size by about $1.7 times$
for first moments and $1.2$–$1.35 times$ for second moments, at the same
marginal law and expected cost.

=== Heuristic explanation

For a slow direction, a long trajectory acts as a decorrelation event,
and the asymptotic variance is roughly proportional to
$bb(E)["gap"^2] \/ bb(E)["gap"]$, where a gap is the number of
transitions between such events. Let $q$ be the rate of these events.
With independent lengths the events are Poisson, the gaps are geometric,
and the ratio is about $2\/q$: a randomly chosen time tends to fall in a
long gap (the inspection paradox). With @eq:strat the gaps are about
$1\/q$, and so is the ratio. This suggests a gain of up to $2 times$ when
each event fully decorrelates, which is roughly the case for $x$. A long
trajectory at a random phase only half-decorrelates $x^2$, because
$bb(E)[cos^2] = 1\/2$, so its gain is smaller. This argument is a
heuristic. Theorem 1 and Lemma 4 assume independent lengths and do not
cover @eq:strat. A proof would need a renewal-type analysis of products
of the dependent factors $cos(delta L_n)$.

=== Evidence on non-Gaussian targets

We ran Metropolis-corrected leapfrog HMC with identity mass and $K = 2048$
on two non-Gaussian targets. The first is Neal's funnel in 11 dimensions,
$v tilde cal(N)(0, 9)$ and $x_i | v tilde cal(N)(0, e^v)$, with
$epsilon = 0.1$ and acceptance 0.94. The second is a 10-dimensional
multivariate Student-$t$ with 7 degrees of freedom, with $epsilon = 0.7$
and acceptance 0.88. Each chain ran about $2 times 10^5$ gradients and
started from an exact draw from the target. Chain $r$ used the same
starting point and momentum seed under every schedule, so only the
lengths differ. Effective sample sizes come from the error of each
chain mean against the known moment, and intervals are 95% paired
bootstrap intervals over groups of four chains. For a shared shift, each
group of four chains used one $U$.

#align(center, table(
  columns: 4,
  align: (left, left, right, right),
  [target], [moment], [per-chain $U$], [shared $U$],
  [funnel (4,096 chains)], [$v$], [1.00 [0.94, 1.06]], [1.02 [0.95, 1.10]],
  [], [$v^2$], [1.01 [0.93, 1.10]], [1.00 [0.90, 1.11]],
  [Student-$t$ (512 chains)], [$x_1$], [1.34 [1.15, 1.56]], [1.28 [1.09, 1.50]],
  [], [$x_1^2$], [1.01 [0.73, 1.43]], [0.96 [0.72, 1.31]],
))

The table gives the ratio of the effective sample size under the
stratified schedule to that under independent lengths. A replication
with different seeds, 1,024 funnel chains and 512 Student-$t$ chains at
an equal gradient budget, gave 1.04 [0.91, 1.20] and 0.99 [0.85, 1.15]
for the funnel and 1.36 [1.14, 1.64] and 1.03 [0.76, 1.35] for the
Student-$t$, consistent with the table.

Stratification helps the first moment of the Student-$t$ by about
$1.3 times$ and has no detectable effect on the funnel or on the
Student-$t$ second moment. The explanation is that HMC has two kinds of
slow mixing. When mixing is _limited by trajectory length_, movement
comes from oscillating far enough, long trajectories are the
decorrelating events, and regular arrivals help. This is the case for
Gaussian directions and for the sign and direction of a Student-$t$
draw. When mixing is _limited by energy_, the total energy changes only
at the momentum refresh, by an amount that does not depend on $L$, and
no length schedule can help. This is the case for $v$ in the funnel,
whose log density varies by tens of nats across its range, and for the
distance from the center in a heavy-tailed target, which drives
$x_1^2$.

Long trajectories are not failing in the funnel. Across all lengths at
most 4.7% of trajectories terminate early with nonfinite energy, and
acceptance is 91–92% at every length. Terminations come almost entirely
from trajectories that start in the neck: 21% of trajectories with
$L >= 256$ that start at $v < -3$ terminate, and essentially none that start at
$v >= -3$ do. The cost reduction is also smaller in the funnel: the
standard deviation of the gradient count per run falls from 11,352 to
9,047, compared with 6,448 to 936 on the Student-$t$. Trajectories that
terminate in the neck lose a random number of gradients, up to 2,047.

=== Practical consequences

- *Predictable cost.* The gradient budget of a run is nearly
  deterministic, with a standard deviation about seven times smaller in
  the simulation.
- *Lockstep chains.* If all chains share $U$, they all take the same
  $L_n$ at each transition. A batch of chains on a GPU then costs
  $bb(E)[L]$ per transition instead of $bb(E)[max L]$. Given the
  schedule, the chains are independent and each one is valid.
- *Error estimation.* The chain is not time-homogeneous, so
  autocorrelation-based ESS estimators lose their usual justification.
  Batch means with batch sizes that are powers of two, aligned with the
  blocks of @eq:strat, give every batch exactly its share of long
  trajectories.

=== Open questions

- *Other non-Gaussian targets.* The two targets above separate mixing
  limited by trajectory length from mixing limited by energy, but they
  do not cover skewed targets, multimodal targets, or targets where long
  trajectories at a fixed step size are usually rejected. In those
  cases the decorrelating events may be neither regular nor tied to $L$
  alone.
- *R-hat and other diagnostics.* We computed rank-normalized split
  R-hat on groups of four chains, over the full run and over its first
  2,000 and first 500 transitions. On both targets above, the median
  R-hat and the fraction of groups above 1.01 and 1.05 matched across
  independent lengths, stratified lengths with a per-chain $U$, and
  stratified lengths with a shared $U$, for every window. With a shared
  $U$, the correlation between chain-mean errors within a group was
  about zero ($-0.005$ in the 4,096-chain funnel run). R-hat flagged
  the funnel equally under all schedules. These runs started at
  stationarity, so they test false alarms and agreement between
  schedules. They do not test whether R-hat still detects
  non-convergence from overdispersed starts, where a shared $U$ could
  make chains move together and hide differences between them. That
  question, other R-hat variants, and groups of more than four chains
  remain open.
