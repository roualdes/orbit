#set document(title: "Dynamic HMC without reverse integration")
#set page(paper: "us-letter", margin: 1in, numbering: "1")
#set text(size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.")

#align(center)[
  #text(size: 18pt, weight: "bold")[Dynamic HMC without reverse integration]
  #v(0.3em)
  #text(size: 11pt)[Summary of stopping rules and detailed balance]
]

= Randomized dynamic trajectory lengths

The objective is to construct a Hamiltonian Monte Carlo (HMC) transition whose
trajectory length is determined by the trajectory itself, without constructing a
second trajectory or storing all intermediate states. The difficulty is not the
reversibility of leapfrog, but the possibility that a stopping rule selects
unequal integration lengths in the forward and reverse directions.

Let $z = (theta, p)$ denote a phase-space state, with Hamiltonian

$ H(z) = U(theta) + 1/2 p^T M^(-1) p, $

where $U(theta) = -log pi(theta)$ up to an additive constant and $M$ is a fixed
positive definite momentum covariance. Let $Phi_epsilon$ denote one leapfrog
step with step size $epsilon$, and let $R(theta,p) = (theta,-p)$ denote momentum
reversal. Write

$ z_i = Phi_epsilon(z_(i-1)), quad gamma_(i:j) = (z_i, dots, z_j). $

Leapfrog is volume preserving and satisfies
$R Phi_epsilon R = Phi_epsilon^(-1)$. Thus, for each fixed length $L$, the map
$T_L = R Phi_epsilon^L$ is a volume-preserving involution.

Consider a nonnegative trajectory functional $C$ with the following properties:

- _Reversal invariance:_ $C(gamma) = C(gamma^*)$, where $gamma^*$ reverses the
  order of states and negates their momenta.
- _Monotonicity:_ extending a trajectory cannot decrease $C$; also,
  $C(gamma_(i:i)) = 0$.
- _Compressibility:_ the full trajectory and the segments obtained by removing
  either endpoint admit incrementally computable summaries of size $O(D)$,
  where $D$ is the dimension of the target.

Draw a positive random threshold $tau$ independently of the initial state, from
a continuous cumulative distribution function $F$. For a fixed cap $L_max$,
define

$ L = min{L_max, inf{j >= 1 : C(gamma_(0:j)) >= tau}}. $

The threshold makes it possible to compute the probability of selecting any
particular integration length, rather than demanding that the first stopping
time be identical under reversal.

= Detailed balance from a single trajectory

For $L < L_max$, monotonicity implies that the forward probability of selecting
length $L$ is

$ s_f = F(C(gamma_(0:L))) - F(C(gamma_(0:L-1))). $

Starting from $R z_L$, the reverse trajectory of length $L$ is exactly the
sequence of momentum-reversed states $(R z_L, dots, R z_0)$. Reversal invariance
therefore gives the reverse selection probability

$ s_b = F(C(gamma_(0:L))) - F(C(gamma_(1:L))). $

Only three evaluations of the functional are required: the full segment, the
segment without its last state, and the segment without its first state. These
need not be recomputed from stored trajectories if appropriate summaries are
maintained during integration.

The Metropolis--Hastings acceptance probability for the proposal $R z_L$ is

$ alpha(z_0, R z_L) = min(1, exp(H(z_0) - H(z_L)) s_b / s_f). $

At the cap, all thresholds that have not triggered termination earlier select
the capped length. The appropriate probabilities are instead

$ s_f = 1 - F(C(gamma_(0:L-1))), quad
  s_b = 1 - F(C(gamma_(1:L))). $

A selected length has positive forward probability almost surely. If its
reverse probability is zero, reject the proposal. In practice, the probability
ratio and the energy correction should be computed on the log scale.

== Justification

For a fixed $L$, write $s_L(z)$ for its selection probability starting from
$z$. Under the joint target $rho(z) prop exp(-H(z))$, the accepted probability
flux for the map $T_L$ is proportional to

$ min{rho(z) s_L(z), rho(T_L z) s_L(T_L z)}. $

This is symmetric under $T_L$, which is an involution with unit absolute
Jacobian determinant. Detailed balance holds separately for each accepted
length-specific move, and hence for their sum with the rejection probability.
Refreshing the momentum from $N(0,M)$ and retaining the resulting position
yields a position-space transition reversible with respect to $pi$.

The construction does not require $s_f = s_b$. It only requires evaluating both
probabilities from the same forward trajectory. This is the central result.

= Minimum coordinate-wise turning

The most developed stopping statistic accumulates the angle through which each
coordinate's Hamiltonian tangent turns. For clarity, take $M = I$ and define
$g(theta) = nabla U(theta)$. For coordinate $k$, write

$ w_k(z) = mat(p_k; -g_k(theta)). $

For each leapfrog edge $i$, choose a positive diagonal two-dimensional metric
$G_(i,k)$, identical for the forward and reversed edge. Define

$ a_(i,k) = arccos(
  (w_k(z_(i-1))^T G_(i,k) w_k(z_i)) /
  (sqrt(w_k(z_(i-1))^T G_(i,k) w_k(z_(i-1)))
  sqrt(w_k(z_i)^T G_(i,k) w_k(z_i)))) . $

The angle is nonnegative and reversal invariant: momentum reversal negates the
first component of the tangent, which is an isometry of a diagonal metric,
and exchanges the two endpoints. If a tangent vanishes, a symmetric convention
must be used, for example assigning zero turning to that edge.

Accumulate the coordinate-wise angles and take their minimum:

$ A_(L,k) = sum_(i=1)^L a_(i,k), quad
  C(gamma_(0:L)) = min_(1 <= k <= D) A_(L,k). $

The minimum is taken _after_ accumulating the angles. Unlike an aggregate angle
or a fixed positive quantile, this prevents a large number of fast coordinates
from obscuring an individual slow coordinate, insofar as turning measures its
speed of exploration.

Only three vectors of turning statistics are necessary: $bold(A)_L$,
$bold(a)_1$, and $bold(a)_L$. The segment statistics for the Hastings correction
are

$ C_0 = min_k A_(L,k), $
$ C_f = min_k (A_(L,k) - a_(L,k)), $
$ C_b = min_k (A_(L,k) - a_(1,k)). $

Thus $s_f = F(C_0)-F(C_f)$ and $s_b = F(C_0)-F(C_b)$, or the corresponding
survival probabilities at the cap. Computing these summaries requires $O(D)$
additional memory and arithmetic per leapfrog step, with no extra gradient
evaluations.

== Local diagonal secant scaling

For an independent Gaussian coordinate with variance $sigma_k^2$,

$ g_k(theta) = (theta_k - mu_k)/sigma_k^2. $

Scaling the tangent to

$ tilde(w)_k(z) = mat(p_k; -sigma_k g_k(theta)) $

makes it rotate at the constant angular frequency $omega_k = 1/sigma_k$ under
exact dynamics. The corresponding metric is $G_k = op("diag")(1,sigma_k^2)$.
The scale can be recovered without knowing the marginal variance in advance:

$ (g_k(theta_i)-g_k(theta_(i-1))) /
  (theta_(i,k)-theta_(i-1,k)) = 1/sigma_k^2, $

provided the displacement is nonzero. For general targets, the regularized
coordinate-wise estimate considered was

$ hat(kappa)_(i,k) = op("clip")(
  (Delta g_k Delta theta_k + eta^2 kappa_(0,k)) /
  ((Delta theta_k)^2 + eta^2),
  kappa_min, kappa_max), $

where $eta > 0$, $0 < kappa_min <= kappa_max$, and $kappa_(0,k)$ is a fixed
positive reference curvature. Set

$ G_(i,k) = op("diag")(1, 1/hat(kappa)_(i,k)). $

Both differences change sign under reversal, so the metric is invariant on each
edge. This metric affects only the stopping statistic, not the dynamics. The
momentum covariance may therefore remain fixed. For a fixed diagonal $M$, the
same construction can be applied after the canonical mass scaling
$q = M^(1/2) theta$, $r = M^(-1/2) p$.

For independent Gaussian coordinates and exact dynamics, with exact secant
scaling and a sufficiently small sampling interval to avoid angle aliasing,

$ A_k(t) = omega_k t, quad
  C(t) = t min_k omega_k = t / (max_k sigma_k). $

The stopping statistic increases at the frequency of the slowest coordinate.
Each edge contributes the same amount to its coordinate's sum, so the forward
and reverse length probabilities coincide. This exact cancellation is not
asserted for the regularized metric or general numerical dynamics.

== Random turning threshold

The last proposed threshold distribution was

$ tau ∼ op("Uniform")(0, pi). $

This avoids the shape and scale parameters of the earlier Gamma threshold.
Under exact Gaussian dynamics in continuous time, ignoring the cap, the
integration time satisfies

$ T ∼ op("Uniform")(0, pi/omega_min), quad omega_min = min_k omega_k. $

For a standardized coordinate $X_k$, let $Y_k$ denote the next draw. A
complete momentum refresh gives

$ Y_k = X_k cos(omega_k T) + P_k sin(omega_k T), $

where $P_k ∼ N(0,1)$ is independent of $X_k$ and $T$. At stationarity,
writing $r = omega_k/omega_min >= 1$, the lag-one correlations are

$ op("Corr")(X_k,Y_k) = sin(pi r)/(pi r), $
$ op("Corr")(X_k^2,Y_k^2) = 1/2 + sin(2 pi r)/(4 pi r). $

For the slowest coordinate these correlations are zero and one half,
respectively. For faster coordinates they remain bounded away from one. The
random threshold therefore helps avoid persistent resonances.

A bounded threshold also permits a zero reverse selection probability for
non-Gaussian trajectories. Its practical rejection rate was not established.
Discrete leapfrog steps and the maximum trajectory length change the exact
continuous-time correlation formulas above.

= Limitations of turning as an exploration statistic

Two distinct limitations arose in the numerical investigations.

First, gradient oscillation need not imply positional exploration. With
identity mass and the unscaled tangent, let $B(theta) = nabla^2 U(theta)$
be the Hessian. The instantaneous unsigned turning rate in the coordinate's
phase plane, wherever the tangent is nonzero, is

$ abs(dot(phi)_k) =
  abs(g_k^2 + p_k sum_j B_(k j) p_j) / (p_k^2 + g_k^2). $

The off-diagonal Hessian terms allow changes in other coordinates to generate
substantial turning in coordinate $k$ without significant movement in
$theta_k$. This was particularly problematic for the scale parameter of the
centered funnel. The local secant estimates can also be contaminated by these
cross-coordinate effects.

Second, repeated traversal of the same small Hamiltonian orbit increases the
accumulated angle without exploring new positions. Even the minimum
coordinate-wise turning statistic cannot distinguish repeated oscillation from
new positional exploration.

These are limitations of the stopping statistic, not failures of detailed
balance. The previous funnel experiments also identified restrictions imposed
by the Hamiltonian dynamics themselves. Reparameterization is now the preferred
approach to those energy traversal difficulties; changing when an orbit is
terminated cannot enlarge the region available to that orbit.

= Range-based alternatives

Additivity is not necessary for the randomized stopping construction. We also
considered monotonic statistics based on positional ranges rather than
accumulated angles.

== Position and gradient ranges

Define the coordinate-wise ranges along a segment $gamma$ by

$ R_k(gamma) = max_(z_i in gamma) theta_(i,k)
  - min_(z_i in gamma) theta_(i,k), $
$ R_(g,k)(gamma) = max_(z_i in gamma) g_k(theta_i)
  - min_(z_i in gamma) g_k(theta_i). $

Both can be maintained with running minima and maxima. Their product is
invariant under coordinate-wise changes of scale, motivating the statistic

$ C(gamma) = min_k sqrt(R_k(gamma) R_(g,k)(gamma)). $

For independent Gaussian coordinates,
$R_(g,k) = R_k/sigma_k^2$, so the statistic measures standardized positional
range without prior knowledge of marginal variance. Unlike accumulated turning,
repeated visits to the same region do not increase the positional range.

For a Gaussian coordinate, however, exact dynamics give

$ (theta_k(t)-mu_k)/sigma_k = r_k sin(omega_k t + phi_k), $

where, under stationary initialization with identity mass, $r_k^2$ has a
chi-squared distribution with two degrees of freedom. The largest possible
standardized positional range is $2r_k$. Consequently, in $D$ independent
Gaussian coordinates, the probability of eventual termination for a fixed
threshold $tau > 0$, under exact continuous dynamics and without a cap, is

$ op("Pr")(min_k 2r_k >= tau) = exp(-D tau^2/8). $

This is a small-amplitude pathology: in high dimensions, a single coordinate
with a sufficiently small orbit can prevent termination indefinitely. The cap
ensures finite cost but does not remove the underlying inefficiency.

== Orbit-normalized positional range

The proposed remedy was to normalize each positional range by the available
orbit amplitude. For an independent Gaussian with identity mass, the amplitude
in position units is

$ s_k = sqrt((theta_k-mu_k)^2 + sigma_k^2 p_k^2)
    = sqrt(sigma_k^4 g_k(theta)^2 + sigma_k^2 p_k^2). $

It is conserved along exact dynamics and can be estimated using the secant
scale. The corresponding statistic is

$ C(gamma) = min_k R_k(gamma)/s_k. $

For nonzero Gaussian orbit amplitudes, the maximum normalized range is two in
every coordinate. This removes the small-amplitude obstruction for thresholds
strictly between zero and two under exact continuous dynamics.

For general targets, $s_k$ need not be conserved. One can instead estimate it
from the first edge in the forward direction and the last edge, reversed, in
the reverse direction. Hold the respective estimates fixed within each
directional stopping rule. These define direction-specific monotonic
functionals $C^f$ and $C^b$, with $C^b$ evaluated on momentum-reversed segments.
The uncapped selection probabilities then become

$ s_f = F(C^f(gamma_(0:L))) - F(C^f(gamma_(0:L-1))), $
$ s_b = F(C^b(gamma_(0:L)^*)) - F(C^b(gamma_(1:L)^*)). $

The same Metropolis--Hastings acceptance rule applies even if the two
full-segment statistics differ. At the cap, use the respective survival probabilities.
Running extrema for the full, prefix, and suffix segments, together with the
first and last edges, suffice for this calculation in $O(D)$ memory. The
normalization must be positive, and a zero-amplitude or degenerate secant
estimate needs a specified fallback in an implementation.

The preliminary funnel experiments did not provide convincing evidence that
these range-based rules improved sampling efficiency over randomized-length
HMC.

= Current status and research direction

#table(
  columns: (1.3fr, 1.7fr),
  align: (left, left),
  inset: 7pt,
  stroke: 0.5pt + luma(200),
  table.header([*Stopping statistic*], [*Principal limitation*]),
  [Aggregate turning], [Fast coordinates can dominate termination.],
  [Minimum coordinate-wise turning], [Unscaled angles, gradient oscillation,
    and repeated traversal.],
  [Minimum turning with local secant scaling], [Cross-coordinate coupling
    contaminates the secant estimate.],
  [Position-gradient range], [Small-amplitude orbits can prevent termination.],
  [Orbit-normalized range], [Available orbit amplitude is difficult to estimate
    outside independent Gaussian targets.],
)

All five constructions admit a Hastings correction from one forward trajectory
using $O(D)$ memory. Minimum coordinate-wise turning with local diagonal secant
scaling is the most developed candidate; orbit-normalized range is the last
substantive alternative investigated. Neither has been established as a
consistently efficient replacement for NUTS.

Given the decision to address difficult target geometry through
reparameterization, it is natural to revisit dynamic stopping on
approximately Gaussian targets. The desired statistic should yield approximately
constant turning rates, small forward/reverse stopping asymmetry, and useful
behavior under departures from Gaussian geometry, preferably without separate
curvature learning.

The usual two-endpoint U-turn criterion is symmetric under trajectory reversal,
but its _first occurrence_ need not be symmetric. The randomized construction
shows that equality of first stopping times is unnecessary: what is necessary
is the ability to calculate their selection probabilities. This remains the
foundation for the next investigation.

*Open question:* Can we construct a U-turn-like stopping statistic whose forward
and reverse first-passage probabilities can both be calculated from a small
collection of running summaries of a single Hamiltonian trajectory?
