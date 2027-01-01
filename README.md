# The Optimal Competitive Ratio for Randomized Online Matching on the Line

Qian Peng and Peiwei Wu · First released December 29, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript source](main.tex) · [Reference implementation](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/tight-sqrt-log-n-randomized-online-metric-matching-line)

First released on December 29, 2026 ([published predecessor](https://doi.org/10.5281/zenodo.25758166); [all editions](https://doi.org/10.5281/zenodo.25750842)). The December 30, 2026 expansion adds the fixed-placement entropy characterization, the matching converse for martingale lifting, and the faster polynomial-time implementation.

## Result

An algorithm knows the positions of $n$ labeled servers at $a$ sites on the real line. It must assign each request an unused label immediately and irrevocably, without advice or lookahead. Against an oblivious adversary, the optimal randomized competitive ratio is $\Theta(\sqrt{\log n})$ in the worst case for $n\ge2$. Our polynomial-time algorithm gives the expected guarantee on each fixed prefix without additive loss.

In each interval with distinct server endpoints, divide the lengths of the consecutive gaps by the length of the interval. Write $H$ for the largest base-two entropy of these proportions, or zero for a singleton. For $a\ge2$ the optimal ratio for this configuration satisfies

$$
\max\{2,\sqrt{H}/34\}\le \rho(S)\le 85\,000\,000\sqrt{1+H}.
$$

Equal spacing gives logarithmic entropy. Successive powers of two give bounded entropy. For every fixed positive capacity vector, the worst ratio over site positions is $\Theta(\sqrt{\log a})$. With all labels at one site every assignment has optimal cost.

Theorem 1 and Section 7 give explicit bounds in $a$ and $n$. The policy uses at most $4\lceil\log_2 n\rceil+53$ independent fair bits in total. Its worst-case work per arrival, including initialization, is $O((a^4+n^2)\log(2n))$ exact arithmetic operations and comparisons, including integer division for dyadic rounding. The bit cost is polynomial for rational coordinates with explicitly listed labels.

Theorem 2 gives the same entropy dependence for the spatial Lipschitz loss of martingale lifting. Sections 3 and 4 turn affine lifts into online decisions and prove the geometric estimates. Sections 5–7 handle changes of scale, irrevocable rounding and the choice of policy. Section 8 exchanges the masses of sibling intervals to prove the lower bound for arbitrary placements and sharpens the [Peserico–Scquizzato construction](https://doi.org/10.1145/3594873) for equal spacing. Section 9 analyzes computation. Appendix A proves the mixing lemma by adapting a certificate of [Nemirovski, Onn and Rothblum](https://doi.org/10.1287/moor.1090.0427).

## Running the reference code

Use Python 3.9 or later with assertions enabled. Inputs are integers or fractions. Each call returns a zero-based label in the original list.

~~~python
from verify import Matching

policy = Matching([0, 0, 2, 5])
labels = [policy.arrive(x) for x in [0, 1, 5, 0]]
assert sorted(labels) == [0, 1, 2, 3]
~~~

The selector compares the deterministic prefix bound, the shifted binary partition bound and the affine bound before serving the first request. Binary computations share a partition offset and privately replay a prefix when a budget starts. Affine computations start from an optimal injection of that prefix. The affine crossover is theoretical. The implementation favors transparent exact checks and uses coordinatewise integer square roots. The shared Newton approximation of Section 9 is tested separately.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B verify.py
~~~

The standard-library checks cover finite examples of drift, mergers, martingale identities, affine mixing, budget changes and label rounding. They compare the exchanged distributions with exact dynamic programs on nonuniform gaps and check the dyadic lower bounds using cut distributions. A separate 132-request grid test with supply $(132,0,0)$ at sites $0,1,3$ checks an active-site deletion and the next four price responses. The ordinary real-coordinate algorithm uses only rounded supply sites. The general inequalities, asymptotics and complexity estimates are analytic.
