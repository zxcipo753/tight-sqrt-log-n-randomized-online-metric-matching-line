# Polynomial-Time Tight $\Theta(\sqrt{\log n})$-Competitive Randomized Online Metric Matching on the Real Line

Qian Peng and Peiwei Wu · First released December 29, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript source](main.tex) · [Reference implementation](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/tight-sqrt-log-n-randomized-online-metric-matching-line)

This directory contains the **unreleased 2.0.0 source revision** of December 30, 2026. The [published predecessor](https://doi.org/10.5281/zenodo.25758166) and [all editions](https://doi.org/10.5281/zenodo.25750842) identify the publication history. The predecessor's PDF describes the earlier results. This revision adds a characterization for each fixed placement, a matching converse for martingale lifting and a faster implementation.

## Result

Fix a known list $S$ of $n$ server labels at $a$ distinct positions on the line. Each request takes one unused label immediately and irrevocably. The input is fixed independently of the random bits. There is no advice, lookahead, reassignment or additive allowance. The upper bounds hold in expectation on every fixed prefix.

In each interval with distinct server endpoints, divide the lengths of the consecutive gaps by the length of the interval. Write $H$ for the largest base-two entropy of these proportions, or zero for a singleton. For $a\ge2$ the optimal ratio for this configuration satisfies

$$
\max\{2,\sqrt{H}/34\}\le \rho(S)\le 85\,000\,000\sqrt{1+H}.
$$

Equal spacing gives logarithmic entropy. Successive powers of two give bounded entropy. For every fixed positive capacity vector, the worst ratio over site positions is $\Theta(\sqrt{\log a})$. With all labels at one site every assignment has optimal cost.

Theorem 1 gives explicit bounds in $a$ and $n$. The policy uses at most $4\lceil\log_2 n\rceil+53$ independent fair bits in total. Its worst-case work per arrival, including initialization, is $O((a^4+n^2)\log(2n))$ exact arithmetic operations and comparisons, including integer division for dyadic rounding. The bit cost is polynomial for rational coordinates with explicitly listed labels.

Theorem 2 gives the same entropy dependence for the spatial Lipschitz loss of martingale lifting. Sections 3–5 construct and mix affine responses, using a reverse certificate adapted from [Nemirovski, Onn and Rothblum](https://doi.org/10.1287/moor.1090.0427). Sections 6–8 handle changes of scale, irreversible assignments and computation. Section 9 exchanges the two child masses in an interval tree for arbitrary sites. A separate calculation sharpens the [Peserico–Scquizzato construction](https://doi.org/10.1145/3594873) for equal spacing.

## Running the reference code

Use Python 3.9 or later with assertions enabled. Inputs are integers or fractions. Each call returns a zero-based label in the original list.

~~~python
from verify import Matching

policy = Matching([0, 0, 2, 5])
labels = [policy.arrive(x) for x in [0, 1, 5, 0]]
assert sorted(labels) == [0, 1, 2, 3]
~~~

The selector compares the deterministic prefix bound, the shifted binary partition bound and the affine bound before serving the first request. Binary computations share a partition offset and privately replay a prefix when a budget starts. Affine computations start from an optimal injection of that prefix. The affine crossover is theoretical. The implementation favors transparent exact checks and uses coordinatewise integer square roots. The shared Newton approximation of Section 8 is tested separately.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B verify.py
~~~

The standard-library checks cover finite examples of drift, mergers, martingale identities, affine mixing, budget changes and label rounding. They compare the exchanged distributions with exact dynamic programs on nonuniform gaps and check the dyadic lower bounds using cut distributions. A separate grid test includes sites with zero supply to exercise an active-site deletion. The general inequalities, asymptotics and complexity estimates are analytic.

## Partial Lean 4 formalization

The [Stage 1 archive](LineMatch-lean4-stage1.tar.gz) includes the original proof sources, export and two recorded replays under `replay/`. Its top-level scope ledger in `verification.json` maps those results to the current manuscript. Lemma 4 is the only numbered statement covered in full, in the adaptive oracle-call model. Its formal proof uses centerpoints. The archive also establishes an earlier $\sqrt{\lfloor\log_2(n+1)\rfloor}/18$ lower bound, a deterministic prefix bound, a general finite-seed logarithm-squared prefix bound and selected arithmetic circuits on supplied inputs.

The fixed-configuration characterization, the unrestricted lift, the simultaneous bounds of Theorem 1, the end-to-end operation and bit counts and the total randomness bound remain outside the formal proof. The old circuit uses bisection. The current ledger records the differences. To check the stored evidence, extract into an empty directory and run

~~~sh
mkdir LineMatch-stage1
tar -xzf LineMatch-lean4-stage1.tar.gz -C LineMatch-stage1
(cd LineMatch-stage1 && shasum -a 256 -c SHA256SUMS && python3 -I -B check_scope.py ../main.tex)
~~~

The check verifies the source pins, the result inventory, the printed types and the export against the stored records. Instructions for a new proof replay are in `replay/README.md` inside the archive.
