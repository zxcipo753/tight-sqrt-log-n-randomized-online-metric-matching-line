# Polynomial-Time Tight $\Theta(\sqrt{\log n})$-Competitive Randomized Online Metric Matching on the Real Line

Qian Peng and Peiwei Wu · December 29, 2026 · **v1.1.1**

Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
[Paper](main.pdf) · [LaTeX](main.tex) · [Reference implementation](verify.py) · [Citation](CITATION.cff)  
[Repository](https://github.com/zxcipo753/tight-sqrt-log-n-randomized-online-metric-matching-line) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25750842)

For $n\ge2$ known unit servers on the real line, put $h=\lceil\log_2 n\rceil$. The optimal randomized competitive ratio against an oblivious adversary satisfies

$$
\frac{\sqrt{\lfloor\log_2(n+1)\rfloor}}{18}
\le \rho_n \le
\min\{42000\sqrt h,\ 84h^{7/8},\ 64h^{9/10}\}.
$$

One policy achieves the three upper bounds, including on shorter fixed prefixes. Coincident servers keep distinct labels. Each request takes one unused label immediately, with no advice, lookahead, reassignment or additive cost term.

## Running time and proof

The upper bound has a polynomial-time implementation. Its worst-case cost per arrival, including private replays, is $O(n^5\log^7(2n))$ exact arithmetic operations and comparisons, including integer division for dyadic rounding. For rational coordinates the bit complexity is polynomial in $n$ and the input bit length.

Section 2 and Appendices A–E give the grid martingale theorem, its proof and the prefix program. Sections 3–5 replace enumeration of possible futures with an affine price inequality on the observed prefix. The backwards recovery of response weights specializes [Nemirovski, Onn and Rothblum, §4.3, Algorithm 4.2](https://doi.org/10.1287/moor.1090.0427). Sections 6–8 give the grid reduction, transport, integral assignments and work analysis. Section 9 extends the [Peserico–Scquizzato lower bound](https://doi.org/10.1145/3594873) to every server count by charging early use of the extra servers to the final requests.

## Stage 1 Lean 4 proofs

The release attachment `LineMatch-lean4-stage1-v111.tar.gz` contains a partial formalization. It proves the lower bound for every $n\ge2$, all three upper bounds for $2\le n\le32$ on every fixed prefix, and a general $O(\log^2 n)$ prefix bound using finitely many fair bits. Lemma 4 is the only numbered result proved in full. Its centerpoint proof bounds adaptive calls. The matrix circuits count forward updates and reverse projections given the normals and terminal direction.

The general square-root upper bound, the unrestricted lifts in Theorem 2 and Lemma 3, the complete per-arrival work bound and polynomial bit complexity remain open in Lean. The bundle's `SCOPE.md` gives the exact hypotheses and describes the differences between the formal and paper proofs.

Place the attachment next to `main.tex` and extract into an empty directory. The archive places the project files directly at its root.

```sh
mkdir LineMatch-stage1
tar -xzf LineMatch-lean4-stage1-v111.tar.gz -C LineMatch-stage1
(cd LineMatch-stage1 && shasum -a 256 -c SHA256SUMS && python3 -I -B check_scope.py ../main.tex)
```

This checks the stored evidence and the manuscript. The two archived replays refer to the original [source commit](https://github.com/zxcipo753/tight-sqrt-log-n-randomized-online-metric-matching-line/commit/29d267cff8b6e67c9a264dfb603a4a504ffdbed0). The checker accepts the exact source of either release and verifies all four unchanged statements. Instructions for a fresh replay are in the extracted `README.md`.

## Using the online policy

Run this example from the directory containing `verify.py` with Python 3.9 or later. Use integers or `fractions.Fraction` for coordinates. Each call returns a zero-based index into the original server list.

```python
from verify import Matching

policy = Matching([0, 0, 2, 5])
labels = [policy.arrive(x) for x in [0, 1, 5, 0]]
assert sorted(labels) == [0, 1, 2, 3]
```

The selector uses a growing optimal prefix injection for $h\le5$, a binary partition for $6\le h\le2^{24}$ and the affine policy above that threshold. The crossover is theoretical. Direct tests use `AffineGrid` to exercise the affine policy at small sizes. The reference code favors exact checks and uses coordinatewise integer square roots. The operation bound in Section 8 uses one shared scalar bisection per ellipsoid update.

## Reproduction

The verifier uses the Python standard library with assertions enabled. Check the distributed hashes before rebuilding. The release build fixes the PDF timestamp to midnight UTC on December 29, 2026.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B verify.py
TZ=UTC SOURCE_DATE_EPOCH=1798502400 tectonic main.tex
```

The suite checks finite martingale histories, barrier and drift inequalities, affine states, price responses, central cuts, backwards mixtures, compression, binary shifts, replays and label rounding. It includes a synthetic 127-request state and a separate run from initialization with sites $(0,1,3)$, supply $(132,0,0)$ and 132 requests at site 1. The latter checks deletion at arrival 128 and fractional price scores on arrivals 129–132. It also computes exact dyadic expectations for 1, 3, 7 and 15 servers, reproduces the 13-server padding example, and checks the padding inequalities for every size from 2 through 8,190. The universal bounds and bit-complexity analysis are proved in the paper.
