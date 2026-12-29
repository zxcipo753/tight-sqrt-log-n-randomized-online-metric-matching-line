# The Tight Randomized Competitive Ratio for Online Metric Matching on the Real Line

Qian Peng and Peiwei Wu · December 29, 2026 · v1.0.0  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
Repository · [tight-sqrt-log-n-randomized-online-metric-matching-line](https://github.com/zxcipo753/tight-sqrt-log-n-randomized-online-metric-matching-line)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Citation](CITATION.cff)

For every $n\ge 2$, the optimal randomized competitive ratio on the real line is $\Theta(\sqrt{\log n})$ against an oblivious adversary. Servers may coincide. Each request is matched immediately and irrevocably, with zero advice and no additive error.

Sections 2–6 prove a martingale lifting theorem on a grid. Sections 7–8 use minimax, transport and a single random shift to obtain an integral policy on arbitrary real coordinates. The prefix program is computable but potentially exponential. A polynomial-time online implementation at this ratio and the adaptive-adversary problem remain open here.

Section 9 adapts the [Peserico–Scquizzato lower bound](https://doi.org/10.1145/3594873) to every server count. Using extra servers early can make a dyadic round cheaper. The final requests cover the resulting deficit.

## Reproduction

From this directory, run the following commands with Python 3.9 or later and Tectonic. Check the distributed hashes before rebuilding the PDF, since the build timestamp can change its hash.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -B verify.py
tectonic main.tex
~~~

The verifier uses only the Python standard library with assertions enabled. It checks finite examples of the interpolation, barrier, drift, transport and rounding estimates. It computes exact dyadic expectations for 1, 3, 7 and 15 servers. It reproduces the 13-server example and checks the padding bounds for 2 through 8,190 servers, grouping cases by dyadic size and feasible counts. The general theorem rests on the paper's proofs.
