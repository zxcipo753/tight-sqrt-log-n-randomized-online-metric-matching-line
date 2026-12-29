#!/usr/bin/env python3
"""Exact finite checks and readable reference routines for online metric matching on the real line.

Run python3 verify.py. Matching(servers).arrive(x) returns a zero-based label.
Use integers or Fraction for real coordinates. The reference favors checks
and simple data structures over the optimized work count in the proof.
"""
import itertools
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from fractions import Fraction as F
from math import isqrt, factorial
from random import Random, SystemRandom

if not __debug__:
    raise SystemExit("Run without -O to enable assertions")


# Unit-grid martingales, transport and the all-size lower bound.
GRID_K = 10**9
GRID_B = 10**5 * GRID_K
GRID_A = 100 * GRID_B**2
ZERO, ONE = Q(0), Q(1)


def grid_bound(m):
    return 1000 * GRID_B * (1 + isqrt(m.bit_length() - 1))


def theta(e, a, length):
    # Unit edge [e,e+1] evaluated at its midpoint.
    t = Q(2 * (e-a) + 1, 2 * length)
    return max(ZERO, min(ONE, 128*t - 1, 127 - 128*t))


def tv(vec):
    return abs(vec[0]) + sum(abs(a-b) for a, b in zip(vec, vec[1:])) + abs(vec[-1])


def grid_constants():
    assert Q(1, 9) - Q(1, 32) - Q(1, 128) >= Q(1, 16)
    assert 2 * Q(1, 7) + 16 * Q(5, 112) == 1
    assert 5*GRID_K > 112*(10**6+128)
    assert (10**6+1)*(GRID_K+1)+GRID_B <= 12*GRID_B
    assert (16+8+8192)*(GRID_K+1) <= GRID_B
    assert 2*(1+GRID_A)*128 <= (1000*GRID_B)**2
    assert 1-2*Q(1, 8)-Q(1, 64) >= Q(1, 2)
    assert 2*1024 + 8*129 <= 4096
    assert 1100*128 + 512 + 129 + 1 + 129 + 1 <= 10**6
    def affine_mass(b):
        return [(0,1-Q(1,b)),(b,Q(1,b))]
    for k in range(1,32):
        assert dist(affine_mass(2**k), affine_mass(2**(k+1))) == 1
    count = 0
    for length in list(range(1, 74)) + [96, 127, 128, 129, 248, 255, 256, 257, 511]:
        t = [theta(i, 0, length) for i in range(length)]
        assert tv(t) <= 2
        for i in range(length+1):
            if 9*i <= 8*length:
                assert sum(t[i:]) - Q(length, 128) >= Q(length, 16)
            if i*128 <= length:
                assert sum(t[:i]) == 0
        for d in {1, 2, 5, length//3, length-1}:
            if d <= 0:
                continue
            for left in {0, d//2, d}:
                diff = [theta(i, -left, length+d) - theta(i, 0, length)
                        for i in range(-left, length+d-left)]
                assert tv(diff)*length <= 1024*d
                assert sum(map(abs, diff)) <= 129*d
                count += 1
    print("Constants and sampled taper enlargements passed", count)


def dist(mu, nu):
    """W1 by sorted two-pointer transport of probability atoms."""
    a, b = [list(v) for v in mu], [list(v) for v in nu]
    cost = ZERO
    while a and b:
        z = min(a[-1][1], b[-1][1])
        cost += z*abs(a[-1][0]-b[-1][0])
        for p in (a, b):
            p[-1][1] -= z
            if not p[-1][1]:
                p.pop()
    assert not (a or b)
    return cost


def value(mu, f):
    return sum(t*f[i] for i, t in mu)


def slopes(g):
    return [b-a for a, b in zip(g, g[1:])]


class MartingaleLift:
    """Selected branches of actual binary supermartingales, compressed in time.

    At each complete cycle the current f is zero, the chosen child is zero,
    its sibling is -2d, and both have probability 1/2. A long run without a
    deletion repeats exactly the same linear update. The last cycle is split
    off so that the innovation uses the new, post-deletion interpolation.
    """
    def __init__(self, m):
        self.m = m
        self.M = grid_bound(m)
        self.grid = range(m+1)
        self.active = list(self.grid)
        self.g = [ZERO]*(m+1)
        self.sig = [ZERO]*m
        self.pay = [ZERO]*(m+1)
        self.move = [ZERO]*(m+1)
        self.probs = [((i, ONE),) for i in self.grid]
        self.cycles = 0
        self.deletions = 0

    def kernels(self):
        p = [None]*(self.m+1)
        for x in self.grid:
            if x <= self.active[0]:
                p[x] = ((self.active[0], ONE),)
            if x >= self.active[-1]:
                p[x] = ((self.active[-1], ONE),)
        for a, b in zip(self.active, self.active[1:]):
            length = b-a
            w = [1 - (s/self.M)**2 for s in self.sig[a:b]]
            assert min(w) > 0 and sum(w) >= Q(127*length, 128)
            num = [w[e-a]*theta(e, a, length) for e in range(a,b)]
            norm = sum(num)
            assert norm >= Q(length, 2)
            cum = ZERO
            for x in range(a,b+1):
                right = cum/norm
                p[x] = tuple((i,t) for i,t in [(a, 1-right), (b,right)] if t)
                if x-a <= 8*(b-x):
                    assert 1-right >= Q(1, 16)
                if b-x <= 8*(x-a):
                    assert right >= Q(1, 16)
                if x < b:
                    cum += num[x-a]
        return p

    def check(self, f):
        s = slopes(self.g)
        assert max(map(abs, s)) < self.M
        for x in self.grid:
            D = min(abs(x-i) for i in self.active)
            assert self.move[x] <= 10**6*D
            assert 112*self.pay[x] >= 5*GRID_K*D
            assert self.g[x] >= f[x]
            assert abs(self.g[x]-value(self.probs[x], self.g)) <= (GRID_K+1)*self.move[x]
            assert self.g[x] - value(self.probs[x], f) >= self.pay[x] - self.move[x]
        for a,b in zip(self.active, self.active[1:]):
            assert abs((self.g[b]-f[b])-(self.g[a]-f[a])) <= GRID_K*(b-a)
            v = [(s[e]-self.sig[e])/(1-(self.sig[e]/self.M)**2) for e in range(a,b)]
            assert tv(v) <= GRID_B
            assert abs(sum(u*z for u,z in zip(self.sig[a:b],v))) <= 12*GRID_B**2*(b-a)
            assert sum(u*u for u in s[a:b]) <= 2*(1+(b-a).bit_length()*GRID_A)*(b-a)

    def run(self, inc):
        # Every active slack is incremented by inc[i] over the run.
        assert set(inc) <= set(self.active) and min(inc.values()) >= 0
        n = max(1, 2*max(inc.values()))
        assert isinstance(n, int)
        d = [Q(inc.get(i,0),n) for i in self.grid]
        assert max(map(abs, slopes(d))) <= Q(1,2)
        for a,b in zip(self.active, self.active[1:]):
            u = self.g[a]-self.g[b]
            assert abs(u) < GRID_K*(b-a)
            assert abs(u + n*(d[a]-d[b])) <= GRID_K*(b-a)
        for x, p in enumerate(self.probs):
            v = value(p,d)
            self.pay[x] += n*v
            self.g[x] += (n-1)*v
        old_h = {a:self.g[a]+d[a] for a in self.active}
        while True:
            target = next((a if old_h[a]>old_h[b] else b
                           for a,b in zip(self.active, self.active[1:])
                           if abs(old_h[a]-old_h[b]) == GRID_K*(b-a)), None)
            if target is None:
                break
            ix = self.active.index(target)
            if 0 < ix < len(self.active)-1:
                a,b = self.active[ix-1], self.active[ix+1]
                for i,j in ((a,target),(target,b)):
                    if (j-i).bit_length() < (b-a).bit_length():
                        self.sig[i:j] = slopes(self.g[i:j+1])
            self.active.remove(target)
            self.deletions += 1
            new = self.kernels()
            for x in self.grid:
                self.move[x] += dist(self.probs[x],new[x])
            self.probs = new
            self.check([-v for v in d])
        g0 = self.g[:]
        jump = [value(p,d) for p in self.probs]
        for sign in [-1,1]:
            self.g = [a+sign*b for a,b in zip(g0,jump)]
            self.check([(sign-1)*z for z in d])
        self.cycles += n

    def drop(self,x):
        delta = min(abs(x-y) for y in self.active if y != x)
        assert self.g[x] == 0
        self.run({x:GRID_K*delta})


def lifting():
    branches = drops = cycles = 0
    def record(lift):
        nonlocal branches, drops, cycles
        branches += 1
        drops += lift.deletions
        cycles += lift.cycles
    for perm in permutations(range(5)):
        lift = MartingaleLift(4)
        for x in perm[:-1]:
            lift.drop(x)
        record(lift)
    rng = Random(710)
    for m in [9, 12]:
        orders = [list(range(1,m)), sorted(range(1,m), key=lambda i:i & -i)]
        rnd = list(range(1,m))
        rng.shuffle(rnd)
        orders.append(rnd)
        for order in orders:
            lift = MartingaleLift(m)
            for x in order:
                lift.drop(x)
            lift.drop(m)
            record(lift)
    # Adjacent ties, sweeping each slope direction under the same tie rule.
    for m in [7, 18, 32]:
        for sign in [1,-1]:
            lift = MartingaleLift(m)
            lift.run({i:GRID_K*(i if sign>0 else m-i) for i in lift.grid})
            assert len(lift.active)==1
            record(lift)
    # Move the left endpoint far from x=12, then give it an unpaid
    # increment while the right endpoint is still close. Use both orderings.
    for flip in [False,True]:
        lift = MartingaleLift(24)
        pos = lambda i: 24-i if flip else i
        lift.run({pos(i):GRID_K*min(i,13-i) for i in range(1,13)})
        assert sorted(lift.active)==sorted([pos(0)]+[pos(i) for i in range(13,25)])
        lift.run({pos(0):5*GRID_K,pos(13):GRID_K//4})
        lift.run({pos(13):GRID_K-GRID_K//4})
        lift.run({pos(i):GRID_K*(24-i) for i in range(14,24)})
        assert sorted(lift.active) == [0,24]
        record(lift)
    print("Lifting histories, deletions, compressed cycles passed", branches, drops, cycles)


def deletion_and_rounding():
    # Each original label has three atoms. Check all possible contiguous
    # deletion histories and all phase cells of the uniform shift.
    histories = 0
    n, den = 4, 3
    coords = [-2, 0, 0, 5]
    for sizes in product(*(range(k*den-den+1) for k in range(n,0,-1))):
        pool = list(range(n*den))
        chosen = [[] for _ in range(den)]
        for t,start in enumerate(sizes):
            unit = pool[start:start+den]
            r = [1,-3,2,0][t]
            costs = []
            for phase in range(den):
                at = start + (phase-start)%den
                atom = pool[at]
                assert atom % den == phase
                chosen[phase].append(atom//den)
                costs.append(abs(coords[atom//den]-r))
            assert sum(costs) == sum(abs(coords[z//den]-r) for z in unit)
            del pool[start:start+den]
        assert all(sorted(c)==list(range(n)) for c in chosen)
        histories += 1
    # Exhaust all one-step couplings on this denominator with two requests
    # left. Increasing-order coupling is optimal on the line.
    cases = 0
    from itertools import combinations_with_replacement as multisets
    pools = list(multisets([-2,0,4],2*den))
    def w(x,y):
        return sum(abs(a-b) for a,b in zip(x,y))
    for virt in pools:
        for real in pools:
            before = w(virt,real)
            for ids in combinations(range(2*den),den):
                for r in [-3,-1,0,2,5]:
                    cut = bisect_right(real, r)
                    left = sum(i<cut for i in ids)
                    start = cut-left
                    y = real[start:start+den]
                    remain = real[:start]+real[start+den:]
                    other = tuple(virt[i] for i in range(2*den) if i not in ids)
                    assert sum(abs(z-r) for z in y) + w(remain,other) <= (
                        before + sum(abs(virt[i]-r) for i in ids))
                    cases += 1
    print("Rounding histories and coupling inequalities passed", histories,cases)


def lower():
    for k in range(1,5):
        n = 2**k
        servers = tuple(range(2,2*n,2))
        rounds = [tuple(range(2*j+1,2*(j+2**i),2))
                  for i in range(1,k+1) for j in range(0,n,2**i)]
        # All coordinates are doubled in these arrays.
        @lru_cache(None)
        def best(free):
            if not free:
                return ZERO
            law = rounds[len(servers)-len(free)]
            return sum(min(Q(abs(r-s),2)+best(free[:j]+free[j+1:])
                           for j,s in enumerate(free)) for r in law) / len(law)
        online = best(servers)
        opt = ZERO
        for x in range(2*n):
            # Exact Poisson-binomial distribution of the count across this cut.
            probs = [ONE]
            for row in rounds:
                p = Q(sum(r<=x for r in row),len(row))
                probs = [(1-p)*a+p*b for a,b in zip(probs+[ZERO],[ZERO]+probs)]
            left = sum(s<=x for s in servers)
            opt += sum(abs(i-left)*v for i,v in enumerate(probs))/2
        if k <= 3:
            total = count = 0
            for rs in product(*rounds):
                total += sum(abs(x-y) for x,y in zip(servers,sorted(rs)))
                count += 1
            assert opt == Q(total,2*count)
        assert online >= opt > 0 and 12*online >= k*n
        assert max(ZERO,opt/n-1)**2 * 4 <= k
        print("Servers, optimal online expectation, offline expectation",n-1,online,opt)


def early_padding_example():
    """All eight possible last dyadic requests, with six early padding uses."""
    n, N = 13, 8
    original = list(range(1, N))
    padding = [2*N] * (n - len(original))
    for L in (2, 4):
        for _ in range(0, N, L):
            # The choice ignores the draw, so this is the same on every history.
            used = padding.pop()
            assert used == 16
    assert not padding and len(original) == 7
    qj = n - (N-1)
    assert len(original) == 2*N//N - 1 + qj
    assert 1 + len(original) == 8 > 3
    costs = []
    for i in range(N):
        r = Q(2*i+1, 2)
        chosen = min(original, key=lambda s: abs(r-s))
        costs.append(abs(r-chosen))
        remaining = [s for s in original if s != chosen]
        assert len(remaining) == qj
        assert all(2*N-s >= N+1 for s in remaining)
    assert costs == [Q(1, 2)] * N
    mean = sum(costs)/N
    assert mean == Q(1, 2) < Q(N, 12) == Q(2, 3)
    assert mean >= Q(N*N, 4*N*(3+qj)) >= Q(N, 12) - Q(N*qj, 36)
    print("Early padding n=13, N=8: final dyadic mean", mean,
          "< unadjusted", Q(N, 12), "on all eight draws")


def padded_lower(max_k=12):
    """Exact Section 9 bounds, sharing identical cases between server counts."""
    cases = sizes = totals = 0
    for k in range(1, max_k+1):
        N = 1 << k
        lengths = [1 << j for j in range(1, k+1)]
        assert sum(lengths) == 2*N-2
        # For fixed N, the only effect of n is the cap n-(N-1) on q_j
        # and q. Check the union of all feasible counts once per N.
        previous = 0
        for L in lengths:
            intervals = N//L
            assert previous == N - 2*intervals
            for qj in range(previous+1):
                left = (N-1) - (previous-qj)
                assert left == 2*intervals-1+qj
                pieces = intervals+left
                assert pieces == 3*intervals-1+qj
                frozen = Q(N*N, 4*L*pieces)
                relaxed = Q(N*N, 4*L*(3*intervals+qj))
                x = Q(L*qj, 3*N)
                assert frozen >= relaxed == Q(N, 12)/(1+x)
                assert relaxed >= Q(N, 12)*(1-x) == Q(N, 12)-Q(L*qj, 36)
                cases += 1
            previous += intervals
        assert previous == N-1

        # After taking expectations one may sum the linear deficits.
        # At fixed final q the earliest possible uses maximize every q_j
        # simultaneously. Check this envelope and the coarser bound using q.
        base = Q(k*N, 12)
        worst = []
        for q in range(N):
            spent = loss36 = 0
            for L in lengths:
                assert spent == min(q, N-2*N//L)
                loss36 += L*spent
                spent += min(q-spent, N//L)
            assert spent == q
            deficit = Q(loss36, 36)
            coarse = Q((N-1)*q, 18)
            assert deficit <= Q(sum(lengths)*q, 36) == coarse
            cheapest_crossing = 2*N-(N-1)
            assert cheapest_crossing == N+1
            assert coarse <= cheapest_crossing*q
            certified = base-coarse+cheapest_crossing*q
            worst.append(min(worst[-1], certified) if worst else certified)
            totals += 1

        for n in range(max(2, N-1), 2*N-1):
            assert (n+1).bit_length()-1 == k
            extras = n-(N-1)
            assert 0 <= extras <= N-1
            # worst[extras] minimizes the certified bound over all q <= extras.
            assert worst[extras] >= base
            for q in range(extras+1):
                free_originals = (N-1) - (previous-q)
                free_extras = extras-q
                assert n-previous-free_extras == free_originals == q
            # 18*base >= sqrt(k)*N*(1+sqrt(k)/2), without floating point.
            residual = 18*base - Q(N*k, 2)
            assert residual >= 0 and residual**2 >= k*N*N
            sizes += 1
    assert sizes == (1 << (max_k+1))-3
    print("Padding sizes 2 through", (1 << (max_k+1))-2,
          "round/count inequalities", cases, "final counts", totals)


def extreme_slopes():
    # Verify the rational parts of the grid barrier estimate even arbitrarily near the singularity.
    # The logarithm and Taylor integration remain analytical.
    tests = 0
    for m in [1, 2, 3, 128, 10**10]:
        M = grid_bound(m)
        for den in [1, 2, 13, 10**40, 10**120]:
            for sign,u,t in product([-1,1], [-GRID_B,-1,0,1,GRID_B], [ZERO,Q(1,7),Q(1,2),ONE]):
                s = sign*M*(1-Q(1,den))
                w = 1-(s/M)**2
                z = s+t*w*u
                wz = 1-(z/M)**2
                assert abs(z)<M and wz>=w/2
                assert (1+(z/M)**2)*w*w <= 8*wz*wz
                tests += 1
    print("Rational barrier tests passed",tests)


def cap_game(D=16):
    # A finite two-sided model for the grid drift estimate. Distances and capped
    # values are integral in [0,D]. Compare all one-unit drift moves and
    # arbitrary single-side deletion jumps preserving the capped minimum.
    # Every move increases the sum of the four coordinates, so dynamic
    # programming is exact. The pair (0,0) is allowed to split early here.
    start = (0,0,0,0)
    costs = {start:0}
    def add(l,r,p,q,c):
        if l<=p<=D and r<=q<=D and p-q<=2*l and q-p<=2*r:
            key = (l,r,p,q)
            if c<costs.get(key,10**6):
                costs[key]=c
    for l in range(D+1):
        for r in range(D+1):
            for p in range(l,D+1):
                for q in range(r,D+1):
                    c = costs.get((l,r,p,q))
                    if c is None:
                        continue
                    if min(p,q)==D:
                        assert 7*c >= 5*D
                    add(l,r,p+1,q,c+(l<=8*r))
                    add(l,r,p,q+1,c+(r<=8*l))
                    for a in range(l+1,D+1):
                        for t in range(max(p,a),min(D,p+2*(a-l))+1):
                            if min(t,q)==min(p,q):
                                add(a,r,t,q,c)
                    for b in range(r+1,D+1):
                        for t in range(max(q,b),min(D,q+2*(b-r))+1):
                            if min(p,t)==min(p,q):
                                add(l,b,p,t,c)
    assert (D,D,D,D) in costs
    print("Capped two-side states, minimum final paid amount and cap",len(costs),costs[D,D,D,D],D)


def test_martingales_and_lower_bound():
    grid_constants()
    extreme_slopes()
    cap_game()
    lifting()
    deletion_and_rounding()
    lower()
    early_padding_example()
    padded_lower()


# Sparse affine lift and the online selector.
Z, O = F(0), F(1)
K, k, tau, lam, c = 255, 256, F(1, 32), F(33, 32), F(29, 32)
stats = Counter()


def logceil(x):
    return (x - 1).bit_length()


def pow2(x):
    return 1 << logceil(x)


def bound(n):
    return k * max(12288, 80 * (1 + isqrt(2 * logceil(n) + 24)))


def dot(x, y):
    return sum((a*b for a, b in zip(x, y)), Z)


def sub(x, y):
    return [a-b for a, b in zip(x, y)]


def down(x, q):
    return F((x*q)//1, q)


def pairs(x):
    return zip(x, x[1:])


def price(X, slopes):
    f = [Z]
    for a, (x, y) in zip(slopes, pairs(X)):
        f.append(f[-1] + a*(y-x))
    return f


def coefs(X, mass):
    # Linear coefficient in slope variables, with the left price normalized.
    tail = sum(mass)
    out = []
    for amount, (x, y) in zip(mass, pairs(X)):
        tail -= amount
        out.append(tail*(y-x))
    return out


def cost(X, y, r):
    return sum((a * abs(x-r) for a, x in zip(y, X)), Z)


def W(X, a, b):
    assert sum(a) == sum(b)
    return sum(map(abs, coefs(X, sub(a, b))), Z)


def constants():
    assert lam**23 > 2 and (1-F(1,1024))**23 >= F(1,2)
    assert F(8*23,6400)+F(1,4096) < tau
    u = F(228,100)
    assert 2*lam/c < u
    assert 2*u/12288 + F(1,4096*bound(2)) < F(1,2048)
    assert 2*u/12288 + (u/12288)**2 < F(1,1024)
    assert sum(F(7,2)**j / factorial(j) for j in range(12)) > 30
    assert 2*(1+lam/c*(F(7,2)+2+F(33*32,2048))) < 16
    last = paid = Z
    for b in (8,6,5,4):
        q = (F(33,b+1)-3)/29
        paid += (q-last)*(1-F(2,b-1))
        last = q
    assert paid == F(9,140) and K*paid > 16
    assert F(501,2000)*(4*u/12288+(u/12288)**2) < F(1,1000)
    assert F(501,500) < F(101,100)
    assert F(101,100)*tau + F(1,1000) + F(1,8192) < F(4,100)
    assert (1+2*tau)**2/(2*c)+(34*tau+F(1,256))*u+F(4,100)*u*u < 4
    H = 2**24
    for h in (6,H):
        x = F(101,10)*h+127
        assert F(5,4)*(4*(2*h+25)*F(129,128)+F(1,128)) < x
        for a,b,C in [(1,2,42000),(7,8,84),(9,10,64)]:
            assert x**b <= C**b*h**a
    assert (F(1415,1000)-F(1,4096))**2 > 2+F(25,H)
    assert F(5,4)*(F(9,8)*20480*F(1415,1000)*F(129,128)+1) < 42000
    assert 42000**8 <= 84**8 * H**3 and 42000**5 <= 64**5 * H**2
    for d in range(2,51):
        for z in (F(-j,50) for j in range(51)):
            assert ((d+1)*z+1)**2 + (d*d-1)*(1-z*z) <= d*d
            stats['ellipsoid boundary points'] += 1


def level(L):
    # Cache integer ceilings of the geometric boundaries.
    while levels[-1] <= L:
        a = len(levels)
        levels.append(-((-33**a)//32**a))
    return bisect_right(levels, L)-1


levels = [1]


class Lift:
    """At each site P is a sparse tuple of (index, probability) pairs."""
    def __init__(self, X, n, m):
        self.X, self.M = X, bound(n)
        self.J = pow2(4096*m*self.M)
        self.active = list(range(len(X)))
        self.b = [Z]*len(X)
        self.P = [((i,O),) for i in self.active]
        self.rules = {}
        for i,j in pairs(self.active):
            self.rules[i,j] = self.rule(i, j, self.b)

    def copy(self):
        L = object.__new__(Lift)
        L.__dict__ = self.__dict__.copy()
        L.active, L.rules = self.active[:], self.rules.copy()
        return L

    def rule(self, i, j, g):
        X = self.X
        length = X[j]-X[i]
        t = tau*length
        accum = [Z]
        loss = Z
        for a in range(i,j):
            d = X[a+1]-X[a]
            slope = F(g[a+1]-g[a], d)
            assert abs(slope) < self.M
            w = down(1-(slope/self.M)**2, self.J)
            loss += d*(1-w)
            core = max(Z, min(X[a+1],X[j]-t)-max(X[a],X[i]+t))
            accum.append(accum[-1]+core*w)
        assert loss <= tau*length and accum[-1] >= c*length
        return (i, j, tuple(v/accum[-1] for v in accum))

    def delete(self, at, g):
        X, A = self.X, self.active
        i = A.pop(at)
        left = self.rules.pop((A[at-1],i)) if at else None
        right = self.rules.pop((i,A[at])) if at < len(A) else None
        if left and right:
            l, r = A[at-1], A[at]
            lev = level(X[r]-X[l])
            if level(X[i]-X[l]) == lev:
                rule = left
                stats['retained cores'] += 1
            elif level(X[r]-X[i]) == lev:
                rule = right
                stats['retained cores'] += 1
            else:
                rule = self.rule(l, r, g)
            self.rules[l,r] = rule
        self.P = [((A[0],O),)]*len(X)
        for l,r in pairs(A):
            a, b, pc = self.rules[l,r]
            for x in range(l+1,r):
                p = pc[min(b,max(a,x))-a]
                self.P[x] = ((l,1-p),(r,p))
        for i in A:
            self.P[i] = ((i,O),)
        for i in range(A[-1]+1,len(X)):
            self.P[i] = ((A[-1],O),)
        stats['lift deletions'] += 1

    def value(self, f):
        return [b+sum(q*f[i] for i,q in row) for b,row in zip(self.b,self.P)]

    def functional(self, mass):
        moved = [Z]*len(mass)
        for a,row in zip(mass,self.P):
            for i,q in row:
                moved[i] += a*q
        return [dot(mass,self.b)] + coefs(self.X,moved)

    def drift(self, high, low, monitor=None):
        X = self.X
        assert all(a >= b for a,b in zip(high,low))
        for f in (high,low):
            assert all(abs(b-a) <= y-x for (x,y),(a,b) in zip(pairs(X),pairs(f)))
        drop = sub(high,low)
        g = self.value(high)
        time = Z
        while True:
            event = None
            for at,(i,j) in enumerate(pairs(self.active)):
                d = K*(X[j]-X[i])
                a,b = self.b[i]-self.b[j], drop[i]-drop[j]
                assert abs(a+b*time) <= d
                for sign in (1,-1):
                    if (a+b*time)*sign == d:
                        t = time
                    elif b*sign > 0:
                        t = F(sign*d-a,b)
                    else:
                        continue
                    candidate = (t,at,at+(sign < 0))
                    if t <= 1 and (event is None or candidate < event):
                        event = candidate
            if event is None:
                break
            time,_,at = event
            self.delete(at,g)
            if monitor is not None:
                monitor(self)
        self.b = [v-sum(q*low[i] for i,q in row) for v,row in zip(g,self.P)]
        assert self.value(low) == g

    def check_all_prices(self):
        # Extremize the affine inequalities directly on the entire cube.
        X = self.X
        for i,row in enumerate(self.P):
            assert min(q for _,q in row) >= 0 and sum(q for _,q in row) == 1
            assert self.b[i] >= sum(q*abs(X[j]-X[i]) for j,q in row)
        for i in range(len(X)-1):
            l,r = dict(self.P[i]),dict(self.P[i+1])
            indices = sorted(set(l)|set(r))
            distance = W([X[j] for j in indices],[l.get(j,Z) for j in indices],
                         [r.get(j,Z) for j in indices])
            assert abs(self.b[i+1]-self.b[i])+distance < self.M*(X[i+1]-X[i])
        stats['all-price state checks'] += 1


def test_lifts():
    gen = Random(271828)
    def one(X, order):
        L = Lift(X,100,max(X))
        old = [[F(i == j) for i in range(len(X))] for j in range(len(X))]
        move = [Z]*len(X)
        def monitor(lift):
            for j,row in enumerate(lift.P):
                p = [Z]*len(X)
                for a,q in row:
                    p[a] += q
                move[j] += W(X,old[j],p)
                old[j] = p
                d = min(abs(X[j]-X[i]) for i in lift.active)
                assert move[j]+cost(X,p,X[j]) <= 16*d
                stats['movement checks'] += 1
        for i in order:
            # Repeat a unit spike drift at an active site. Until the last
            # repetition no deletion occurs, so affine offsets add exactly.
            assert i in L.active
            dist = min(abs(X[j]-X[i]) for j in L.active if i != j)
            count = K*dist
            high = [Z]*len(X)
            low = [-F(j == i) for j in range(len(X))]
            L.b = [v+(count-1)*sum(q for a,q in row if a == i)
                   for v,row in zip(L.b,L.P)]
            L.drift(high,low,monitor)
            assert i not in L.active
            L.check_all_prices()
        stats['lift paths'] += 1
    for order in itertools.permutations(range(5)):
        one([0,1,5,6,120], order[:-1])
    for X in ([0,1,2,3,4,5,6,7,8,9,10,500,501,20000],
              [0,1000]+list(range(1001,1014)), list(range(15))):
        for order in (list(range(1,len(X)-1)), list(range(len(X)-2,0,-1)),
                      gen.sample(range(len(X)),len(X)-1)):
            one(X,order)
    # Simultaneous adjacent equalities and multiple times in one drift.
    L = Lift([0,1,2,3,4],6,4)
    for _ in range(127):
        L.drift([Z,O,Z,O,Z],[Z,-O,Z,-O,Z])
    L.drift([Z,O,Z,O,Z],[Z,-O,Z,Z,Z])
    assert L.active == [0,2,4]
    L.check_all_prices()


def thin(H, rho):
    # A short pivot direction by completing squares in the H inner product.
    d = len(H)
    work = [row[:] for row in H]
    rows = [[F(i == j) for j in range(d)] for i in range(d)]
    for i in range(d):
        p = work[i][i]
        assert p > 0
        norm = max(map(abs,rows[i]))
        if p <= (rho*norm)**2:
            return [x/norm for x in rows[i]]
        for j in range(i+1,d):
            t = work[j][i]/p
            rows[j] = [x-t*y for x,y in zip(rows[j],rows[i])]
            for b in range(i+1,d):
                work[j][b] -= t*work[i][b]
    return None


def step_cut(center,H,v,it):
    d = len(v)
    hv = [dot(row,v) for row in H]
    D = dot(hv,v)
    assert D > 0
    backward = [x/D for x in hv]
    if d == 1:
        width = F(isqrt(H[0][0].numerator),isqrt(H[0][0].denominator))
        assert width**2 == H[0][0]
        return [center[0]+(-1 if v[0]>0 else 1)*width/2], [[H[0][0]/4]], backward
    # Use the same error bound as the proof with the current cut count
    # in place of the final horizon. Integer square roots give exact floors.
    q = 1 << (2*it+20+4*logceil(d))
    new = []
    for x,t in zip(center,hv):
        square = (t*q/(d+1))**2/D
        a = isqrt(square.numerator//square.denominator)
        new.append(x+F(-a if t>0 else a,q))
    mul = F(d*d,d*d-1)*(1+F(1,100*d*d))**2
    M = [[down(mul*(H[i][j]-F(2,d+1)*hv[i]*backward[j]),q)
          +F(d if i==j else 0,q) for j in range(d)] for i in range(d)]
    return new,M,backward


def mix(d, R, rho, oracle):
    """An oracle returns (intercept, gradient, arbitrary payload)."""
    if d == 0:
        return [(O,oracle([]))]
    center = [Z]*d
    H = None
    history = []
    T = 8*d*(d+1)*logceil(-((-2*d)//rho))
    w = None
    for it in range(1,T+1):
        j = next((i for i,x in enumerate(center) if abs(x)>1),None)
        if j is None:
            item = oracle(center)
            v = item[1]
            assert sum(map(abs,v)) <= R
            if not any(v):
                stats['zero gradient exits'] += 1
                return [(O,item)]
        else:
            v = [Z]*d
            v[j] = O if center[j]>0 else -O
            item = None
            stats['box cuts'] += 1
        if H is None:
            H = [[F(d if i==j else 0) for j in range(d)] for i in range(d)]
        new,H,back = step_cut(center,H,v,it)
        history.append((v,back,item,center))
        stats['central cuts'] += 1
        center = new
        if it % (2*d) == 0 or it == T:
            w = thin(H,rho)
            if w is not None:
                break
    assert w is not None and dot(w,[dot(row,w) for row in H]) <= rho**2
    weights = [Z]*len(history)
    for sign in (-1,1):
        u = [t*sign for t in w]
        for i in range(len(history)-1,-1,-1):
            v,back,item,x = history[i]
            beta = max(Z,dot(u,back))
            if item is not None:
                weights[i] += beta
            u = [a-beta*b for a,b in zip(u,v)]
    total = sum(weights)
    assert total*R >= 1-rho
    # Minimum over the entire cube of the recovered sum of cut differences.
    a = [Z]*d
    b = Z
    out = []
    for weight,(v,back,item,x) in zip(weights,history):
        if weight:
            b -= weight*dot(v,x)
            a = [y+weight*t for y,t in zip(a,v)]
            out.append((weight/total,item))
    assert b-sum(map(abs,a)) >= -2*rho
    stats['backward mixtures'] += 1
    return out


def compress(columns):
    # Compress a stream of (weight, affine coefficient vector, state)
    # using a square basis completed by coordinate columns.
    if len(columns)==1:
        assert columns[0][0]==1
        return columns
    size = 1+len(columns[0][1])
    inv = [[F(i==j) for j in range(size)] for i in range(size)]
    slots = [None]*size
    weights = [Z]*size
    for incoming,v,state in columns:
        if not incoming:
            continue
        a = [dot(row,[O]+v) for row in inv]
        pivot = next((i for i,x in enumerate(a) if x and not weights[i]),None)
        if pivot is None:
            # Dependence (-a,1). Reduce the incoming coefficient until
            # it vanishes or one of the old positive weights becomes zero.
            t = min([incoming]+[-weights[i]/x for i,x in enumerate(a) if x<0])
            weights = [y+t*x for y,x in zip(weights,a)]
            incoming -= t
            if not incoming:
                continue
            pivot = next(i for i,x in enumerate(a) if x and not weights[i])
        row = [x/a[pivot] for x in inv[pivot]]
        inv = [row if i==pivot else [x-a[i]*z for x,z in zip(old,row)]
               for i,old in enumerate(inv)]
        weights[pivot],slots[pivot] = incoming,(v,state)
    out = [(y,slot[0],slot[1]) for y,slot in zip(weights,slots) if y]
    assert min(y for y,_,_ in out)>0 and sum(y for y,_,_ in out)==1
    for j in range(size-1):
        assert sum(y*v[j] for y,v,_ in out)==sum(y*v[j] for y,v,_ in columns)
    return out


def threshold(A, X, r, f):
    keys = [abs(x-X[r])+a for x,a in zip(X,f)]
    left = O
    remaining = A[:]
    for i in sorted(range(len(A)),key=keys.__getitem__):
        take = min(left,A[i])
        remaining[i] -= take
        left -= take
        if not left:
            t = keys[i]
            break
    assert not left
    high = [max(a,t-abs(x-X[r])) for x,a in zip(X,f)]
    price_paid = cost(X,sub(A,remaining),X[r])
    assert dot(remaining,f)-price_paid == dot(A,high)-high[r]
    return remaining,price_paid,high


class AffineGrid:
    def __init__(self,X,S,n,m):
        self.X,self.n,self.m = X,n,m
        self.Q = pow2(64*n*n*m)
        self.A = list(map(F,S))
        self.mu = [-x for x in self.A]
        self.C,self.time = Z,0
        self.support = [(O,Lift(X,n,m))]

    def check(self):
        v = [Z]*len(self.X)
        for y,L in self.support:
            L.check_all_prices()
            v = [b+y*t for b,t in zip(v,L.functional(self.mu))]
        a = [x+y for x,y in zip(v[1:],coefs(self.X,self.A))]
        assert v[0]-sum(map(abs,a)) >= self.C-F(self.time,self.n)
        stats['whole-cube prefix certificates'] += 1

    def arrive(self,r,observe_price=None):
        X,A,mu,n,Q = self.X,self.A,self.mu,self.n,self.Q
        R = n*self.m
        post = mu[:]
        post[r] += 1
        old = [(L.functional(mu),L) for _,L in self.support]

        def respond(x):
            f = price(X,[down(a,Q) for a in x])
            remaining,payment,high = threshold(A,X,r,f)
            slopes = [F(b-a,y-z) for (a,b),(z,y) in zip(pairs(high),pairs(X))]
            # The common price constant cancels when selecting a state.
            coefficients,L = max(old,key=lambda entry: dot(entry[0],[O]+slopes))
            if observe_price is not None:
                observe_price(L,high,dot(coefficients,[O]+slopes))
            new = L.copy()
            new.drift(high,f)
            v = new.functional(post)
            a = [t+s for t,s in zip(v[1:],coefs(X,remaining))]
            assert v[0]-payment+dot(a,x) >= self.C-F(self.time,n)-F(R,Q)
            stats['price responses'] += 1
            return v[0]-payment,a,(remaining,new,v)

        mixed = mix(len(X)-1,R,F(1,64*n*R),respond)
        children = []
        bar = [Z]*len(X)
        for y,(_,_,(rem,L,v)) in mixed:
            children.append((y,v,L))
            bar = [b+y*t for b,t in zip(bar,rem)]
        self.support = [(w,L) for w,_,L in compress(children)]
        assert 1 <= len(self.support) <= len(X)+1
        total = prev = Z
        self.A = []
        for t in bar:
            total += t
            now = down(total,Q)
            self.A.append(now-prev)
            prev = now
        y = sub(A,self.A)
        assert sum(y)==1 and min(y)>=0 and min(self.A)>=0
        assert all((Q*t) % 1 == 0 for t in self.A)
        self.C += cost(X,y,X[r])
        self.time += 1
        self.mu = post
        self.check()
        return y


def test_oracle():
    # Test the backward calculation without a matching instance.
    for d in (1,2):
        def reply(x):
            j = max(range(d),key=lambda i: abs(x[i]-F(2*i+1,5)))
            a = [Z]*d
            a[j] = O if x[j] >= F(2*j+1,5) else -O
            return -dot(x,a),a,None
        answers = mix(d,1,F(1,256),reply)
        a = [sum(w*b[i] for w,(_,b,_) in answers) for i in range(d)]
        assert sum(w*t for w,(t,_,_) in answers)-sum(map(abs,a)) >= -F(1,64)
    # Outside-center cuts are needed when the minimizing test lies on the box.
    answers = mix(2,1,F(1,32),lambda x: (-x[0],[O,Z],None))
    assert sum(w*t for w,(t,_,_) in answers) >= 1-F(1,8)
    # A smaller valid diameter m is used for these fixed integer examples.
    for X,S,requests in [([0,1],[2,1],[1,1,0]),([0,1,2],[1,0,1],[1,0]),
                         ([0,1,3],[1,0,1],[1,2]),([0,3,7],[1,1,1],[2,0,1]),
                         ([0,1,2,3],[1,0,1,1],[1,3,2])]:
        grid = AffineGrid(X,S,len(requests),max(X))
        for r in requests:
            grid.arrive(r)
        assert not sum(grid.A)
    # A feasible certificate after a synthetic prefix of 127 center requests.
    # It is a starting condition for the one-step lemma, not a claim about
    # the exact state selected by running the previous 127 ellipsoid solves.
    g = AffineGrid([0,1,2],[128,0,128],256,2)
    g.A = [F(129,2),Z,F(129,2)]
    g.C = g.time = 127
    g.mu[1] = F(127)
    for _ in range(127):
        g.support[0][1].drift([Z,O,Z],[Z,-O,Z])
    g.check()
    for _ in range(4):
        g.arrive(1)
    assert all(L.active==[0,2] for _,L in g.support)
    for A in itertools.product((Z,F(1,2),O), repeat=3):
        if sum(A)<1 or sum(A)%1:
            continue
        for r,slopes in itertools.product(range(3),itertools.product((-1,Z,1),repeat=2)):
            X = [0,2,7]
            threshold(list(A),X,r,price(X,slopes))
            stats['threshold identities'] += 1
    rng = Random(819)
    for _ in range(20):
        cols = [(F(1,31),[F(rng.randrange(-5,6)) for _ in range(4)],i)
                for i in range(31)]
        assert len(compress(cols)) <= 5
        stats['compression trials'] += 1



def test_actual_deletion():
    """Process the entire stream, including every cut before the deletion."""
    grid = AffineGrid([0,1,3], [132,0,0], 132, 3)
    retained, priced = [], set()

    def check_score(L, high, score):
        # The normalized raised price is used to rank the *old* states.
        # Compute its score directly in site coordinates, independently
        # of the tail-sum coefficients in Lift.functional.
        f = [x-high[0] for x in high]
        assert score == dot(grid.mu, L.value(f))
        if grid.time < 128:
            return
        assert L.active == [0,2] and grid.mu == [-132,grid.time,0]
        (a,left),(b,right) = L.P[1]
        assert (a,b) == (0,2) and left+right == 1 and 0 < right < 1
        if f[0] != f[2]:
            base = -132*(L.b[0]+f[0]) + grid.time*L.b[1]
            assert score == base + grid.time*(left*f[0]+right*f[2])
            assert score not in (base+grid.time*f[0], base+grid.time*f[2])
            priced.add(grid.time+1)
            stats['fractional raised-price evaluations'] += 1

    for t in range(1,133):
        assert grid.arrive(1, observe_price=check_score) == [1,0,0]
        assert grid.time == grid.C == t and grid.A == [132-t,0,0]
        for weight,L in grid.support:
            assert weight > 0
            assert L.active == ([0,1,2] if t < 128 else [0,2])
        if all(1 not in L.active for _,L in grid.support):
            retained.append(t)
    assert retained == list(range(128,133))
    assert priced == set(range(129,133))
    print("132 arrivals from initialization, deletion at 128,"
          " fractional price scores on arrivals 129 through 132")


class TreeGrid:
    def __init__(self,sites,m,shift):
        self.top = logceil(m)+1
        self.sites,self.shift = sites,shift
        assert 0 <= shift < 2**(self.top-1)
        self.cap = Counter()
        for x in sites:
            for j in range(self.top+1):
                self.cap[j,(x+shift)>>j] += O

    def arrive(self,r):
        used = Counter()
        key = self.shift+r
        stack = [(self.top,0,O,True)]
        while stack:
            j,i,u,local = stack.pop()
            assert 0 < u <= self.cap[j,i]
            self.cap[j,i] -= u
            assert ((1 << (self.top-j))*self.cap[j,i])%1 == 0
            if not j:
                used[i-self.shift] += u
                continue
            left,right = self.cap[j-1,2*i],self.cap[j-1,2*i+1]
            preferred = (Z if (key>>(j-1))&1 else u) if local else u/2
            a = min(left,max(u-right,preferred))
            for child,value in ((2*i,a),(2*i+1,u-a)):
                if value:
                    stack.append((j-1,child,value,local and key>>(j-1)==child))
        assert sum(used.values()) == 1
        return used


def injection(S,R):
    # Minimum injection DP for sorted S. The request list may be unsorted.
    old = [Z]*(len(S)+1)
    for t,r in enumerate(sorted(R),1):
        new = [None]*t
        for i in range(t,len(S)+1):
            z = old[i-1]+abs(S[i-1]-r)
            new.append(z if i==t else min(new[-1],z))
        old = new
    return old[-1]


def average(vectors):
    return [sum(row,Z)/len(vectors) for row in zip(*vectors)]


class Virtual:
    def __init__(self,S,B,kind,rng):
        self.B,self.S,self.kind = B,S,kind
        n = len(S)
        m = (1<<24)*n*n
        self.unit = B/((1<<23)*n)
        self.rem,self.paid = [O]*n,Z
        self.groups = []
        ends = [0]+[j+1 for j,(x,y) in enumerate(pairs(S)) if y-x>2*B]+[n]
        for lo,hi in pairs(ends):
            a,b = S[lo]-B,S[hi-1]+B
            grid = [(x-a)//self.unit for x in S[lo:hi]]
            assert 0<=min(grid)<=max(grid)<=m
            if kind == 'tree':
                X = None
                run = TreeGrid(grid,m,rng.getrandbits(logceil(m)))
            elif grid[0] == grid[-1]:
                # A single rounded supply site forces all virtual removals.
                X,run = None,None
            else:
                X = set(grid)
                gaps = list(range(1,8))
                for j in range(logceil(m)+1):
                    gaps.extend(t<<j for t in range(8,16))
                for i in set(grid):
                    for gap in gaps:
                        for y in (i-gap,i+gap):
                            if 0<=y<=m:
                                X.add(y)
                X = sorted(X)
                counts = Counter(grid)
                run = AffineGrid(X,[counts[i] for i in X],n,m)
            self.groups.append((lo,grid,a,b,X,run))

    def arrive(self,r):
        lo,grid,a,b,X,run = next(h for h in self.groups if h[2]<=r<=h[3])
        pos = (r-a)//self.unit
        if self.kind == 'tree':
            use = run.arrive(pos)
        elif run is None:
            use = Counter({grid[0]: O})
        else:
            target = min(range(len(X)),key=lambda j: abs(X[j]-pos))
            use = Counter(dict(zip(X,run.arrive(target))))
        y = [Z]*len(self.S)
        for i,x in enumerate(grid,lo):
            y[i] = min(use[x],self.rem[i])
            self.rem[i] -= y[i]
            use[x] -= y[i]
        assert sum(y) == 1 and min(y)>=0
        self.paid += cost(self.S,y,r)
        return y


def transport(S,A,V,y,r):
    # Optimal ordered coupling, followed by one contiguous deletion.
    assert sum(A) == sum(V) and sum(y)==1
    z = [Z]*len(S)
    i = 0
    left = A[i]
    for total,remove in zip(V,y):
        assert Z <= remove <= total
        while total:
            if not left:
                i += 1
                left = A[i]
            a = min(left,total)
            take = min(remove,a)
            z[i] += take
            remove -= take
            total -= a
            left -= a
    start = sum((u-v for x,u,v in zip(S,A,z) if x<=r),Z)
    a = Z
    take = []
    for u in A:
        take.append(max(Z,min(a+u,start+1)-max(a,start)))
        a += u
    assert sum(take)==1 and cost(S,take,r)+W(S,take,z)<=cost(S,z,r)
    assert cost(S,take,r)+W(S,sub(A,take),sub(V,y)) <= cost(S,y,r)+W(S,A,V)
    stats['transport steps'] += 1
    return start,take


def marked(A,start,U):
    mark = U-((U-start)//1)
    assert start <= mark < start+1
    for i,t in enumerate(A):
        if mark < t:
            return i
        mark -= t
    raise AssertionError('missing mark')


class Matching:
    """A single run. Pass exact positions, then call arrive once per request.

    The optional kind override is for tests. The 'affine' option on a full
    rounded grid can be extremely slow. Use AffineGrid for tiny direct tests.
    """
    def __init__(self,servers,kind=None,rng=None):
        self.n = n = len(servers)
        assert n>=1
        items = sorted((F(x),i) for i,x in enumerate(servers))
        self.S = [x for x,_ in items]
        self.ids = [i for _,i in items]
        self.R,self.runs,self.used = [],[],set()
        self.kind = kind or ('small' if n<=32 else
                             'tree' if logceil(n)<=2**24 else 'affine')
        self.rng = rng or SystemRandom()
        self.Q = 16*pow2(64*n*n*((1<<24)*n*n))
        self.U = F(self.rng.getrandbits(logceil(self.Q)),self.Q)
        self.A = [O]*n
        self.frac,self.total,self.expired,self.retired_cost = Z,Z,Z,Z

    def make(self,B):
        run = Virtual(self.S,B,self.kind,self.rng)
        for x in self.R[:-1]:
            run.arrive(x)
        stats['budget creations'] += 1
        return run

    def start(self,b):
        if not self.runs or b>self.runs[0].B*2**16:
            if self.runs:
                self.expired += sum(q.B for q in self.runs)
                self.retired_cost += sum(q.paid for q in self.runs)
                stats['full resets'] += 1
            self.runs = [self.make(b*(1<<i)) for i in range(16)]
        while b>self.runs[0].B:
            old = self.runs.pop(0)
            self.expired += old.B
            self.retired_cost += old.paid
            self.runs.append(self.make(2*self.runs[-1].B))
            stats['budget rotations'] += 1
        assert self.expired<=2*b and b<=self.runs[0].B
        assert self.runs[-1].B<=b*2**16

    def arrive(self,r):
        r = F(r)
        assert len(self.R)<self.n
        self.R.append(r)
        b = injection(self.S,self.R)
        if self.kind == 'small':
            def trial(i):
                return sum(abs(x-y) for x,y in zip(
                    sorted(self.R),sorted(self.S[j] for j in self.used|{i})))
            i = min((j for j in range(self.n) if j not in self.used),key=trial)
            assert trial(i)==b
        else:
            if not b:
                i0 = max(j for j,x in enumerate(self.S) if x==r and self.A[j])
                y = [F(i==i0) for i in range(self.n)]
                start = sum(self.A[:i0],Z)
            else:
                self.start(b)
                V = average([q.rem for q in self.runs])
                removed = average([q.arrive(r) for q in self.runs])
                start,y = transport(self.S,self.A,V,removed,r)
            assert (self.Q*start)%1 == 0 and all((self.Q*t)%1==0 for t in y)
            i = marked(self.A,start,self.U)
            self.A = sub(self.A,y)
            self.frac += cost(self.S,y,r)
            if self.runs:
                assert 16*self.frac <= 2*self.retired_cost + sum(q.paid for q in self.runs)
                stats['replay cost checks'] += 1
        assert i not in self.used
        self.used.add(i)
        self.total += abs(self.S[i]-r)
        return self.ids[i]


def test_tree():
    for S in itertools.combinations_with_replacement(range(4),3):
        for R in itertools.product(range(4),repeat=3):
            opt = injection(S,R)
            total = Z
            for shift in range(4):
                run = TreeGrid(S,4,shift)
                paths = []
                for r in R:
                    for x,amount in run.arrive(r).items():
                        paths.append((r,x,amount))
                        total += amount*abs(x-r)
                prev = Z
                for j in (2,1,0):
                    def node(x):
                        return (x+shift)>>j
                    deficits = Counter(map(node,R))-Counter(map(node,S))
                    I = sum((z for r,x,z in paths if node(r)!=node(x)),Z)
                    assert I-prev<=sum(deficits.values())+prev/2
                    prev = I
                stats['tree shift histories'] += 1
            assert total/4<=4*3*opt


def test_marks():
    # Exhaust every ordered history of contiguous removals in thirds.
    def rec(A,masks):
        if not sum(A):
            assert masks==[15]*3
            stats['complete mark histories'] += 1
            return
        for t in range((int(sum(A))-1)*3+1):
            s = F(t,3)
            chosen = [marked(A,s,F(j,3)) for j in range(3)]
            assert all(not masks[j] & (1<<i) for j,i in enumerate(chosen))
            y = [F(chosen.count(i),3) for i in range(4)]
            left = Z
            for a,remove in zip(A,y):
                assert remove==max(Z,min(left+a,s+1)-max(left,s))
                left += a
            rec(sub(A,y),[mask|(1<<i) for mask,i in zip(masks,chosen)])
    rec([O]*4,[0]*3)


def test_runs():
    rng = Random(743)
    for n in (1,3,8,13,32,33,41):
        S = [F(rng.randrange(-n,n),3) for i in range(n)]
        R = [F(rng.randrange(-2*n,2*n),7) for i in range(n)]
        for seq in (R, list(reversed(S))):
            run = Matching(S,rng=rng)
            labels = [run.arrive(x) for x in seq]
            assert sorted(labels)==list(range(n))
            assert run.total == sum(abs(S[i]-x) for i,x in zip(labels,seq))
            opt = injection(sorted(S),seq)
            if not opt:
                assert not run.total
            if run.kind == 'small':
                assert run.total<=(2*n-1)*opt
            stats['complete real runs'] += 1
    S = [0,0,2,4,8,10**10,10**10+1,10**55]
    seq = [0,F(1,2**95),F(5,2),4,81,0,10**10,10**120]
    run = Matching(S,'tree',rng)
    for x in seq:
        run.arrive(x)
    assert run.expired>0 and len(run.used)==len(S)
    stats['complete real runs'] += 1
    # Multi-site zero-gradient responses and one forced single-site group.
    # Other tests above cover nonzero gradients without the large sparse grid.
    run = Matching([0,2,10**9],'affine',rng)
    for x in [0,10**9+1,2]:
        run.arrive(x)
    assert run.total == 1
    stats['complete real runs'] += 1


def main():
    test_martingales_and_lower_bound()
    constants()
    test_lifts()
    test_oracle()
    test_actual_deletion()
    test_tree()
    test_marks()
    test_runs()
    for key,val in sorted(stats.items()):
        print(f'{val:7d}  {key}')
    print('PASS   exact finite checks only')


if __name__ == '__main__':
    main()

