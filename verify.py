#!/usr/bin/env python3
"""Exact finite checks for online metric matching on the real line. No numerical LP library or floating point."""
from bisect import bisect_right
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import isqrt
from random import Random

if not __debug__:
    raise SystemExit("Run without -O to enable assertions")

K = 10**9
B = 10**5 * K
A = 100 * B**2
ZERO, ONE = Q(0), Q(1)


def bound(m):
    return 1000 * B * (1 + isqrt(m.bit_length() - 1))


def theta(e, a, length):
    # Unit edge [e,e+1] evaluated at its midpoint.
    t = Q(2 * (e-a) + 1, 2 * length)
    return max(ZERO, min(ONE, 128*t - 1, 127 - 128*t))


def tv(vec):
    return abs(vec[0]) + sum(abs(a-b) for a, b in zip(vec, vec[1:])) + abs(vec[-1])


def constants():
    assert Q(1, 9) - Q(1, 32) - Q(1, 128) >= Q(1, 16)
    assert 2 * Q(1, 7) + 16 * Q(5, 112) == 1
    assert 5*K > 112*(10**6+128)
    assert (10**6+1)*(K+1)+B <= 12*B
    assert (16+8+8192)*(K+1) <= B
    assert 2*(1+A)*128 <= (1000*B)**2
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


class Lift:
    """Selected branches of actual binary supermartingales, compressed in time.

    At each complete cycle the current f is zero, the chosen child is zero,
    its sibling is -2d, and both have probability 1/2. A long run without a
    deletion repeats exactly the same linear update. The last cycle is split
    off so that the innovation uses the new, post-deletion interpolation.
    """
    def __init__(self, m):
        self.m = m
        self.M = bound(m)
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
            assert 112*self.pay[x] >= 5*K*D
            assert self.g[x] >= f[x]
            assert abs(self.g[x]-value(self.probs[x], self.g)) <= (K+1)*self.move[x]
            assert self.g[x] - value(self.probs[x], f) >= self.pay[x] - self.move[x]
        for a,b in zip(self.active, self.active[1:]):
            assert abs((self.g[b]-f[b])-(self.g[a]-f[a])) <= K*(b-a)
            v = [(s[e]-self.sig[e])/(1-(self.sig[e]/self.M)**2) for e in range(a,b)]
            assert tv(v) <= B
            assert abs(sum(u*z for u,z in zip(self.sig[a:b],v))) <= 12*B**2*(b-a)
            assert sum(u*u for u in s[a:b]) <= 2*(1+(b-a).bit_length()*A)*(b-a)

    def run(self, inc):
        # Every active slack is incremented by inc[i] over the run.
        assert set(inc) <= set(self.active) and min(inc.values()) >= 0
        n = max(1, 2*max(inc.values()))
        assert isinstance(n, int)
        d = [Q(inc.get(i,0),n) for i in self.grid]
        assert max(map(abs, slopes(d))) <= Q(1,2)
        for a,b in zip(self.active, self.active[1:]):
            u = self.g[a]-self.g[b]
            assert abs(u) < K*(b-a)
            assert abs(u + n*(d[a]-d[b])) <= K*(b-a)
        for x, p in enumerate(self.probs):
            v = value(p,d)
            self.pay[x] += n*v
            self.g[x] += (n-1)*v
        old_h = {a:self.g[a]+d[a] for a in self.active}
        while True:
            target = next((a if old_h[a]>old_h[b] else b
                           for a,b in zip(self.active, self.active[1:])
                           if abs(old_h[a]-old_h[b]) == K*(b-a)), None)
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
        self.run({x:K*delta})


def lifting():
    branches = drops = cycles = 0
    def record(lift):
        nonlocal branches, drops, cycles
        branches += 1
        drops += lift.deletions
        cycles += lift.cycles
    for perm in permutations(range(5)):
        lift = Lift(4)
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
            lift = Lift(m)
            for x in order:
                lift.drop(x)
            lift.drop(m)
            record(lift)
    # Adjacent ties, sweeping each slope direction under the same tie rule.
    for m in [7, 18, 32]:
        for sign in [1,-1]:
            lift = Lift(m)
            lift.run({i:K*(i if sign>0 else m-i) for i in lift.grid})
            assert len(lift.active)==1
            record(lift)
    # Move the left endpoint far from x=12, then give it an unpaid
    # increment while the right endpoint is still close. Use both orderings.
    for flip in [False,True]:
        lift = Lift(24)
        pos = lambda i: 24-i if flip else i
        lift.run({pos(i):K*min(i,13-i) for i in range(1,13)})
        assert sorted(lift.active)==sorted([pos(0)]+[pos(i) for i in range(13,25)])
        lift.run({pos(0):5*K,pos(13):K//4})
        lift.run({pos(13):K-K//4})
        lift.run({pos(i):K*(24-i) for i in range(14,24)})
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
    # Verify the rational parts of (9) even arbitrarily near the singularity.
    # The logarithm and Taylor integration remain analytical.
    tests = 0
    for m in [1, 2, 3, 128, 10**10]:
        M = bound(m)
        for den in [1, 2, 13, 10**40, 10**120]:
            for sign,u,t in product([-1,1], [-B,-1,0,1,B], [ZERO,Q(1,7),Q(1,2),ONE]):
                s = sign*M*(1-Q(1,den))
                w = 1-(s/M)**2
                z = s+t*w*u
                wz = 1-(z/M)**2
                assert abs(z)<M and wz>=w/2
                assert (1+(z/M)**2)*w*w <= 8*wz*wz
                tests += 1
    print("Rational barrier tests passed",tests)


def cap_game(D=16):
    # A finite two-sided model for Section 4. Distances and capped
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


if __name__ == "__main__":
    constants()
    extreme_slopes()
    cap_game()
    lifting()
    deletion_and_rounding()
    lower()
    early_padding_example()
    padded_lower()
    print("PASS. Finite exact checks only.")
