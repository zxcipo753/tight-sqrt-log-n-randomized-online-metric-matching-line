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


# Exact finite transport and lower-bound checks.
ZERO, ONE = Q(0), Q(1)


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
        opt = energy = ZERO
        for x in range(2*n):
            # Exact Poisson-binomial distribution of the count across this cut.
            probs = [ONE]
            for row in rounds:
                p = Q(sum(r<=x for r in row),len(row))
                probs = [(1-p)*a+p*b for a,b in zip(probs+[ZERO],[ZERO]+probs)]
            left = sum(s<=x for s in servers)
            opt += sum(abs(i-left)*v for i,v in enumerate(probs))/2
            energy += sum((i-left)**2*v for i,v in enumerate(probs))/2
        bias = Q(sum(i*i for i in range(n)),n**3)
        variance = sum((1-Q(1,4**j))/6 for j in range(1,k+1))
        assert energy/n == bias+variance < Q(k+2,6)
        assert opt**2 <= n*energy
        if k >= 2:
            assert 8*online >= (k+2)*n
        if k <= 3:
            total = count = 0
            for rs in product(*rounds):
                total += sum(abs(x-y) for x,y in zip(servers,sorted(rs)))
                count += 1
            assert opt == Q(total,2*count)
        assert online >= opt > 0
        print("Servers, optimal online expectation, offline expectation",n-1,online,opt)


def round_costs():
    # Direct nearest distances for every possible frozen pool on small cores.
    for k in range(2,5):
        N = 1 << k
        for j in range(1,k+1):
            L = 1 << j
            for free in combinations(range(1,N),2*N//L-1):
                frozen = Q(sum(min(abs(x-2*i) for i in free)
                               for x in range(1,2*N,2)),2*L)
                extra = [0,*free,N]
                pieces = [b-a for a,b in pairs(extra)]
                by_gaps = Q(sum(d*d+d%2 for d in pieces),4*L)
                assert frozen >= by_gaps >= Q(N,8)
                if j in (1,k):
                    assert frozen >= Q(N,4)
                stats['frozen pools'] += 1
    for j in range(1,15):
        L = 1 << j
        assert Q(sum(t*(L-t) for t in range(L)), L**3) == (1-Q(1,L*L))/6
    for a in range(2,8191):
        k = (a+1).bit_length()-1
        N = 1 << k
        assert 0 <= a-(N-1) <= N-1
        assert Q(6*(k+2),64) > Q(k,18**2)


def padding():
    # Cancel a prefix on the two sides of every cut. Compare with the
    # expectation obtained from the full multiset, including duplicate sites.
    for a in range(2,8):
        N = 1 << ((a+1).bit_length()-1)
        for capacities in product((1,2,3),repeat=a):
            original = [s for s,q in enumerate(capacities,1) for _ in range(q)]
            surplus = [s for s,q in enumerate(capacities,1)
                       for _ in range(q-(s<N))]
            assert len(original)-len(surplus)==N-1
            for u in range(2*N):
                x = F(u,2)
                before = sum(s<=x for s in original)
                removed = sum(s<=x for s in surplus)
                retained = before-removed
                assert retained == u//2
                mean = F((u+1)//2*(N-1),N)+removed-before
                assert mean == (1-F(u//2+1,N) if u%2 else -F(u//2,N))
                stats['padded cuts'] += 1
            if capacities==(2,1,1):
                cut = F(5,4)
                assert sum(s<=cut for s in original) == 2
                assert sum(s<=cut for s in surplus) == 1


def test_exchanged_laws():
    # Compute the discrete laws directly on the left endpoints of the gaps.
    def check(gaps,solve=True):
        X = [0]
        for d in gaps:
            X.append(X[-1]+d)
        L, m = X[-1], len(gaps)
        nodes = []
        charged = Counter()

        def split(i,j):
            if i+1==j:
                return
            h = min(range(i+1,j),key=lambda k:abs(2*X[k]-X[i]-X[j]))
            l,r = X[h]-X[i],X[j]-X[h]
            D = l+r
            balanced = 4*min(l,r)>=D
            if not balanced:
                wide = [b for b in range(i,j) if 2*gaps[b]>D]
                assert len(wide)==1 and h in (wide[0],wide[0]+1)
                charged[wide[0]] += 1
            law = [ZERO]*m
            for e in range(i,j):
                law[e] = Q(gaps[e]*r,D*l) if e<h else Q(gaps[e]*l,D*r)
            assert sum(law)==1
            nodes.append((D,i,j,balanced,law))
            split(i,h)
            split(h,j)
        split(0,m)
        assert max(charged.values(),default=0)<=2
        nodes.sort()
        assert len(nodes)==m-1
        A = sum(d for d,*_ in nodes)
        B = sum(d for d,i,j,b,_ in nodes if b)
        assert B>=A-4*L
        totals = list(map(sum,zip(*(row[-1] for row in nodes))))
        assert totals == [1-Q(g,L) for g in gaps]
        rounding = dot(totals,gaps)/2
        assert rounding <= Q(L,2)
        # Compute the entire count distribution independently on each cut.
        opt = energy = ZERO
        for e,g in enumerate(gaps):
            law = [ONE]
            for *_,probs in nodes:
                p = sum(probs[:e+1])
                law = [(1-p)*a+p*b for a,b in zip(law+[ZERO],[ZERO]+law)]
            assert sum((j-e)*v for j,v in enumerate(law)) == 1-Q(X[e+1],L)
            opt += g*sum(abs(j-e)*v for j,v in enumerate(law))
            energy += g*sum((j-e)**2*v for j,v in enumerate(law))
        assert opt**2 <= L*energy <= L*(L+Q(A,4))
        # Check the lower estimate for every remaining pool on small inputs.
        w = Q(L)
        wt = lower = ZERO
        while w >= nodes[0][0]:
            R = sum(d>3*w/4 for d,*_ in nodes)
            wt += w*R
            bucket = [item for item in nodes if 3*w/4<item[0]<=w]
            b = sum(d for d,i,j,bal,_ in bucket if bal)
            if b:
                counts = Counter()
                for d,i,j,bal,probs in bucket:
                    if bal:
                        for e in range(i,j):
                            counts[e] += 1
                            assert 3*w*probs[e] >= gaps[e]
                assert max(counts.values())==1
                mass = list(map(sum,zip(*(u[-1] for u in bucket))))
                err = dot(mass,gaps)/2
                charge = b*b/(12*w*R)
                lower += charge
                if solve:
                    for free in combinations(X[1:-1],R):
                        dist = [min(abs(x-s) for s in free) for x in X]
                        assert dot(mass,dist)+err >= charge
                        stats['nonuniform frozen pools'] += 1
            w *= Q(3,4)
        assert wt<=Q(16*A,3)
        assert lower >= Q(B*B,64*A)
        assert lower-rounding >= Q(A-40*L,64)
        if solve:
            # Bellman optimum for a policy that knows the entire input law.
            @lru_cache(None)
            def best(free):
                if not free:
                    return ZERO
                law = nodes[len(nodes)-len(free)][-1]
                return sum(p*min(abs(x-s)+best(free[:i]+free[i+1:])
                                 for i,s in enumerate(free)) for x,p in zip(X,law) if p)
            online = best(tuple(X[1:-1]))
            assert online>=max(opt,lower-rounding)
            stats['nonuniform distributional optima'] += 1
            if m<=4:
                total = ZERO
                for draws in product(*(tuple((x,p) for x,p in zip(X,n[-1]) if p)
                                        for n in nodes)):
                    weight = ONE
                    for _,p in draws:
                        weight *= p
                    total += weight*sum(abs(x-y) for x,y in
                                        zip(sorted(x for x,_ in draws),X[1:-1]))
                assert total==opt
    for m in range(2,6):
        for gaps in product((1,3,13),repeat=m):
            check(gaps)
    for gaps in [(1,)*32, tuple(3**i for i in range(20)), (1,2,10**30,2,1,2,1)]:
        check(gaps,False)
    assert 1024-40>=Q(96,100)*1024 and Q(1,1024)+Q(1,4)<Q(51,100)**2
    assert Q(96,64*51)==Q(1,34)


def cap_game(budget=8,D=16):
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
                        assert (budget-1)*c >= (budget-3)*D
                    add(l,r,p+1,q,c+(l<=budget*r))
                    add(l,r,p,q+1,c+(r<=budget*l))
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
    for b in (8,6,5,4):
        cap_game(b)
    check_martingale()
    deletion_and_rounding()
    lower()
    round_costs()
    padding()
    test_exchanged_laws()


# Sparse affine lift and the online selector.
Z, O = F(0), F(1)
K, k, tau, lam, c = 255, 256, F(1, 32), F(33, 32), F(29, 32)
stats = Counter()


def logceil(x):
    return (x - 1).bit_length()


def pow2(x):
    return 1 << logceil(x)


def rate(j):
    # For integral j >= 0, ceil(sqrt(1+j)) = 1+floor(sqrt(j)).
    return k * max(12288, 64 * (1 + isqrt(j)))


def choose(n,a):
    assert 1 <= a <= n
    if a==1:
        return 'small'
    U = F(5,4)*(4*(2*logceil(n)+25)*F(129,128)+F(1,128))
    V = F(5,4)*((rate(logceil(a))+4)*F(129,128)+F(2,128))
    values = [2*n-1,U,V]
    return ('small','tree','affine')[values.index(min(values))]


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
    assert F(11*23,2*64**2)+F(1,4096) < tau
    u = F(228,100)
    assert 2*lam/c < u
    assert 2*u/12288 + F(1,4096*rate(0)) < F(1,2048)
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
    assert (1+36*tau+F(1,256))**2/(4*(c/2-F(4,100))) < F(11,4)
    H = 2**22
    for h in (*range(1,7),H):
        x = (2*(1<<h)-1 if h<=5 else
             F(5,4)*(4*(2*h+25)*F(129,128)+F(1,128)))
        for a,b,C in [(1,2,20651),(7,8,68),(9,10,47)]:
            assert x**b <= C**b*h**a
    assert (F(2001,2000)-F(1,2048))**2 > 1+F(1,H)
    assert 12288**2 < 64**2*H
    assert F(5,4)*((16384*F(2001,2000)+F(4,2048))*F(129,128)+F(2,128*2048)) < 20651
    assert 20651**8 <= 68**8*H**3 and 20651**5 <= 47**5*H**2
    assert 20651**2 < 100*2*H
    assert F(5,4)*(4*(4*H+25)*F(129,128)+F(1,128)) < 85000000
    assert F(5,4)*((256*12288+4)*F(129,128)+F(2,128)) < 4000000
    assert 3**23 < 2**45
    assert rate(192**2-1) == k*12288 < rate(192**2)
    assert choose(1<<H,1<<H)=='tree'
    assert choose(1<<H,2)=='affine'
    assert choose(1<<(2*H),1<<(2*H))=='affine'
    assert choose(10**5,1)=='small'
    assert choose(98,98)=='small' and choose(99,99)=='tree'
    for n in (2,3,32,33,100,2**150+1):
        m = (1<<24)*n*n
        assert 2*logceil(m)+5 <= 4*logceil(n)+53
        assert logceil(16*pow2(64*n*n*m)) <= 4*logceil(n)+34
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


def site_depth(X):
    acc = [0]
    for x,y in pairs(X):
        acc.append(acc[-1]+(y-x)*level(y-x))
    depth = 0
    for i in range(len(X)):
        for j in range(i+1,len(X)):
            length = X[j]-X[i]
            depth = max(depth,(length*level(length)-acc[j]+acc[i])//(23*length))
    return depth


def check_mergers():
    # Independent dynamic program over all adjacent binary merger trees.
    # A new charge is made exactly when neither child keeps the parent level.
    def check(X):
        depth = site_depth(X)
        assert 0 <= depth <= logceil(len(X))
        total = {}
        maximum = 0
        for width in range(1,len(X)):
            for i in range(len(X)-width):
                j = i+width
                L = X[j]-X[i]
                allowance = sum((X[t+1]-X[t])*(level(L)-level(X[t+1]-X[t]))
                                for t in range(i,j))
                maximum = max(maximum,allowance//(23*L))
                value = L if width==1 else 0
                for h in range(i+1,j):
                    prior = total[i,h]+total[h,j]
                    fresh = level(L)>level(max(X[h]-X[i],X[j]-X[h]))
                    if fresh:
                        assert prior <= allowance
                    value = max(value,prior+fresh*L)
                    stats['interval splits'] += 1
                assert value <= allowance+L
                total[i,j] = value
        assert maximum == depth
        stats['ordered grids'] += 1
    for w in range(7):
        for gaps in product((1,2,5,33),repeat=w):
            X = [0]
            for d in gaps:
                X.append(X[-1]+d)
            check(X)
    for n in (8,16,32):
        check(list(range(n+1)))
        check([2**j for j in range(n+1)])
    # Check the entropy comparison before taking logarithms. True endpoints
    # vary independently in their unit cells, including half-open boundaries.
    for length in (4,5,7,13):
        for middle in range(2,length-1):
            for l,b,r in product(range(9),repeat=3):
                D = 9*length+r-l
                d = 9*middle+b-l
                assert 3*d*length >= middle*D
                assert 3*(D-d)*length >= (length-middle)*D
                stats['rounded proportions'] += 1


class Lift:
    """At each site P is a sparse tuple of (index, probability) pairs."""
    def __init__(self, X, n, m):
        self.X, self.M = X, rate(site_depth(X))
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


def check_martingale():
    # Use a common post-drift state for two children. A persistent branch
    # has price zero and a sibling with a negative unit spike. The mean is
    # a half spike. The middle row must change after 510 continuations.
    X = [0,1,2,3]
    L = Lift(X,4,3)
    high = [Z]*4
    sibling = [Z,-O,Z,Z]
    for j in range(2*K+3):
        current = L.value(high)
        L.drift(high, [t/2 for t in sibling])
        a,b = L.value(high),L.value(sibling)
        assert [x+y for x,y in zip(a,b)] == [2*t for t in current]
        assert (1 in L.active) == (j+1 < 2*K)
        L.check_all_prices()
    # A nonconstant root and unequal transition weights.
    L = Lift([0,3,9],3,9)
    u,v = [O,Z,-O],[Z,-O,O]
    f = [(2*x+y)/3 for x,y in zip(u,v)]
    F0 = [t+1 for t in f]
    L.drift(F0,f)
    assert [2*x+y for x,y in zip(L.value(u),L.value(v))] == [3*t for t in F0]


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


def reciprocal_root(D,tol):
    """Shared rational iteration in the work proof. No square-root primitive."""
    assert D > 0 and tol > 0
    # Binary powers bracket the right scale; scan their exponents backwards.
    powers = [F(2)]
    if D <= 1:
        while D*powers[-1]**2 <= 1:
            powers.append(powers[-1]**2)
        y = O
        for power in reversed(powers):
            if D*(y*power)**2 <= 1:
                y *= power
    else:
        while D > powers[-1]**2:
            powers.append(powers[-1]**2)
        y = O
        for power in reversed(powers):
            if D*(y/power)**2 > 1:
                y /= power
        y /= 2
    assert F(1,4) < D*y*y <= 1
    y0 = y
    while 2*y0*(1-D*y*y) > tol:
        y = y*(3-D*y*y)/2
    assert D*y*y <= 1 <= D*(y+tol)**2
    return y


def test_roots():
    for j in (-83,-10,-1,0,1,10,88):
        for a in (F(1),F(17,23),F(49,16)):
            reciprocal_root(a*F(2)**j,F(1,2**31))
    for D,hv,d in [(F(11,7),[O,-2*O],2),(F(2,17),[Z,-O,O],3)]:
        e = F(1,2**45)
        y = reciprocal_root(D,e*(d+1)/(2*max(O,*map(abs,hv))))
        for t in hv:
            step = t*y/(d+1)
            approx = e*((step/e+F(1,2))//1)
            assert abs(approx-step) <= e/2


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


def interpolation(X,r):
    """Linear interpolation on server sites, constant off their hull."""
    j = bisect_right(X,r)
    w = [Z]*len(X)
    if j == 0 or j == len(X):
        w[0 if not j else -1] = O
    else:
        w[j] = F(r-X[j-1], X[j]-X[j-1])
        w[j-1] = 1-w[j]
    assert sum(w)==1 and min(w)>=0
    assert cost(X,w,r)<=2*min(abs(r-x) for x in X)
    return w


def threshold(A, X, r, f):
    # r is a coordinate, not an index.
    keys = [abs(x-r)+a for x,a in zip(X,f)]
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
    high = [max(a,t-abs(x-r)) for x,a in zip(X,f)]
    price_paid = cost(X,sub(A,remaining),r)
    assert dot(remaining,f)-price_paid == dot(A,high)-t
    w = interpolation(X,r)
    assert dot(w,high) >= t-cost(X,w,r)
    return remaining,price_paid,high


class AffineGrid:
    def __init__(self,X,S,n,m,initial=()):
        assert 0 < sum(S) <= n and 0 <= X[0] <= X[-1] <= m
        self.X,self.n,self.m = X,n,m
        self.Q = pow2(64*n*n*m)
        self.A = list(map(F,S))
        self.mu = [-x for x in self.A]
        self.C,self.time = Z,0
        self.support = [(O,Lift(X,n,m))]
        for r,i in initial:
            assert self.A[i] >= 1 and 0 <= r <= m
            self.A[i] -= 1
            self.mu = [a+b for a,b in zip(self.mu,interpolation(X,r))]
            self.C += abs(r-X[i])
            self.time += 1
        self.t0,self.D0,self.error = self.time,self.C,Z
        self.check()

    def target(self):
        return self.C-2*self.D0-self.error-F(self.time-self.t0,self.n)

    def check(self):
        v = [Z]*len(self.X)
        for y,L in self.support:
            L.check_all_prices()
            v = [b+y*t for b,t in zip(v,L.functional(self.mu))]
        a = [x+y for x,y in zip(v[1:],coefs(self.X,self.A))]
        assert sum(self.mu)+sum(self.A)==0
        assert v[0]-sum(map(abs,a)) >= self.target()

    def arrive(self,r,observe_price=None):
        """Site-index interface for requests in X."""
        return self.arrive_at(self.X[r],observe_price)

    def arrive_at(self,r,observe_price=None):
        """Grid-coordinate interface, including requests outside the site hull."""
        X,A,mu,n,Q = self.X,self.A,self.mu,self.n,self.Q
        assert 0 <= r <= self.m and sum(A) >= 1
        R = n*self.m
        eta = interpolation(X,r)
        err = cost(X,eta,r)
        post = [a+b for a,b in zip(mu,eta)]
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
            assert v[0]-payment+dot(a,x) >= self.target()-err-F(R,Q)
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
        self.C += cost(X,y,r)
        self.error += err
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
            threshold(list(A),X,X[r],price(X,slopes))
            stats['threshold identities'] += 1
    rng = Random(819)
    for _ in range(20):
        cols = [(F(1,31),[F(rng.randrange(-5,6)) for _ in range(4)],i)
                for i in range(31)]
        assert len(compress(cols)) <= 5
        stats['compression trials'] += 1



def test_restarts():
    # An initial injection need not be optimal on the rounded grid.
    for X,S,m,start,suffix in [
            ([2],[3],5,[(5,0)],[0,2]),
            ([1,4],[1,2],6,[(2,1)],[5,0]),
            ([1,4,9],[2,1,1],11,[(5,0),(0,1)],[3,11]),
            ([0,4,7],[1,2,1],8,[(0,0)],[2,5,8])]:
        supply = [x for x,cnt in zip(X,S) for _ in range(cnt)]
        grid = AffineGrid(X,S,len(supply),m,start)
        rs = [r for r,_ in start]
        for r in suffix:
            rs.append(r)
            grid.arrive_at(r)
            compare = min(sum(abs(a-b) for a,b in zip(rs,order))
                          for order in permutations(supply,len(rs)))
            assert grid.C <= (rate(site_depth(X))+2)*compare+2*grid.D0+1
            stats['restarted prefix checks'] += 1
    for X in ([1],[1,4],[0,3,7],[1,4,7,10]):
        for r in range(12):
            eta = interpolation(X,r)
            for v in product((-1,1),repeat=len(X)-1):
                u = price(X,v)
                assert all(abs(dot(eta,u)-t)<=abs(r-i) for i,t in zip(X,u))
                for A in product((Z,F(1,2),O),repeat=len(X)):
                    if sum(A)>=1:
                        threshold(list(A),X,r,u)
                        stats['off-site and on-site raises'] += 1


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


def injection(S,R,plan=False):
    """Sorted servers. Optionally return the label assigned to each request."""
    old = [Z]*(len(S)+1)
    choices = []
    order = sorted(range(len(R)),key=R.__getitem__)
    for t,j in enumerate(order,1):
        new = [None]*t
        take = [False]*(len(S)+1)
        for i in range(t,len(S)+1):
            z = old[i-1]+abs(S[i-1]-R[j])
            take[i] = i==t or z < new[-1]
            new.append(z if take[i] else new[-1])
        if plan:
            choices.append(take)
        old = new
    if not plan:
        return old[-1]
    labels = [None]*len(R)
    i = len(S)
    for t in reversed(range(len(R))):
        while not choices[t][i]:
            i -= 1
        i -= 1
        labels[order[t]] = i
    assert len(set(labels))==len(R)
    assert old[-1]==sum(abs(S[i]-r) for i,r in zip(labels,R))
    return old[-1],labels


def average(vectors):
    return [sum(row,Z)/len(vectors) for row in zip(*vectors)]


class Virtual:
    def __init__(self,S,B,kind,shift,past):
        self.B,self.S,self.kind = B,S,kind
        n = len(S)
        m = (1<<24)*n*n
        self.unit = B/((1<<23)*n)
        self.rem,self.paid = [O]*n,Z
        self.groups = []
        assigned = [None]*n
        if kind == 'affine':
            self.paid,labels = injection(S,past,plan=True)
            for r,i in zip(past,labels):
                self.rem[i] = Z
                assigned[i] = r
            assert self.paid <= B
            stats['private injections'] += 1
        ends = [0]+[j+1 for j,(x,y) in enumerate(pairs(S)) if y-x>2*B]+[n]
        for lo,hi in pairs(ends):
            a,b = S[lo]-B,S[hi-1]+B
            grid = [(x-a)//self.unit for x in S[lo:hi]]
            assert 0<=min(grid)<=max(grid)<=m
            if kind == 'tree':
                X = None
                run = TreeGrid(grid,m,shift)
            else:
                X = sorted(set(grid))
                index = {x:j for j,x in enumerate(X)}
                counts = Counter(grid)
                initial = []
                for i in range(lo,hi):
                    r = assigned[i]
                    if r is not None:
                        assert a<=r<=b
                        initial.append(((r-a)//self.unit,index[grid[i-lo]]))
                run = AffineGrid(X,[counts[i] for i in X],n,m,initial)
            self.groups.append((lo,grid,a,b,X,run))
        if kind == 'tree':
            for r in past:
                self.arrive(r)

    def arrive(self,r):
        lo,grid,a,b,X,run = next(h for h in self.groups if h[2]<=r<=h[3])
        pos = (r-a)//self.unit
        if self.kind == 'tree':
            use = run.arrive(pos)
        else:
            use = Counter(dict(zip(X,run.arrive_at(pos))))
        y = [Z]*len(self.S)
        for i,x in enumerate(grid,lo):
            y[i] = min(use[x],self.rem[i])
            self.rem[i] -= y[i]
            use[x] -= y[i]
        assert sum(y) == 1 and min(self.rem)>=0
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

    The optional kind override is for tests. Exact ellipsoid computations
    can be slow. Use AffineGrid for tiny direct tests.
    """
    def __init__(self,servers,kind=None,rng=None):
        self.n = n = len(servers)
        assert n>=1
        items = sorted((F(x),i) for i,x in enumerate(servers))
        self.S = [x for x,_ in items]
        self.ids = [i for _,i in items]
        self.R,self.runs,self.used = [],[],set()
        self.kind = kind or choose(n,len(set(self.S)))
        self.rng = rng or SystemRandom()
        s = logceil((1<<24)*n*n)
        self.shift = self.rng.getrandbits(s) if self.kind == 'tree' else None
        self.Q = {'small':1,'tree':16*(1<<(s+1)),
                  'affine':16*pow2(64*n*n*((1<<24)*n*n))}[self.kind]
        self.U = F(self.rng.getrandbits(logceil(self.Q)),self.Q) if self.Q>1 else Z
        self.A = [O]*n
        self.frac,self.total,self.expired,self.retired_cost = Z,Z,Z,Z

    def make(self,B):
        run = Virtual(self.S,B,self.kind,self.shift,self.R[:-1])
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
                stats['budget cost checks'] += 1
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
    for n in (1,3,8,13,32,33,41,100):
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
    # Count every fair bit, including rotations after an exact initial prefix.
    class Tape(Random):
        bits = 0
        def getrandbits(self,n):
            self.bits += n
            return super().getrandbits(n)
    for kind in ('small','tree','affine'):
        tape = Tape(118)
        run = Matching([0,0,4,4],kind,tape)
        for r in [0,1,4,2**19]:
            run.arrive(r)
        assert run.total >= injection([0,0,4,4],[0,1,4,2**19])
        assert tape.bits == {'small':0,'tree':61,'affine':42}[kind]
        assert tape.bits <= 4*logceil(4)+53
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
    check_mergers()
    test_roots()
    test_lifts()
    test_oracle()
    test_actual_deletion()
    test_restarts()
    test_tree()
    test_marks()
    test_runs()
    for key,val in sorted(stats.items()):
        print(f'{val:7d}  {key}')
    print('PASS   exact finite checks only')


if __name__ == '__main__':
    main()

