#!/usr/bin/env python3
# Checks for "With matter, strong subadditivity is the only linear law for five holographic conditional mutual informations".
# Python 3.9 or newer, numpy.
# Units: kappa = 1, L = a+d = 1, T = b+c, r = T-U. The five numbers are xE = N(T)^2, x1 = N(c)^2, x2 = N(b)^2, x3 = N(0)^2 = 0, y = 0.
# (1) closed form with fractions   (2) the full double well by finite differences on two meshes and by its ordinary equation
# (3) the same numbers from the area function of the plane-symmetric solution   (4) a packet of finite width, Fourier sum and finite differences
# (5) free waves (W'' >= 0): a search for violations with two methods. (5) is a numerical test and proves nothing.
# The programs do not test the back reaction beyond first order, nor that the surfaces are the HRT surfaces.
import math, sys, time
from fractions import Fraction as Q
import numpy as np
ok = True; t0 = time.time()
def check(name, cond):
    global ok; ok = ok and bool(cond); print(('  ok      ' if cond else '  FAILED  ')+name, flush=True)
def ratio(E, x1, x2, x3=0.0, y=0.0):
    return float(E)/((math.sqrt(max(x1, 0))+math.sqrt(max(x2, 0))+math.sqrt(max(x3, 0)))**2+float(y))

# ---------- (1) closed form: phi = eps*I0(2 sqrt(q)), q = r V;  phi_V = eps r k(q), k(q) = sum q^n/(n!(n+1)!)
def N2(r, a, d, sign=1, terms=60):
    # int int a d [r k(r(ta+t'd))]^2 dt dt' ; returns lower and upper bound as fractions. sign=-1: phi = J0, the convex potential
    c = [Q(sign**n, math.factorial(n)*math.factorial(n+1)) for n in range(terms)]
    s = Q(0)
    for p in range(terms):
        K = sum(c[j]*c[p-j] for j in range(p+1))
        s += K*r**p*((a+d)**(p+2)-a**(p+2)-d**(p+2))/((p+1)*(p+2))
    # tail: |K_p| <= 4^p*2/(p+1)!^2 (Vandermonde), geometric with ratio < 1/2 from p = terms on if 4 r (a+d)/(terms+1)^2 < 1/2
    q = 4*r*(a+d); assert q/Q((terms+1)**2) < Q(1, 2)
    tail = 2*Q(2)*q**terms/Q(math.factorial(terms+1))**2*(a+d)**2
    return r*r*(s-tail), r*r*(s+tail)
print('(1) closed form, fractions with error bounds')
shapes = [(Q(1), Q(1, 2), Q(1, 2)), (Q(4), Q(1, 2), Q(1, 2)), (Q(4), Q(1, 4), Q(1, 4)), (Q(16), Q(1, 2), Q(1, 2)),
          (Q(1, 10), Q(1, 2), Q(1, 2)), (Q(26, 10)*Q(12, 10), Q(1, 4), Q(15, 26))]
closed = {}
for T, ra, rb in shapes:
    a, d, b, c = ra, 1-ra, rb*T, (1-rb)*T
    E, x1, x2 = N2(T, a, d), N2(c, a, d), N2(b, a, d); closed[(T, ra, rb)] = [float(z[0]) for z in (E, x1, x2)]
    low = E[0]-x1[1]-x2[1]                     # root law fails iff xE-x1-x2 > 0 and (xE-x1-x2)^2 > 4 x1 x2
    check('kappa T L = %-6.4g a = %-5.3g b/T = %-5.3g: xE, x1, x2 = %.6g %.6g %.6g, xE/(sum of roots)^2 = %.4f, strict violation proved'
          % (T, a, rb, E[0], x1[0], x2[0], ratio(E[0], x1[0], x2[0])), low > 0 and low*low > 4*x1[1]*x2[1])
    E, x1, x2 = N2(T, a, d, -1), N2(c, a, d, -1), N2(b, a, d, -1); up = E[1]-x1[0]-x2[0]
    check('   control: convex potential, root law holds, ratio %.4f' % ratio(E[0], x1[0], x2[0]), up < 0 or up*up < 4*x1[0]*x2[0])

# ---------- (2) full double well: s_UV = s^3-s, s = eps on V=0 and on U=T
def trap(s, a, d):
    a, d = min(a, d), max(a, d); return np.clip(np.minimum(np.minimum(s, a), a+d-s), 0, None)
def fd(n, a, d, b, c, f, start):
    T = b+c; dU = T/n; dV = 1.0/n; e = dU*dV/4; ib, ic = round(b/dU), round(c/dU); om = trap((np.arange(n)+.5)*dV, a, d)*dV
    P = np.full((n+1, n+1), start)             # first index r/dU, second index V/dV; s_{rV} = -f(s)
    for i in range(n):
        for j in range(n):
            s0 = P[i+1, j]+P[i, j+1]-P[i, j]; g = f(P[i+1, j])+f(P[i, j+1])+f(P[i, j]); z = s0-e*(g+f(s0))
            for _ in range(4): z = s0-e*(g+f(z))
            P[i+1, j+1] = z
    X = lambda i: float(np.sum(om*(np.diff(P[i])/dV)**2)); ob = trap((np.arange(n)+.5)*dU, b, c)*dU
    return X(n), X(ic), X(ib), X(0), float(np.sum(ob*(np.diff(P[:, 0])/dU)**2)), P[n, n]
def profile(eps, qmax, h=1e-3):                # (q S')' = S - S^3 by the Taylor start and Runge-Kutta in rho = 2 sqrt q; returns a function S'(q)
    g = lambda r, y: np.array([y[1], (y[0]-y[0]**3)-(y[1]/r if r > 0 else (y[0]-y[0]**3)/2)])
    m = int(math.ceil(2*math.sqrt(qmax)/h))+2; y = np.array([eps, 0.0]); R = [0.0]; D = [eps-eps**3]
    for i in range(m):
        r = i*h; k1 = g(r, y); k2 = g(r+h/2, y+h/2*k1); k3 = g(r+h/2, y+h/2*k2); k4 = g(r+h, y+h*k3); y = y+h/6*(k1+2*k2+2*k3+k4)
        R.append(r+h); D.append(2*y[1]/(r+h))  # S'(q) = S_rho * 2/rho
    return lambda q: np.interp(2*np.sqrt(q), R, D)
gx, gw = np.polynomial.legendre.leggauss(40)
def quadv(a, d, fun):
    lo, hi = min(a, d), max(a, d); s = 0.0
    for p, q in ((0, lo), (lo, hi), (hi, a+d)):
        if q > p: v = .5*(q-p)*gx+.5*(p+q); s += np.sum(.5*(q-p)*gw*trap(v, a, d)*fun(v))
    return float(s)
print('(2) full double well, finite differences on two meshes against the closed form (eps -> 0) and the ordinary equation')
for (T, ra, rb), eps in (((Q(1), Q(1, 2), Q(1, 2)), 1e-4), ((Q(4), Q(1, 4), Q(1, 4)), 1e-4), ((Q(4), Q(1, 2), Q(1, 2)), .05), ((Q(4), Q(1, 2), Q(1, 2)), .3)):
    a, d, b, c = [float(z) for z in (ra, 1-ra, rb*T, (1-rb)*T)]; T = float(T)
    Sp = profile(eps, T*1.01); ref = [quadv(a, d, lambda v: (r*Sp(r*v))**2) for r in (T, c, b)]
    R = [fd(n, a, d, b, c, lambda s: s**3-s, eps) for n in (40, 80)]
    err = [max(abs(x-z)/z for x, z in zip(q[:3], ref)) for q in R]
    small = R[1][5] < 1/math.sqrt(3)           # the field stays where W'' < 0: then the paper proves the violation
    check('%skappa T L = %g, eps = %g: top value of s %.3f, ratio %.4f (mesh 80 %.4f, mesh 40 %.4f), errors %.1e -> %.1e, x3 = y = 0'
          % ('' if small else '   control, large amplitude, the field rolls past the minimum s = 1, no violation: ',
             T, eps, R[1][5], ratio(*ref), ratio(*R[1][:5]), ratio(*R[0][:5]), err[0], err[1]),
          err[1] < 1.2e-3 and err[1] < .4*err[0] and R[1][3] == 0 and R[1][4] == 0 and (ratio(*ref) > 1) == small)
    if eps < 1e-3:
        cl = closed[(Q(T), ra, rb)]; check('   closed form agrees, relative difference %.1e' % max(abs(z/eps**2/w-1) for z, w in zip(ref, cl)), max(abs(z/eps**2/w-1) for z, w in zip(ref, cl)) < 1e-5)
q = fd(80, .5, .5, 2., 2., lambda s: s, 1.0); check('   control: convex potential in the same program, ratio %.4f < 1' % ratio(*q[:5]), ratio(*q[:5]) < 1)

# ---------- (3) plane-symmetric solution to first order in G: area density 1 - 8 pi G F with F_VV = phi_V^2, F_UU = phi_U^2, F_UV = eta^2 W/2 -> -phi^2
print('(3) second differences of the area function')
def series(q): return sum(q**n/math.factorial(n)**2 for n in range(40))
def dseries(q): return sum(q**n/(math.factorial(n)*math.factorial(n+1)) for n in range(40))
T, a, d, b, c = 4.0, .3, .7, 1.0, 3.0
def F(U, V, sgn=-1):
    u = .5*U*(gx+1); wu = .5*U*gw; v = .5*V*(gx+1); wv = .5*V*gw
    A = np.sum(wv*(V-v)*(T*dseries(T*v))**2)                                    # F_VV on U = 0; F_UU = 0 on V = 0
    return A+sgn*np.sum(wu[:, None]*wv[None]*series((T-u)[:, None]*v[None])**2)
def second(f, UK): return f(UK, a+d)+f(UK, 0.)-f(UK, a)-f(UK, d)
nums = [second(F, UK) for UK in (0., b, c, b+c)]; ref = [quadv(a, d, lambda v: (r*dseries(r*v))**2) for r in (T, c, b, 0.)]
yy = F(b+c, 0.)+F(0., 0.)-F(b, 0.)-F(c, 0.)
check('xE x1 x2 x3 = %.5f %.5f %.5f %.1e from the area, %.5f %.5f %.5f 0 from phi_V, y = %.1e' % (*nums, *ref[:3], yy), max(abs(x-z) for x, z in zip(nums, ref)) < 1e-8 and abs(yy) < 1e-12)
bad = [second(lambda U, V: F(U, V, 1), UK) for UK in (0., b, c, b+c)]; check('   control: the other sign of W gives other numbers', abs(bad[1]-ref[1]) > 1)
rng = np.random.default_rng(5); S = {X: int(rng.integers(-999, 999)) for X in range(16)}   # bits A=1 B=2 C=4 D=8, E in every set
I = lambda p, q, k: S[k | p]+S[k | q]-S[k]-S[k | p | q]
check('identity xE = x1+x2-x3+y-I(B:C|AE)-I(B:C|DE)+I(B:C|ADE) for random integers',
      I(1, 8, 0) == I(1, 8, 2)+I(1, 8, 4)-I(1, 8, 6)+I(2, 4, 0)-I(2, 4, 1)-I(2, 4, 8)+I(2, 4, 9))

# ---------- (4) finite packet: phi = c(x) on both null sheets, c = exp(-r^2/(2R^2)) in two transverse directions
print('(4) packet of finite width in two transverse directions, kappa T L = 4, a = d, b = c')
def kser(q): return sum(q**n/(math.factorial(n)*math.factorial(n+1)) for n in range(40))
for R in (1., 2.):
    K = 4/R*(gx+1); KW = 4/R*gw; dens = 2*math.pi*K*KW*R**4*np.exp(-(K*R)**2)    # |c^|^2 d^2k in the unitary normalisation
    f = lambda r: sum(C*quadv(.5, .5, lambda v: (r*(1-k*k/4)*kser((1-k*k/4)*r*v))**2) for C, k in zip(dens, K))
    ref = (f(4.), f(2.)); res = []
    for n, nr in ((40, 80), (80, 160)):
        dr = (6*R+3)/nr; r = (np.arange(nr)+.5)*dr; rp = np.arange(nr+1)*dr; Lm = np.zeros((nr, nr))
        for i in range(nr):
            if i < nr-1: Lm[i, i+1] += rp[i+1]/(r[i]*dr*dr); Lm[i, i] -= rp[i+1]/(r[i]*dr*dr)
            if i > 0: Lm[i, i-1] += rp[i]/(r[i]*dr*dr); Lm[i, i] -= rp[i]/(r[i]*dr*dr)
        M = np.eye(nr)+Lm/4; e = 4./n/n/4; inv = np.linalg.inv(np.eye(nr)-e*M); A1 = inv@(np.eye(nr)+e*M)   # phi_{rV} = M phi
        row = np.ones((n+1, 1))*np.exp(-r**2/(2*R*R)); base = row[0].copy(); keep = {}
        for i in range(n):
            new = np.zeros_like(row); new[0] = base
            for j in range(n): new[j+1] = A1@(new[j]+row[j+1])-row[j]
            row = new; keep[i+1] = row
        om = trap((np.arange(n)+.5)/n, .5, .5)/n
        X = lambda i: float(np.sum(om[:, None]*(np.diff(keep[i], axis=0)*n)**2*(2*math.pi*r*dr)[None])); res.append((X(n), X(n//2)))
    er = [max(abs(x/z-1) for x, z in zip(q, ref)) for q in res]
    check('width %g: Fourier sum xE = %.5g, x1 = x2 = %.5g, ratio %.4f; finite differences, errors %.1e -> %.1e' % (R, ref[0], ref[1], ratio(ref[0], ref[1], ref[1]), er[0], er[1]),
          er[1] < 4e-3 and er[1] < .4*er[0] and ratio(ref[0], ref[1], ref[1]) > 1.5)

# ---------- (5) free waves phi_UV = +phi: largest xE/(x1/p1+x2/p2+x3/p3+y) over all waves; root law for all waves <=> < 1 for all p with p1+p2+p3 = 1
def k1(q, s): return sum((-s*q)**n/(math.factorial(n)*math.factorial(n+1)) for n in range(70))
def comp(cuts, n):
    x, w = np.polynomial.legendre.leggauss(n); X = []; W = []
    for p, q in zip(cuts[:-1], cuts[1:]):
        if q-p > 1e-9: X.append(.5*(q-p)*x+.5*(p+q)); W.append(.5*(q-p)*w)
    return np.concatenate(X), np.concatenate(W)
def leg(n, x): return np.polynomial.legendre.legvander(x, n-1)*np.sqrt(2*np.arange(n)+1)
def formsA(a, b, c, d, deg, s=1, nq=24, ni=40):          # data on U=T and V=0: Legendre polynomials; exact Riemann kernels; s=-1: concave potential
    L = a+d; T = b+c; v, wv = comp(sorted([0, a, d, L]), nq); u, wu = comp(sorted([0, b, c, T]), nq)
    wA = wv*trap(v, a, d); wB = wu*trap(u, b, c); n = deg; x, w = np.polynomial.legendre.leggauss(ni); x = .5*(x+1); w = .5*w
    V1 = v[:, None]*x[None]; Pv = leg(n, 2*V1.ravel()/L-1).reshape(len(v), ni, n)
    def h(tau):
        M = np.zeros((len(v), 1+2*n)); M[:, 0] = -s*tau*k1(tau*v, s); M[:, 1:1+n] = leg(n, 2*v/L-1)
        M[:, 1:1+n] -= np.einsum('ij,ijk->ik', s*v[:, None]*w[None]*tau*k1(tau*(v[:, None]-V1), s), Pv)
        t = tau*x; M[:, 1+n:] -= (s*tau*w[None]*(tau-t)[None]*k1((tau-t)[None]*v[:, None], s))@leg(n, 2*t/T-1); return M
    q = lambda tau: (lambda M: M.T@(wA[:, None]*M))(h(tau)); P = leg(n, 2*u/T-1)
    Y = np.zeros((1+2*n,)*2); Y[1+n:, 1+n:] = P.T@(wB[:, None]*P); return q(T), q(T-b), q(T-c), q(0.0), Y
def formsB(a, b, c, d, n):                               # finite differences, data = grid values
    L = a+d; T = b+c; dv = L/n; du = T/n; ib, ic = int(round(b/du)), int(round(c/du)); N = 2*n+1
    row = np.zeros((n+1, N)); row[np.arange(n+1), np.arange(n+1)] = 1; om = trap((np.arange(n)+.5)*dv, a, d)*dv
    def x(r): h = np.diff(r, axis=0)/dv; return h.T@(om[:, None]*h)
    keep = {0: x(row)}; e = du*dv/4
    for i in range(1, n+1):
        new = np.zeros_like(row); new[0, n+i] = 1
        for j in range(n): new[j+1] = ((1-e)*(new[j]+row[j+1])-(1+e)*row[j])/(1+e)
        row = new
        if i in (n, n-ib, n-ic): keep[i] = x(row)
    D = np.zeros((n, N)); D[0, n+1] = 1; D[0, 0] = -1
    for i in range(1, n): D[i, n+1+i] = 1; D[i, n+i] = -1
    D /= du; ob = trap((np.arange(n)+.5)*du, b, c)*du; return keep[n], keep[n-ib], keep[n-ic], keep[0], D.T@(ob[:, None]*D)
def lam(Fm, p):
    B = Fm[1]/p[0]+Fm[2]/p[1]+Fm[3]/p[2]+Fm[4]; s = 1/np.sqrt(np.diag(B)); B = B*s[:, None]*s; A = Fm[0]*s[:, None]*s
    C = np.linalg.inv(np.linalg.cholesky(.5*(B+B.T)+1e-12*np.eye(len(B)))); return float(np.linalg.eigvalsh(C@(.5*(A+A.T))@C.T)[-1])
def worst(Fm, lo=1e-3):                                  # maximum over the weights p: grid, then shrinking steps
    best = (0, None)
    for i in range(9):
        for j in range(9-i):
            p = np.maximum(np.array([i, j, 8-i-j])/8, lo); p /= p.sum(); best = max(best, (lam(Fm, p), tuple(p)))
    h = 1.0
    while h > .02:
        new = best
        for z in ((h, 0, 0), (-h, 0, 0), (0, h, 0), (0, -h, 0), (0, 0, h), (0, 0, -h)):
            p = np.maximum(np.array(best[1])*np.exp(z), lo); p /= p.sum(); new = max(new, (lam(Fm, p), tuple(p)))
        if new[0] > best[0]+1e-9: best = new
        else: h /= 2
    return best
print('(5) free waves, numerical search (no proof): 24 shapes, two methods, two resolutions each')
top = dict.fromkeys('A10 A16 B20 B40'.split(), 0); eqp = dict(top); dif = 0
for T in (.5, 1, 2, 4, 8, 16):
    for ra in (.5, .2):
        for rb in (.5, .2):
            sh = (ra, rb*T, (1-rb)*T, 1-ra); val = {}
            for name, Fm in (('A10', formsA(*sh, 10)), ('A16', formsA(*sh, 16)), ('B20', formsB(*sh, 20)), ('B40', formsB(*sh, 40))):
                val[name] = worst(Fm)[0]; top[name] = max(top[name], val[name]); eqp[name] = max(eqp[name], lam(Fm, (1/3,)*3))
            dif = max(dif, abs(val['A16']-val['B40']))
print('   largest value over weights:', {k: round(z, 4) for k, z in top.items()}, ' at three equal weights:', {k: round(z, 4) for k, z in eqp.items()}, ' largest difference A16-B40: %.4f' % dif)
check('all 24 values below 1 in both methods and both resolutions', max(top.values()) < 1 and dif < .01)
cc = worst(formsA(.5, .5, .5, .5, 10, s=-1)); check('   control: concave potential, kappa T L = 1: the same search finds a violation, value %.3f' % cc[0], cc[0] > 1.2)
rng = np.random.default_rng(1); m = []; num = 260
for i in range(num):
    T = math.exp(rng.uniform(math.log(.01), math.log(50))); ra, rb = rng.choice([1, 2, 4, 7, 10, 14, 17, 20], 2)/40
    m.append((worst(formsA(ra, rb*T, (1-rb)*T, 1-ra, 12 if T < 15 else 20))[0], T))
check('%d random shapes, first method only, 0.01 < kappa T L < 50: largest value 1 - %.1e' % (num, 1-max(m)[0]), max(m)[0] < 1)
print('time %.0f s' % (time.time()-t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT NOT PASSED'); sys.exit(0 if ok else 1)
