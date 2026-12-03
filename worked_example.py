# Code for the manuscript "Interfacial Thermal Resistance and Volumetric Heat Capacity Bound the Wall Heat Flux of an Aqueous Ternary Nanoparticle Dispersion over a Stretching Cone"
# submitted to Thermophysics and Aeromechanics.
# Repository: https://github.com/msvdsudarsan/cone-boundary-layer-dynamics
# Archived release (Zenodo): https://doi.org/10.5281/zenodo.24753327
"""Dimensional worked example: dilute (3 vol%) Cu-Al2O3-TiO2/water dispersion
over a stretching permeable cone with molecular wall-water Kapitza resistance.
Solves the full coupled BVP (lambda>0) with RK4 shooting and scipy solve_bvp,
checks refinement, the exact suction benchmark, the heat-flux bounds and Q_min."""
import json, csv, sys, numpy as np
sys.path.insert(0, '.')
import cone_dynamics as cd

OUT = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.append(s)

P0 = cd.baseline()
nu = P0['Pr']*P0['kf']/(P0['rf']*P0['cf'])          # 9.12e-7 m^2/s
DT = 20.0                                             # K
rcf = P0['rf']*P0['cf']

def dims(phi, c, S, B0, N1, lK, lam=1.0, Rd=0.0, Q=0.0, n=4.8):
    P = dict(P0); P.update(p1=phi, p2=phi, p3=phi, n=n, Rd=Rd, Q=Q, lam=lam, S=S)
    P = cd.ratios(P)
    g = np.sqrt(8*c/nu)
    P['M'] = P0['sf']*B0**2/(2*P0['rf']*c)
    P['L1'] = N1*g
    BiK = lK*g
    P['L2'] = BiK*(P['A5']+Rd)
    P['BiK'] = BiK; P['c'] = c; P['B0'] = B0; P['lK'] = lK; P['N1'] = N1
    P['vw'] = S*np.sqrt(nu*c/2)
    return P

def solve(P, einf=20.0, h=0.0025):
    # collocation first (robust), then RK4 shooting seeded from it
    bv = cd.solve_scipy_bvp(P, einf)
    a, b, ok = cd.newton_ab(bv['a'], bv['b'], P, einf, h)
    sh = None
    if ok:
        o = cd.integ(a, b, P, einf, h)
        sh = dict(a=a, b=b, finf=o['y'][0], Nu=-(P['A5']+P['Rd'])*b)
    return bv, sh

def profile(P, a, b, einf, h=0.0025):
    N = round(einf/h); y = np.array([P['S'], P['lam']+P['L1']*a, a, 1+P['L2']*b, b])
    Y = [y.copy()]
    for i in range(N):
        k1=cd.rhs(y,P);k2=cd.rhs(y+0.5*h*k1,P);k3=cd.rhs(y+0.5*h*k2,P);k4=cd.rhs(y+h*k3,P)
        y = y+(h/6)*(k1+2*k2+2*k3+k4); Y.append(y.copy())
    return np.linspace(0, einf, N+1), np.array(Y)

def report(P, tag, einf=20.0):
    bv, sh = solve(P, einf)
    eta, Y = profile(P, sh['a'], sh['b'], einf)
    kap = 4*(P['A5']+P['Rd'])
    Qloc = P['Pr']*P['A4']**2*Y[:,0]**2/(4*kap) + P['A4']*Y[:,1]/2
    Qmin = Qloc.min()
    finf = sh['finf']; Qc = P['Pr']*P['A4']**2*finf**2/(4*kap)
    Nu = sh['Nu']; g = np.sqrt(8*P['c']/nu)
    qw = Nu*P0['kf']*DT*g
    RK = P['lK']/P0['kf']; rc = P['A4']*rcf
    low = DT/(2/(rc*P['vw'])+RK)
    up = DT/RK if RK > 0 else np.inf
    Lam = RK*rc*P['vw']/2
    qws = DT/(1/(rc*P['vw'])+RK)
    th0 = 1+P['L2']*sh['b']
    # refinement
    _, sh2 = solve(P, 30.0, 0.00125)
    d = dict(case=tag, phi_total=3*P['p1'], c=P['c'], lam=P['lam'], S=P['S'], vw_mm_s=P['vw']*1e3,
             B0_T=P['B0'], M=P['M'], N1_m=P['N1'], L1=P['L1'], lK_m=P['lK'], BiK=P['BiK'], L2=P['L2'],
             A1=P['A1'], A2=P['A2'], A3=P['A3'], A4=P['A4'], A5=P['A5'],
             rho_thnf=P['A1']*P0['rf'], rhocp_thnf=rc,
             finf=finf, Qc=Qc, Qmin=Qmin, theta0=th0, wall_jump_K=(1-th0)*DT, fpp0=sh['a'], thp0=sh['b'],
             Nu=Nu, Nu_bvp=bv['Nu'], Nu_refined=sh2['Nu'], qw=qw, q_low=low, q_up=up, Lambda=Lam, q_suction_exact=qws,
             bounds_ok=bool(low <= qw*(1+1e-12) and qw < up))
    log(f"--- {tag}")
    for k, v in d.items(): log(f"  {k:16s} = {v}")
    return d, eta, Y

rows = []
log("Water (Table of property inputs): nu_f =", nu, " (rho cp)_f =", rcf)
log("B0 needed for M=0.6 at c=1 s^-1:", np.sqrt(2*P0['rf']*1.0*0.6/P0['sf']), "T")
log("L2=0.2 at 30 vol%: implied l_K at c=1 =", 0.2/(np.sqrt(8/nu)*(cd.ratios(dict(P0))['A5']+0.1))*1e6, "um")
base = dict(c=1.0, S=1.0, B0=1.0, N1=0.0)
main = None
for tag, lK in [("molecular l_K=3 nm", 3e-9), ("molecular l_K=12 nm", 12e-9),
                ("apparent l_K=4.2 um", 4.2e-6), ("apparent l_K=150 um", 150e-6)]:
    d, eta, Y = report(dims(0.01, lK=lK, **base), tag); rows.append(d)
    if lK == 12e-9: main = (eta, Y)
for c in [0.1, 10.0]:
    d, _, _ = report(dims(0.01, c=c, S=1.0, B0=1.0, N1=0.0, lK=12e-9), f"l_K=12 nm, c={c}"); rows.append(d)
d, _, _ = report(dims(0.01, c=1.0, S=1.0, B0=1.0, N1=20e-9, lK=12e-9), "l_K=12 nm, N1=20 nm"); rows.append(d)
d, _, _ = report(dims(0.10, lK=12e-9, **base), "30 vol% comparison, l_K=12 nm"); rows.append(d)
d, _, _ = report(dims(0.0, lK=12e-9, **base), "pure water, l_K=12 nm"); rows.append(d)

# magnetic-field sensitivity (B0 = 0 and 2 T) at the main case
for B0 in [0.0, 2.0]:
    Pm = dims(0.01, c=1.0, S=1.0, B0=B0, N1=0.0, lK=12e-9)
    a_, b_, ok_ = cd.newton_ab(-0.5, -1.5, Pm, 20.0, 0.0025)
    log('--- B0 =', B0, 'T: M =', Pm['M'], ' Nu =', -(Pm['A5']+Pm['Rd'])*b_, ' converged =', ok_)
# cold-start shooting check of the main case
Pm = dims(0.01, lK=12e-9, **base)
for e_, h_ in [(15.0, 0.005), (20.0, 0.0025), (30.0, 0.00125)]:
    a_, b_, ok_ = cd.newton_ab(-0.5, -1.5, Pm, e_, h_)
    log('--- cold-start shooting eta_inf =', e_, 'h =', h_, ': fpp0 =', a_, ' thp0 =', b_, ' Nu =', -(Pm['A5'])*b_)

# exact suction benchmark (lambda=0, Q=0) at the dimensional main case
P = dims(0.01, lK=12e-9, lam=0.0, **base)
bv, sh = solve(P, 20.0)
g = np.sqrt(8/nu); rc = P['A4']*rcf
qnum = sh['Nu']*P0['kf']*DT*g
qex = DT/(1/(rc*P['vw'])+12e-9/P0['kf'])
log("--- exact suction benchmark lambda=0,Q=0: q_num =", qnum, " q_exact =", qex, " rel diff =", abs(qnum-qex)/qex,
    " finf =", sh['finf'])
bench = dict(q_num=qnum, q_exact=qex, rel=abs(qnum-qex)/qex)

with open('verification_output/worked_example_results.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
json.dump(dict(rows=rows, benchmark=bench), open('verification_output/worked_example_results.json', 'w'), indent=1, default=float)
eta, Y = main
np.savetxt('verification_output/worked_example_profile.csv', np.column_stack([eta, Y])[::20], delimiter=',',
           header='eta,f,fp,fpp,theta,thetap', comments='')
open('verification_output/worked_example_log.txt', 'w').write('\n'.join(OUT)+'\n')
