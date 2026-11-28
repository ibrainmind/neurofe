"""Reviewer's independent checks for S1 (does not import the worker's code)."""
import json, numpy as np, sympy as sp, torch
from scipy import signal
from syn_brain.core import node
from syn_brain.scripts.jr_parameters_explainer import ei_params, equilibria, STUDY_POINTS

# ---- (1) independent L(s) by signal-flow (Mason) on a 3-node graph, no Jacobian
s,a,b,A,B,sP,sE,sI,k,g = sp.symbols('s a b A B sigma_P sigma_E sigma_I k gamma', positive=True)
Ha = A*a/(s+a)**2; Hb = B*b/(s+b)**2
# graph: v -> P (sP*Ha); P -> E (sE*Ha); P -> I (sI*Hb); v = E - I
L_mason = sp.simplify(sP*Ha*(sE*Ha - sI*Hb))   # single loop through two branches
lE = (A/a)**2*sP*sE; lI = (A/a)*(B/b)*sP*sI
Na = a**2/(s+a)**2; Nb = b**2/(s+b)**2
print('L match:', sp.simplify(L_mason - (lE*Na**2 - lI*Na*Nb)) == 0)
T_mason = sp.simplify(g*k*Ha/(1-L_mason))
D = (s+a)**4*(s+b)**2 - lE*a**4*(s+b)**2 + lI*a**2*b**2*(s+a)**2
print('T match:', sp.simplify(T_mason - g*k*A/a*a**2*(s+a)**2*(s+b)**2/D) == 0)

# ---- (2) torch-autograd Jacobian of node.py's sub-step RHS form (independent transcription not needed:
#           compare against node.simulate small-pulse response = dynamic truth incl. input placement)
out = {}
for name,(m,p) in STUDY_POINTS.items():
    t = ei_params(m)
    e = max(equilibria(p, m), key=lambda q: q['v'])
    # slopes
    U=500.; S=lambda z: t['vmax']/(1+np.exp(t['r']*(t['v0']-z))); dS=lambda z: t['r']*S(z)*(1-S(z)/t['vmax'])
    sech2=lambda w: 1/np.cosh(w/U)**2
    P_=e['P']; v=e['v']
    sp_=sech2(S(v))*dS(v); se=sech2(t['c2']*S(t['c1']*P_))*t['c2']*t['c1']*dS(t['c1']*P_)
    si=sech2(t['c4']*S(t['c3']*P_))*t['c4']*t['c3']*dS(t['c3']*P_)
    lamE=(t['A']/t['a'])**2*sp_*se; lamI=(t['A']/t['a'])*(t['B']/t['b'])*sp_*si
    aa,bb=t['a'],t['b']
    w=np.linspace(0,2*np.pi*200,400001)
    s_=1j*w
    Lw=lamE*(aa**2/(s_+aa)**2)**2 - lamI*(aa**2/(s_+aa)**2)*(bb**2/(s_+bb)**2)
    mag=np.abs(1-Lw); i=np.argmin(mag)
    mF=1-lamE+lamI
    # simulate small pulse with node.py (Euler, as coded), compare to continuous T and Euler-discrete T
    theta={n: torch.tensor(t[n],dtype=torch.float64) for n in node.ALL_NAMES}
    amp=1.0
    st=node.Stim('x',((node.ONSET,10,amp),),tonic=float(p))
    st0=node.Stim('x0',(),tonic=float(p))
    y=node.simulate(theta,[st,st0]).numpy()[0]
    ysim=(y[0]-y[1])[node.ONSET:node.ONSET+300]
    kappa=5e-4*t['k']*t['A']/t['a']
    num=kappa*aa**2*np.polymul(np.poly([-aa]*2),np.poly([-bb]*2))
    den=np.real(np.polymul(np.poly([-aa]*4),np.poly([-bb]*2)) - lamE*aa**4*np.concatenate([[0,0,0,0],np.poly([-bb]*2)]) + lamI*aa**2*bb**2*np.concatenate([[0,0,0,0],np.poly([-aa]*2)]))
    tt=np.arange(0,0.300+1e-12,1e-5)
    uu=np.where(tt<0.010,amp,0.)
    _,yT,_=signal.lsim((num,den),uu,tt)
    yT=yT[::100][:290]
    # sample alignment: node output at sample j is state after (j+1) ms of integration
    yT2=signal.lsim((num,den),uu,tt)[1][100::100][:290]
    err=lambda q: float(np.linalg.norm(ysim-q)/np.linalg.norm(q))
    out[name]=dict(lamE=lamE,lamI=lamI,mF=mF,mM=float(mag[i]),fstar=float(w[i]/2/np.pi),
                   relL2_sim_vs_T_aligned_start=err(yT),relL2_sim_vs_T_shift1=err(yT2),
                   roots=sorted(np.roots(den),key=lambda z:-z.real)[:2])
    print(name,{k_:(v_ if not isinstance(v_,list) else [complex(z) for z in v_]) for k_,v_ in out[name].items()})

# ---- (3) null space of theta_7 -> eta: does it touch each c_i?
def eta_of(lt):
    t=dict(ei_params(1.0)); names=['a','b','c1','c2','c3','c4','k']
    for n,vv in zip(names,lt): t[n]=np.exp(vv)
    # reuse active equilibrium via root search
    from scipy.optimize import brentq
    U=500.; p=150.
    S=lambda z: t['vmax']/(1+np.exp(t['r']*(t['v0']-z))); dS=lambda z: t['r']*S(z)*(1-S(z)/t['vmax'])
    EI=lambda P_: (t['A']/t['a']*(U*np.tanh(t['c2']*S(t['c1']*P_)/U)+p), t['B']/t['b']*U*np.tanh(t['c4']*S(t['c3']*P_)/U))
    gfun=lambda P_: t['A']/t['a']*U*np.tanh(S(EI(P_)[0]-EI(P_)[1])/U)-P_
    Ps=np.linspace(0,t['A']/t['a']*t['vmax']*1.02,6000); gs=gfun(Ps)
    rts=[brentq(gfun,Ps[j],Ps[j+1],xtol=1e-14) for j in np.where(np.sign(gs[:-1])!=np.sign(gs[1:]))[0]]
    P_=max(rts,key=lambda q:EI(q)[0]-EI(q)[1]); E,I=EI(P_); v=E-I
    sech2=lambda w: 1/np.cosh(w/U)**2
    sp_=sech2(S(v))*dS(v); se=sech2(t['c2']*S(t['c1']*P_))*t['c2']*t['c1']*dS(t['c1']*P_)
    si=sech2(t['c4']*S(t['c3']*P_))*t['c4']*t['c3']*dS(t['c3']*P_)
    return np.log([5e-4*t['k']*t['A']/t['a'],t['a'],t['b'],(t['A']/t['a'])**2*sp_*se,(t['A']/t['a'])*(t['B']/t['b'])*sp_*si])
t0=ei_params(1.0); x0=np.log([t0[n] for n in ['a','b','c1','c2','c3','c4','k']])
Jm=np.zeros((5,7)); h=1e-5
for j in range(7):
    d=np.zeros(7); d[j]=h; Jm[:,j]=(eta_of(x0+d)-eta_of(x0-d))/(2*h)
U_,sv,Vt=np.linalg.svd(Jm)
print('sv',sv); print('null space (cols a,b,c1,c2,c3,c4,k):'); print(np.round(Vt[5:],3))
