import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
M=lambda s:C.append(nbf.v4.new_markdown_cell(s)); P=lambda s:C.append(nbf.v4.new_code_cell(s))
M("""# How well can goals alone predict a Premier League match?
Data: match results for the 2023-24, 2024-25 and 2025-26 Premier League seasons from football-data.co.uk (380 matches each), with Bet365 closing odds.
Source: https://www.football-data.co.uk/englandm.php

Plan: fit a Poisson goals model, choose its two tuning values on 2024-25, then forecast 2025-26 one match day at a time using only earlier results.""")
P("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import poisson
frames=[]
for s in ["2324","2425","2526"]:
    f=pd.read_csv(f"data/E0_{s}.csv",encoding="utf-8-sig").dropna(subset=["FTHG","FTAG"]); f["season"]=s; frames.append(f)
d=pd.concat(frames,ignore_index=True)
d["Date"]=pd.to_datetime(d.Date,dayfirst=True)
d=d.sort_values("Date").reset_index(drop=True)
teams=sorted(set(d.HomeTeam)|set(d.AwayTeam)); idx={t:i for i,t in enumerate(teams)}; K=len(teams)
d["h"]=d.HomeTeam.map(idx); d["a"]=d.AwayTeam.map(idx)
print(d.groupby("season").size().to_string())
g=d.groupby("season")[["FTHG","FTAG"]].agg(["mean","var"]); print(g.round(3).to_string())
for s,f in d.groupby("season"): print(s,"home %.1f%% draw %.1f%% away %.1f%%"%tuple(100*(f.FTR==k).mean() for k in "HDA"))""")
M(r"""## 1. The model
Home goals $X$ and away goals $Y$ in a match between teams $i$ and $j$ are Poisson:
$$X\sim\mathrm{Pois}(\lambda),\;\log\lambda=\mu+\gamma+\alpha_i-\beta_j,\qquad Y\sim\mathrm{Pois}(\nu),\;\log\nu=\mu+\alpha_j-\beta_i.$$
$\alpha$ is attack, $\beta$ is defence and $\gamma$ is home advantage. Older matches count less, with weight $w_m=2^{-t_m/H}$ for a match $t_m$ days old and half-life $H$. We maximise
$$\sum_m w_m\left[x_m\log\lambda_m-\lambda_m+y_m\log\nu_m-\nu_m\right]-\tau\left(\lVert\alpha\rVert^2+\lVert\beta\rVert^2\right).$$
The penalty $\tau$ pulls teams with little data, such as promoted sides, towards an average team.""")
P("""def fit(tr,asof,H,tau,x0=None):
    w=0.5**((asof-tr.Date).dt.days.to_numpy()/H)
    h=tr.h.to_numpy(); a=tr.a.to_numpy(); x=tr.FTHG.to_numpy(float); y=tr.FTAG.to_numpy(float)
    def f(p):
        mu,gam=p[0],p[1]; al=p[2:2+K]; be=p[2+K:]
        l=np.exp(mu+gam+al[h]-be[a]); v=np.exp(mu+al[a]-be[h])
        nll=-np.sum(w*(x*np.log(l)-l+y*np.log(v)-v))+tau*(al@al+be@be)
        rl=w*(x-l); rv=w*(y-v)
        ga=np.bincount(h,rl,K)+np.bincount(a,rv,K); gb=-np.bincount(a,rl,K)-np.bincount(h,rv,K)
        grad=np.concatenate([[rl.sum()+rv.sum(),rl.sum()],ga-2*tau*al,gb-2*tau*be])
        return nll,-grad
    return minimize(f,np.zeros(2+2*K) if x0 is None else x0,jac=True,method="L-BFGS-B").x
G=np.arange(11)
def probs(p,i,j):
    mu,gam=p[0],p[1]; al=p[2:2+K]; be=p[2+K:]
    M_=np.outer(poisson.pmf(G,np.exp(mu+gam+al[i]-be[j])),poisson.pmf(G,np.exp(mu+al[j]-be[i])))
    M_/=M_.sum()
    return np.array([np.tril(M_,-1).sum(),np.trace(M_),np.triu(M_,1).sum()]),M_""")
M(r"""## 2. Scoring the forecasts
For home, draw and away probabilities $p$ and the outcome indicator $o$, the ranked probability score respects the order of the three results:
$$\mathrm{RPS}=\frac12\sum_{k=1}^{2}\Big(\sum_{r\le k}(p_r-o_r)\Big)^2,$$
and the log loss is $-\log p_{\text{actual}}$. Lower is better for both.""")
P("""def outcome(f): return f.FTR.map({"H":0,"D":1,"A":2}).to_numpy()
def rps(P_,o):
    O=np.eye(3)[o]; c=np.cumsum(P_-O,axis=1)[:,:2]; return (c**2).sum(1)/2
def ll(P_,o): return -np.log(P_[np.arange(len(o)),o])
def walk(season,H,tau):
    test=d[d.season==season]; out=np.zeros((len(test),3)); mats=[]; x0=None; k=0
    for day,block in test.groupby("Date",sort=True):
        x0=fit(d[d.Date<day],day,H,tau,x0)
        for r in block.itertuples():
            out[k],m=probs(x0,r.h,r.a); mats.append(m); k+=1
    return test,out,mats""")
M("## 3. Choose half-life and penalty on 2024-25 only")
P("""grid=[]
for H in [90,180,365,730]:
    for tau in [0.5,2,5]:
        t,pr,_=walk("2425",H,tau); grid.append((H,tau,rps(pr,outcome(t)).mean(),ll(pr,outcome(t)).mean()))
gr=pd.DataFrame(grid,columns=["half_life","tau","rps","logloss"]); print(gr.round(4).to_string(index=False)); gr.to_csv("validation_grid.csv",index=False)
best=gr.loc[gr.rps.idxmin()]; H,tau=best.half_life,best.tau; print("chosen: half-life",int(H),"days, tau",tau)""")
M(r"""## 4. Test on 2025-26
Compare with two references. The base rate gives every match the home, draw and away frequencies of the two earlier seasons. The market uses Bet365 closing odds, with the bookmaker margin removed by scaling $1/\text{odds}$ to sum to one.""")
P("""test,pm,mats=walk("2526",H,tau); o=outcome(test)
prev=d[d.season!="2526"]; base=np.tile([(prev.FTR==k).mean() for k in "HDA"],(len(test),1))
inv=1/test[["B365CH","B365CD","B365CA"]].to_numpy(float); mkt=inv/inv.sum(1,keepdims=True)
ok=~np.isnan(mkt).any(1); print("matches with closing odds:",ok.sum(),"of",len(test)); print("mean bookmaker margin %.1f%%"%(100*(inv[ok].sum(1)-1).mean()))
S={"base rate":base,"Poisson model":pm,"Bet365 closing":mkt}
res=pd.DataFrame([(n,rps(q[ok],o[ok]).mean(),ll(q[ok],o[ok]).mean(),100*(q[ok].argmax(1)==o[ok]).mean()) for n,q in S.items()],columns=["forecast","rps","logloss","accuracy_pct"])
print(res.round(4).to_string(index=False)); res.to_csv("results.csv",index=False)
rng=np.random.default_rng(22)
def ci(a,b):
    diff=rps(a[ok],o[ok])-rps(b[ok],o[ok]); n=len(diff)
    s=diff[rng.integers(0,n,(10000,n))].mean(1); return diff.mean(),*np.percentile(s,[2.5,97.5])
for lab,a,b in [("model minus base rate",pm,base),("model minus market",pm,mkt)]:
    print("%s RPS: %.4f (95%% bootstrap %.4f to %.4f)"%(lab,*ci(a,b)))
gap=(rps(base[ok],o[ok]).mean()-rps(pm[ok],o[ok]).mean())/(rps(base[ok],o[ok]).mean()-rps(mkt[ok],o[ok]).mean())
print("share of the base-rate-to-market gap closed by the model: %.0f%%"%(100*gap))
print("matches where a draw was the model's most likely result:",int((pm.argmax(1)==1).sum()),"; actual draws:",int((o==1).sum()))""")
M("## 5. Where does the Poisson assumption strain?")
P("""exp=sum(m[:4,:4] for m in mats)
obs=np.array([[((test.FTHG==i)&(test.FTAG==j)).sum() for j in range(4)] for i in range(4)])
tab=pd.DataFrame([(f"{i}-{j}",int(obs[i,j]),exp[i,j]) for i,j in [(0,0),(1,0),(0,1),(1,1),(2,1),(2,0)]],columns=["score","observed","expected"])
print(tab.round(1).to_string(index=False)); tab.to_csv("scorelines.csv",index=False)
print("mean P(draw) %.3f, observed draw share %.3f"%(pm[:,1].mean(),(o==1).mean()))""")
M("## 6. Team strengths at the end of 2025-26")
P("""end=d.Date.max()+pd.Timedelta(days=1); p=fit(d,end,H,tau)
now=sorted(set(test.HomeTeam))
st=pd.DataFrame({"team":now,"attack":[p[2+idx[t]] for t in now],"defence":[p[2+K+idx[t]] for t in now]})
st["net"]=st.attack+st.defence; st=st.sort_values("net",ascending=False); print(st.round(3).to_string(index=False)); st.to_csv("strengths.csv",index=False)
print("home advantage: home sides score %.2f times the rate of an equal away side"%np.exp(p[1]))""")
P("""pick=np.where(ok)[0]
def calib(q):
    pr=q[pick].ravel(); hit=np.eye(3)[o[pick]].ravel(); b=np.minimum((pr*5).astype(int),4)
    return pd.DataFrame([(pr[b==k].mean(),hit[b==k].mean(),(b==k).sum()) for k in range(5) if (b==k).sum()>0],columns=["predicted","observed","n"])
cal=calib(pm); print(cal.round(3).to_string(index=False)); cal.to_csv("calibration.csv",index=False)
plt.figure(figsize=(4.5,4.5)); plt.plot([0,1],[0,1],c="grey",lw=.8); plt.plot(cal.predicted,cal.observed,"o-"); plt.xlabel("forecast probability"); plt.ylabel("observed share"); plt.title("Calibration, 2025-26"); plt.tight_layout(); plt.show()""")
M("""## Limits
The model sees only goals. It knows nothing about injuries, transfers, shots or rest days, and promoted teams start as average sides, which is likely generous to them. One test season of 380 matches is a small sample. This is a forecasting exercise and is not betting advice.""")
nb.cells=C; nbf.write(nb,"football_poisson.ipynb")
