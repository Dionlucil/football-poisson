import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards",exist_ok=True); os.makedirs("figures",exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"
SRC="Data: football-data.co.uk, Premier League 2023-24 to 2025-26"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"): f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,205,sub,17.5,GREY); T(f,65,1032,SRC,11.5,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right"); return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f); Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
R=pd.read_csv("results.csv").set_index("forecast"); St=pd.read_csv("strengths.csv")
f=card(1,"Can goals alone predict\nPremier League matches?","A simple model, tested on a season it was not tuned on.")
for xx,big,small in [(65,"1,140","matches over\nthree seasons"),(415,"380","matches forecast\nin 2025-26"),(765,"27%","of those 2025-26\nmatches were draws")]:
    T(f,xx,330,big,34,OR,"bold"); T(f,xx,420,small,16,INK)
a=axes(f,[0.1,0.14,0.82,0.36]); v=[42.6,27.4,30.0]
a.bar(["home win","draw","away win"],v,color=[NAVY,OR,"#9aa6bd"],width=0.55)
for i,x in enumerate(v): a.text(i,x+0.8,"%.1f%%"%x,ha="center",fontsize=15,color=INK)
a.set_ylabel("share of 2025-26 matches (%)",fontsize=14); save(f,"card1_question")
f=card(2,"Method and equations","Poisson goals with attack, defence and home advantage.")
def H(y_,s): T(f,65,y_,s,19.5,OR,"bold")
H(265,"Expected goals for home team i and away team j")
T(f,65,340,r"$\log\lambda=\mu+\gamma+\alpha_i-\beta_j,\qquad \log\nu=\mu+\alpha_j-\beta_i$",22)
H(430,"Fit: older matches count less (half-life H), with a penalty")
T(f,65,510,r"$\max\ \sum_m 2^{-t_m/H}\,\ell_m\ -\ \tau\,(\Vert\alpha\Vert^2+\Vert\beta\Vert^2)$",24)
H(610,"Result probabilities from the two goal counts")
T(f,65,690,r"$P(\mathrm{home\ win})=\sum_{x>y}P(X=x)\,P(Y=y)$",23)
H(785,"Ranked probability score (lower is better)")
T(f,65,870,r"$\mathrm{RPS}=\frac{1}{2}\sum_{k=1}^{2}\left(\sum_{r\leq k}(p_r-o_r)\right)^{2}$",23)
T(f,65,970,"H = 365 days and the penalty were chosen on 2024-25 only.",17)
save(f,"card2_equations")
f=card(3,"Who is strong, and where?","Fitted strengths at the end of 2025-26. Up and right is better.")
a=axes(f,[0.12,0.2,0.82,0.57])
a.scatter(St.attack,St.defence,s=90,color=NAVY); a.axhline(0,c="grey",lw=.8); a.axvline(0,c="grey",lw=.8)
off={"Arsenal":(-12,8,"right"),"Man City":(-8,10,"right"),"Liverpool":(8,4,"left"),"Tottenham":(8,-4,"left"),"West Ham":(8,0,"left"),"Burnley":(8,0,"left"),"Wolves":(8,0,"left"),"Everton":(-8,8,"right"),"Sunderland":(-8,-4,"right")}
for r in St.itertuples():
    if r.team in off:
        dx,dy,ha=off[r.team]; a.annotate(r.team,(r.attack,r.defence),xytext=(dx,dy),textcoords="offset points",ha=ha,fontsize=13,color=INK)
a.set_xlabel("attack (goals scored)",fontsize=14); a.set_ylabel("defence (goals prevented)",fontsize=14)
T(f,65,948,"Home sides score 1.19 times as often as an equal away side.",17)
T(f,65,988,"Strengths come from goals only, weighted towards recent matches.",15,GREY)
save(f,"card3_chart")
f=card(4,"Results on 2025-26","Better than base rates, a little behind the closing odds.")
for x_,s,c in [(560,"base rate",GREY),(790,"model",OR),(1015,"Bet365",NAVY)]: T(f,x_,275,s,18,c,"bold","right")
rows=[("Ranked probability score","rps","%.3f"),("Log loss","logloss","%.3f"),("Right result picked","accuracy_pct","%.1f%%")]
for i,(lab,col,fm) in enumerate(rows):
    y=360+80*i; T(f,65,y,lab,19)
    for x_,n in [(560,"base rate"),(790,"Poisson model"),(1015,"Bet365 closing")]: T(f,x_,y,fm%R.loc[n,col],21,INK,"bold","right")
T(f,65,620,"The model closed 79% of the gap from base rates to the market.",18,OR,"bold")
T(f,65,715,"Weak spot: 104 draws, but a draw was never its top pick.\nIt gave draws 23.6% on average; 27.4% happened.",18,INK)
T(f,65,830,"Limits: one test season, goals only, no injuries or transfers.\nPromoted teams start as average sides. Not betting advice.",16,GREY)
T(f,65,945,"github.com/Dionlucil/football-poisson",25,NAVY,"bold")
save(f,"card4_results")
fg,a=plt.subplots(figsize=(8,6)); a.scatter(St.attack,St.defence)
for r in St.itertuples(): a.annotate(r.team,(r.attack,r.defence),fontsize=8)
a.axhline(0,c="grey",lw=.8); a.axvline(0,c="grey",lw=.8); a.set_xlabel("attack"); a.set_ylabel("defence"); plt.tight_layout(); fg.savefig("figures/strengths.png",dpi=120)
