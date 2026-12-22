import json,re,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
LINK="github.com/Dionlucil/football-poisson"
li=["""Part 1 of 4. Can goals alone predict Premier League matches?

I took three seasons of results, 1,140 matches, from football-data.co.uk. The question is how much you can say about a match knowing only the goals each team has scored and conceded before it.

The test is the 2025-26 season, forecast one match day at a time using earlier results only. 42.6% of those matches were home wins, 27.4% draws and 30.0% away wins. Method next.

#DataScience #FootballAnalytics #Statistics #DataAnalysis""",
"""Part 2 of 4. Method and equations.

Each team's goals are modelled as Poisson. The home side's expected goals depend on a base rate, home advantage, its attack strength and the opponent's defence strength. Older matches count for less, with a half-life, and a small penalty pulls teams with little data towards average.

I chose the half-life (365 days) and the penalty on 2024-25 only, then scored 2025-26 with the ranked probability score and log loss. The references are the past home, draw and away frequencies, and Bet365 closing odds with the margin removed.

#Statistics #Python #DataScience""",
"""Part 3 of 4. What the model thinks of each team.

The chart shows fitted attack and defence strength at the end of 2025-26. Arsenal come out on top, mostly through defence, and Manchester City are second with the strongest attack. Burnley and Wolves sit at the bottom on both.

Home sides score about 1.19 times as often as an equal team playing away.

#DataVisualization #FootballAnalytics #DataScience""",
"""Part 4 of 4. Results.

On the 380 matches of 2025-26 the ranked probability score (lower is better) was 0.228 for base rates, 0.210 for the model and 0.205 for Bet365 closing odds. The model picked the right result 47.6% of the time against 49.7% for the odds.

Its weak spot is draws. There were 104, yet a draw was never its most likely result, and it gave draws 23.6% on average against 27.4% observed.

Caveats: one test season, goals only, nothing on injuries or transfers, and promoted teams start as average sides. This is not betting advice.

Notebook, README and cards: """+LINK+"""

#DataScience #FootballAnalytics #Python"""]
x=["Part 1 of 4. Can goals alone predict Premier League matches? Three seasons, 1,140 matches. The test is 2025-26, forecast one match day at a time from earlier results only. #DataScience #FootballAnalytics",
"Part 2 of 4. Goals as Poisson: attack, defence, home advantage, older matches down-weighted (half-life 365 days, chosen on 2024-25). Scored by ranked probability score against base rates and Bet365 closing odds. #Statistics #Python",
"Part 3 of 4. Fitted strengths at the end of 2025-26: Arsenal top, mostly through defence; Man City second with the best attack; Burnley and Wolves at the bottom. Home sides score 1.19 times as often. #DataVisualization #FootballAnalytics",
"Part 4 of 4. RPS on 2025-26 (lower is better): base rate 0.228, model 0.210, Bet365 0.205. A draw was never its top pick, though 104 matches were drawn. One season, goals only. "+LINK+" #DataScience"]
th=["Part 1 of 4. Can goals alone predict Premier League matches? I took three seasons, 1,140 matches, and forecast 2025-26 one match day at a time using only earlier results. 42.6% were home wins, 27.4% draws and 30.0% away wins.",
"Part 2 of 4. Each team's goals are Poisson, driven by its attack, the other side's defence and home advantage. Older matches count for less. I tuned the half-life (365 days) and a small penalty on 2024-25 only, then compared with base rates and Bet365 closing odds.",
"Part 3 of 4. Fitted strengths at the end of 2025-26. Arsenal come out on top, mostly through defence, Manchester City are second with the strongest attack, and Burnley and Wolves sit at the bottom. Home sides score about 1.19 times as often as an equal away side.",
"Part 4 of 4. Ranked probability score on 2025-26, lower is better: base rates 0.228, model 0.210, Bet365 closing odds 0.205. Draws are the weak spot, never its top pick despite 104 of them. One season, goals only. Notebook: "+LINK]
json.dump({str(i+1):{"li":li[i],"x":x[i],"th":th[i],"ig":li[i]} for i in range(4)},open("posts.json","w",encoding="utf-8"),indent=1,ensure_ascii=False)
for i in range(4): print(i+1,"x",len(re.sub(r"github\.com\S+","x"*23,x[i])),"th",len(th[i]),"li",len(li[i]))
body=[re.sub(r"\n\n#.*$","",t,flags=re.S).split("\n\n",1)[1] for t in li]
body[3]=body[3].split("\n\nNotebook, README")[0]
parts=["## "+h+"\n\n"+b for h,b in zip(["Question and data","Method","Team strengths","Results"],body)]
open("README.md","w",encoding="utf-8").write("# Can goals alone predict Premier League matches?\n\n"+"\n\n".join(parts)+"""

![strengths](figures/strengths.png)

The chosen penalty was the smallest value tried, and the validation scores for half-lives of one and two years were almost the same.

Tables: `results.csv`, `validation_grid.csv`, `scorelines.csv`, `calibration.csv`, `strengths.csv`.

## Files

- `football_poisson.ipynb` notebook with equations and all outputs
- `build.py` builds the notebook, `cards.py` draws the cards, `posts.py` writes the post text
- `data/` the three season files
- `figures/`, `cards/`

Run: `python build.py`, then `python -m jupyter nbconvert --to notebook --execute --inplace football_poisson.ipynb`.

## Data

football-data.co.uk, England Premier League results and odds: https://www.football-data.co.uk/englandm.php
""")
