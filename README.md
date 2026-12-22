# Can goals alone predict Premier League matches?

## Question and data

I took three seasons of results, 1,140 matches, from football-data.co.uk. The question is how much you can say about a match knowing only the goals each team has scored and conceded before it.

The test is the 2025-26 season, forecast one match day at a time using earlier results only. 42.6% of those matches were home wins, 27.4% draws and 30.0% away wins. Method next.

## Method

Each team's goals are modelled as Poisson. The home side's expected goals depend on a base rate, home advantage, its attack strength and the opponent's defence strength. Older matches count for less, with a half-life, and a small penalty pulls teams with little data towards average.

I chose the half-life (365 days) and the penalty on 2024-25 only, then scored 2025-26 with the ranked probability score and log loss. The references are the past home, draw and away frequencies, and Bet365 closing odds with the margin removed.

## Team strengths

The chart shows fitted attack and defence strength at the end of 2025-26. Arsenal come out on top, mostly through defence, and Manchester City are second with the strongest attack. Burnley and Wolves sit at the bottom on both.

Home sides score about 1.19 times as often as an equal team playing away.

## Results

On the 380 matches of 2025-26 the ranked probability score (lower is better) was 0.228 for base rates, 0.210 for the model and 0.205 for Bet365 closing odds. The model picked the right result 47.6% of the time against 49.7% for the odds.

Its weak spot is draws. There were 104, yet a draw was never its most likely result, and it gave draws 23.6% on average against 27.4% observed.

Caveats: one test season, goals only, nothing on injuries or transfers, and promoted teams start as average sides. This is not betting advice.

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
