# Still Too Conservative?

Are NFL coaches still leaving wins on the field on fourth down? I built the models to check, using 611,241 plays from 2014 through week 12 of 2026.

![Go rate when going is clearly right, 2014 to 2025](go_rate.png)

## What I found

- **Coaches got braver, then leveled off.** When going for it adds at least 2 points of win probability, teams went 27% of the time in 2014 and 53% in 2025
- **4th and 1 is mostly solved.** The gap that's left is mostly 4th and 2 to 6, inside the opponent's 20, and in a team's own half
- **It's still worth about 0.3 to 0.4 wins per team per season**

## How it works

1. **Conversion model:** logistic regression on 3rd and 4th downs, checked by leaving one season out
2. **Win probability model:** gradient boosting on score, clock, field position, timeouts and spread
3. **Kicking models:** field goal make rate and where punts land

Each fourth down gets a win probability for going, punting and kicking. On the 2025 holdout, my win probability model scores a 0.162 Brier, a bit behind nflverse's Vegas model at 0.158.

## Run it

```
pip install nflreadpy pandas polars statsmodels scikit-learn matplotlib jupyter
python presentation/build_data.py
quarto render presentation/presentation.qmd
```

To see the slides, download `presentation/presentation.html` and open it in a browser.

## Caveats

This is descriptive, not causal. Coaches know about injuries, weather and matchups that the data doesn't.

Final project for UConn STAT 3255, Fall 2026. Data from [nflverse](https://github.com/nflverse).
