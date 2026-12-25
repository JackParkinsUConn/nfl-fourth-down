"""Build the small CSVs the deck reads."""
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

OUT = Path(__file__).parent / "data"
CACHE = Path(__file__).parent / "cache"
SEASONS = range(2014, 2027)
COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam",
        "defteam", "home_team", "qtr", "down", "ydstogo", "yardline_100",
        "game_seconds_remaining", "half_seconds_remaining",
        "score_differential", "posteam_timeouts_remaining",
        "defteam_timeouts_remaining", "play_type", "fourth_down_converted",
        "third_down_converted", "kick_distance", "field_goal_result",
        "spread_line", "result", "wp", "vegas_wp", "epa", "desc"]
WP_COLS = ["sd", "gsr", "hsr", "half2", "down", "ytg", "yl", "pto", "dto",
           "home", "spread", "dtr"]
rng = np.random.default_rng(42)


def load():
    """Play by play, cached."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "pbp.parquet"
    if not f.exists():
        d = [nfl.load_pbp([s]).select(COLS) for s in SEASONS]
        pl.concat(d, how="diagonal_relaxed").write_parquet(f)
    df = pd.read_parquet(f).sort_values(["game_id", "play_id"])
    plays = df[df.play_type.isin(["run", "pass"]) & df.epa.notna()]
    g = (plays.groupby(["posteam", "game_id", "season", "week"]).epa.mean()
         .reset_index().sort_values(["posteam", "season", "week"]))
    g["off_str"] = g.groupby("posteam").epa.transform(
        lambda s: s.shift(1).rolling(16, min_periods=4).mean())
    df = df.merge(g[["posteam", "game_id", "off_str"]],
                  on=["posteam", "game_id"], how="left")
    df["off_str"] = df.off_str.fillna(0)
    return df.reset_index(drop=True)


def wp_frame(sd, gsr, hsr, down, ytg, yl, pto, dto, home, spread):
    """WP features."""
    return pd.DataFrame({
        "sd": sd, "gsr": gsr, "hsr": hsr, "half2": (gsr <= 1800).astype(int),
        "down": down, "ytg": ytg, "yl": yl, "pto": pto, "dto": dto,
        "home": home, "spread": spread * np.exp(-4 * (3600 - gsr) / 3600),
        "dtr": sd * np.exp(4 * (3600 - gsr) / 3600)})[WP_COLS]


def frame_from(d):
    """WP features from real plays."""
    h = (d.posteam == d.home_team).astype(int).values
    return wp_frame(d.score_differential.values.astype(float),
                    d.game_seconds_remaining.values.astype(float),
                    d.half_seconds_remaining.values.astype(float),
                    d.down.values, d.ydstogo.values,
                    d.yardline_100.values.astype(float),
                    d.posteam_timeouts_remaining.values,
                    d.defteam_timeouts_remaining.values, h,
                    np.where(h == 1, d.spread_line, -d.spread_line))


class SpreadWP:
    """Boosted WP plus a smooth fading spread term."""

    def __init__(self):
        self.gb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=2000, l2_regularization=1.0,
            monotonic_cst=[1, 0, 0, 0, -1, -1, -1, 1, -1, 1, 1],
            random_state=1)
        self.lr = LogisticRegression()

    def _stack(self, X):
        p = np.clip(self.gb.predict_proba(X.drop(columns="spread"))[:, 1],
                    1e-4, 1 - 1e-4)
        return np.column_stack([np.log(p / (1 - p)), X.spread.values])

    def fit(self, X, y):
        self.gb.fit(X.drop(columns="spread"), y)
        self.lr.fit(self._stack(X), y)
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(self._stack(X))


def fit_wp(df):
    """Win probability model, 2025 holdout."""
    d = df[(df.qtr <= 4) & df.down.isin([1, 2, 3, 4]) & df.posteam.notna()
           & df.result.notna() & (df.result != 0) & (df.season <= 2025)]
    d = d.dropna(subset=["spread_line", "posteam_timeouts_remaining",
                         "score_differential", "half_seconds_remaining"])
    y = np.where(d.posteam == d.home_team, d.result > 0, d.result < 0)
    y = y.astype(int)
    X = frame_from(d)
    mk = SpreadWP
    tr, te = (d.season <= 2024).values, (d.season == 2025).values
    m = mk().fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    nv = d.vegas_wp.values[te]
    ok = ~np.isnan(nv)
    pd.DataFrame([
        {"model": "Mine (trained 2014-24)",
         "brier": brier_score_loss(y[te], p), "logloss": log_loss(y[te], p)},
        {"model": "nflverse vegas_wp",
         "brier": brier_score_loss(y[te][ok], nv[ok]),
         "logloss": log_loss(y[te][ok], np.clip(nv[ok], 1e-4, 1 - 1e-4))},
    ]).to_csv(OUT / "wp_holdout.csv", index=False)
    b = pd.cut(p, np.linspace(0, 1, 11))
    (pd.DataFrame({"pred": p, "obs": y[te]}).groupby(b, observed=True)
     .agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
     .to_csv(OUT / "wp_calibration.csv", index=False))
    return mk().fit(X, y)


def conv_frame(x):
    """Conversion features."""
    h = x.posteam == x.home_team
    return pd.DataFrame({
        "is4": (x.down == 4).astype(int), "ytg": x.ydstogo.clip(upper=20),
        "lytg": np.log(x.ydstogo), "yl": x.yardline_100,
        "goal": (x.ydstogo >= x.yardline_100).astype(int), "off": x.off_str,
        "spread": np.where(h, x.spread_line, -x.spread_line).astype(float),
        "season": x.season - 2014})


def fit_conv(df):
    """Conversion model on 3rd and 4th downs, leave one season out."""
    base = (df.play_type.isin(["run", "pass"]) & (df.qtr <= 4)
            & df.spread_line.notna() & (df.season <= 2025))
    a4 = df[base & (df.down == 4) & df.fourth_down_converted.notna()].copy()
    a4["y"] = a4.fourth_down_converted.astype(int)
    a3 = df[base & (df.down == 3) & df.third_down_converted.notna()].copy()
    a3["y"] = a3.third_down_converted.astype(int)
    pool = pd.concat([a4, a3])
    pool = pool[pool.half_seconds_remaining >= 120]
    XP, yP, X4 = conv_frame(pool), pool.y, conv_frame(a4)
    rows = []
    for s in range(2014, 2026):
        tr, te = pool.season != s, a4.season == s
        lr = LogisticRegression(max_iter=3000).fit(XP[tr], yP[tr])
        gb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=3,
            random_state=1).fit(XP[tr], yP[tr])
        for nm, m in [("Logistic", lr), ("Gradient boosting", gb)]:
            p = m.predict_proba(X4[te])[:, 1]
            rows.append({"season": s, "model": nm,
                         "brier": brier_score_loss(a4.y[te], p),
                         "logloss": log_loss(a4.y[te], p)})
    (pd.DataFrame(rows).groupby("model")[["brier", "logloss"]].mean()
     .reset_index().to_csv(OUT / "conv_cv.csv", index=False))
    rr = df[df.down.isin([3, 4]) & df.play_type.isin(["run", "pass"])
            & (df.qtr <= 4) & df.season.between(2014, 2025)
            & (df.yardline_100 > df.ydstogo)].copy()
    rr["conv"] = np.where(rr.down == 3, rr.third_down_converted,
                          rr.fourth_down_converted)
    rr = rr[rr.conv.notna()]
    (rr.groupby(["down", rr.ydstogo.clip(upper=10)]).conv
     .agg(["mean", "size"]).reset_index()
     .rename(columns={"ydstogo": "ytg", "mean": "rate", "size": "n"})
     .to_csv(OUT / "conv_by_dist.csv", index=False))
    a4s = a4.groupby("season").y.agg(["mean", "size"]).reset_index()
    a4s.columns = ["season", "conv_rate", "attempts"]
    a4s.to_csv(OUT / "conv_by_season.csv", index=False)
    return LogisticRegression(max_iter=3000).fit(XP, yP)


def fit_kicks(df):
    """FG make model and punt landing spot."""
    fg = df[(df.play_type == "field_goal") & df.kick_distance.notna()
            & (df.season <= 2025)]
    fgX = lambda dist, se: pd.DataFrame({
        "dist": dist, "d2": dist ** 2, "se": se - 2014,
        "sd": (se - 2014) * dist})
    fgm = LogisticRegression(max_iter=5000).fit(
        fgX(fg.kick_distance.astype(float), fg.season.astype(float)),
        (fg.field_goal_result == "made").astype(int))
    nxt = df.groupby("game_id")[["posteam", "yardline_100"]].shift(-1)
    pu = df[(df.play_type == "punt") & (df.season <= 2025)].copy()
    pu["opp_yl"] = nxt.loc[pu.index, "yardline_100"]
    pu = pu[(nxt.loc[pu.index, "posteam"] == pu.defteam) & pu.opp_yl.notna()]
    pbin = (pu.groupby(pu.yardline_100.clip(30, 99)).opp_yl.mean()
            .reindex(range(30, 100)).interpolate()
            .rolling(5, center=True, min_periods=1).mean())
    return fgm, fgX, pbin


def kickoff_spot(season):
    """Opponent yardline_100 after a score."""
    return 75 if season < 2024 else (70 if season == 2024 else 65)


def evaluate(f, wpm, cm, fgm, fgX, pbin):
    """WP of go, punt, and FG for each 4th down."""
    f = f.copy()
    h = (f.posteam == f.home_team).astype(int).values
    sp = np.where(h == 1, f.spread_line, -f.spread_line).astype(float)
    sd = f.score_differential.values.astype(float)
    gsr = f.game_seconds_remaining.values.astype(float)
    hsr = f.half_seconds_remaining.values.astype(float)
    y = f.yardline_100.values.astype(float)
    ytg = f.ydstogo.values.astype(float)
    pto = f.posteam_timeouts_remaining.values
    dto = f.defteam_timeouts_remaining.values
    one = np.ones(len(f))
    ko = np.array([kickoff_spot(s) for s in f.season])
    t = lambda s: np.maximum(gsr - s, 0)
    th = lambda s: np.maximum(hsr - s, 0)
    wp = lambda *a: wpm.predict_proba(wp_frame(*a))[:, 1]

    def opp(sd_pos, yl_opp, s):
        return 1 - wp(-sd_pos, t(s), th(s), one, np.minimum(10, yl_opp),
                      yl_opp, dto, pto, 1 - h, -sp)

    cx = pd.DataFrame({"is4": one.astype(int), "ytg": np.minimum(ytg, 20),
                       "lytg": np.log(ytg), "yl": y,
                       "goal": (ytg >= y).astype(int),
                       "off": f.off_str.values, "spread": sp,
                       "season": f.season.values - 2014})
    pc = cm.predict_proba(cx)[:, 1]
    td = ytg >= y
    new = np.maximum(y - ytg, 1)
    succ = np.where(td, opp(sd + 7, ko, 6),
                    wp(sd, t(6), th(6), one, np.minimum(10, new), new,
                       pto, dto, h, sp))
    go = pc * succ + (1 - pc) * opp(sd, 100 - y, 6)
    punt = opp(sd, np.array([pbin[int(np.clip(v, 30, 99))] for v in y]), 10)
    punt = np.where(y <= 35, np.nan, punt)
    dist = y + 17
    se = np.minimum(f.season.values, 2025).astype(float)
    pfg = fgm.predict_proba(fgX(pd.Series(dist), pd.Series(se)))[:, 1]
    miss = np.where(y + 7 <= 20, 80, 100 - (y + 7))
    fgv = pfg * opp(sd + 3, ko, 5) + (1 - pfg) * opp(sd, miss, 5)
    fgv = np.where(dist > 65, np.nan, fgv)
    f["p_conv"], f["wp_go"], f["wp_punt"], f["wp_fg"] = pc, go, punt, fgv
    f["wp_kick"] = np.nanmax(np.vstack([punt, fgv]), axis=0)
    f["gain"] = f.wp_go - f.wp_kick
    return f


def boot_ci(sub, B=1000):
    """Go rate CI, resampling games."""
    by = sub.groupby("game_id").go.agg(["sum", "size"])
    idx = rng.integers(0, len(by), (B, len(by)))
    r = by["sum"].values[idx].sum(1) / by["size"].values[idx].sum(1)
    return np.percentile(r, [2.5, 97.5])


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    wpm, cm = fit_wp(df), fit_conv(df)
    fgm, fgX, pbin = fit_kicks(df)
    models = (wpm, cm, fgm, fgX, pbin)

    f = df[(df.down == 4) & (df.qtr <= 4)
           & df.play_type.isin(["run", "pass", "punt", "field_goal"])
           & df.spread_line.notna() & df.posteam_timeouts_remaining.notna()
           & (df.season_type == "REG")].copy()
    f["choice"] = np.where(f.play_type.isin(["run", "pass"]), "go",
                           f.play_type)
    (f.groupby(["season", "choice"]).size().unstack()
     .reset_index().to_csv(OUT / "choices_by_season.csv", index=False))
    f = f[~((f.game_seconds_remaining > 1800)
            & (f.half_seconds_remaining < 40))]
    f["go"] = (f.choice == "go").astype(int)
    f = evaluate(f, *models)
    chosen = np.select([f.choice == "go", f.choice == "punt"],
                       [f.wp_go, f.wp_punt], f.wp_fg)
    chosen = np.where(np.isnan(chosen), f.wp_kick, chosen)
    best = np.nanmax(f[["wp_go", "wp_punt", "wp_fg"]].values, axis=1)
    f["lost"] = np.clip(best - chosen, 0, None)

    q = f[(f.season == 2025) & (f.choice != "go") & (f.gain >= 0.02)].copy()
    q["clock"] = (q.game_seconds_remaining - (4 - q.qtr) * 900).clip(lower=0)
    q["clock"] = q.clock.map(lambda s: f"{int(s // 60)}:{int(s % 60):02d}")
    keep = ["week", "posteam", "defteam", "qtr", "clock",
            "score_differential", "ydstogo", "yardline_100", "choice",
            "p_conv", "wp_go", "wp_punt", "wp_fg", "gain", "lost", "desc"]
    q.sort_values("lost", ascending=False)[keep].head(40).to_csv(
        OUT / "costly_2025.csv", index=False)

    rows = []
    for th in [0.01, 0.02, 0.04]:
        for s, x in f.groupby("season"):
            cg, ck = x[x.gain >= th], x[x.gain <= -th]
            lo, hi = boot_ci(cg)
            teams = x.posteam.nunique()
            rows.append({"th": th, "season": s, "n_clear_go": len(cg),
                         "go_rate": cg.go.mean(), "lo": lo, "hi": hi,
                         "n_clear_kick": len(ck),
                         "go_rate_clear_kick": ck.go.mean(),
                         "wp_left_per_team": cg.lost.sum() / teams})
    pd.DataFrame(rows).to_csv(OUT / "season_gap.csv", index=False)

    f["dist"] = pd.cut(f.ydstogo, [0, 1, 3, 6, 99],
                       labels=["1", "2-3", "4-6", "7+"])
    f["zone"] = pd.cut(f.yardline_100, [0, 20, 35, 50, 100],
                       labels=["Opp 1-20", "Opp 21-35", "Opp 36-50",
                               "Own half"])
    f["score"] = np.select(
        [f.score_differential <= -9, f.score_differential < 0,
         f.score_differential == 0, f.score_differential <= 8],
        ["Down 9+", "Down 1-8", "Tied", "Up 1-8"], "Up 9+")
    f["time"] = np.select(
        [f.game_seconds_remaining > 1800, f.game_seconds_remaining > 900,
         f.game_seconds_remaining > 300],
        ["1st half", "3rd Q", "4th Q, 5+ min"], "Final 5 min")
    cg = f[f.gain >= 0.02]
    rec = cg[cg.season.between(2023, 2025)]
    parts = []
    for v in ["dist", "zone", "score", "time"]:
        t = (rec.groupby(v, observed=True)
             .agg(n=("go", "size"), go_rate=("go", "mean"),
                  wp_left=("lost", "sum")).reset_index()
             .rename(columns={v: "level"}))
        t["share"] = t.wp_left / t.wp_left.sum()
        t["var"] = v
        parts.append(t)
    pd.concat(parts).to_csv(OUT / "where_gap.csv", index=False)

    (cg[cg.season == 2025].groupby("posteam")
     .agg(n=("go", "size"), go_rate=("go", "mean"))
     .sort_values("go_rate").reset_index()
     .to_csv(OUT / "teams_2025.csv", index=False))

    c2 = cg[cg.season <= 2025].copy()
    c2["season_c"], c2["gain_pp"] = c2.season - 2014, c2.gain * 100
    m = smf.logit("go ~ season_c + gain_pp + C(dist) + C(zone) + C(score)"
                  " + C(time)", data=c2).fit(
        disp=0, cov_type="cluster",
        cov_kwds={"groups": pd.factorize(c2.game_id)[0]})
    ci = m.conf_int()
    pd.DataFrame({"term": m.params.index, "odds_ratio": np.exp(m.params),
                  "lo": np.exp(ci[0]), "hi": np.exp(ci[1]),
                  "p": m.pvalues}).to_csv(OUT / "logit_or.csv", index=False)

    grid = pd.DataFrame([
        {"posteam": "A", "home_team": "A", "spread_line": 0.0,
         "score_differential": 0, "game_seconds_remaining": 2400,
         "half_seconds_remaining": 600, "yardline_100": yl, "ydstogo": ytg,
         "posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 3,
         "off_str": 0.0, "season": 2025}
        for ytg in range(1, 11) for yl in range(5, 96, 5) if ytg <= yl])
    g = evaluate(grid, *models)
    g["rec"] = np.where(g.gain > 0, "Go",
                        np.where(g.wp_fg.fillna(-1) >= g.wp_punt.fillna(-1),
                                 "FG", "Punt"))
    g[["ydstogo", "yardline_100", "gain", "rec"]].to_csv(
        OUT / "neutral_grid.csv", index=False)

    pd.DataFrame([{
        "plays": len(df), "fourth_downs": len(f),
        "fourth_2014_25": int((f.season <= 2025).sum()),
        "clear_go_2014_25": int((cg.season <= 2025).sum()),
        "last_week_2026": int(df[df.season == 2026].week.max())}]
    ).to_csv(OUT / "counts.csv", index=False)


if __name__ == "__main__":
    main()
