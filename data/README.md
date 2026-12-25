# Project Data

## nflverse play by play

- **Source:** nflverse play by play data, loaded with the `nflreadpy`
  Python package (<https://github.com/nflverse/nflreadpy>).
- **Accessed:** December 3, 2026.
- **Coverage:** NFL regular season and postseason, 2014 through 2025, plus
  the 2026 season through week 12.
- **Unit:** one play. The analysis keeps regular season fourth down snaps
  that are runs, passes, punts, or field goal attempts, outside overtime.
- **Key variables:** `down`, `ydstogo`, `yardline_100`,
  `score_differential`, `game_seconds_remaining`,
  `half_seconds_remaining`, timeouts, `spread_line`, `play_type`,
  `fourth_down_converted`, `kick_distance`, `field_goal_result`, `epa`,
  `result`.
- **License:** see the nflverse data documentation for terms of use, and
  credit nflverse. Raw play by play is not committed because of its size.
- **Limitations:** plays with no snap (accepted pre-snap penalties) have no
  play type and are dropped; a few games lack a closing spread and are
  dropped.

## Derived files

`presentation/build_data.py` downloads the raw data into
`presentation/cache/` (ignored by Git), fits the models, and writes the
small summary CSVs in `presentation/data/` that the slides read.
