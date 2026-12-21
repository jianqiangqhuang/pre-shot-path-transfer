# Data source and compliance log

## 1. Source and retrieval record

| Item | Detail |
|---|---|
| Provider | StatsBomb, public repository `hudl/open-data` (formerly `statsbomb/open-data`, GitHub redirect) |
| Licence | StatsBomb Public Data User Agreement (version of 2023-09-08) |
| Retrieval date (UTC) | 2026-12-12 |
| Upstream commit | `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` (committer date 2026-09-07T16:27:15Z) |
| Retrieval channels | Primary `cdn.jsdelivr.net/gh/hudl/open-data@master`, with fallbacks `gh-proxy.com` and `raw.githubusercontent.com`; each file was parsed as JSON to validate it |
| Scope retrieved | `competitions.json`, `matches/{cid}/{sid}.json`, `events/{match_id}.json`; lineups and 360 frames were **not** retrieved |
| Script | `02_data/download_data.py`; log `09_logs/download.log`, metadata `02_data/raw/meta/download_meta.json` |
| Local volume | 19 match-metadata files; event files as listed below; about 8 GB of raw JSON in total (not tracked, not redistributed) |

## 2. Frozen set of competitions (19 competitions and seasons)

| Group | Competition (season) | Matches |
|---|---|---|
| Men, four top-flight leagues of the same season | La Liga / Premier League / Serie A / Ligue 1 (2015/2016) | 380 / 380 / 380 / 377 |
| Men, emerging league | Indian Super League (2021/2022) | 115 |
| Men, national-team tournaments | FIFA World Cup 2018 / 2022 | 64 / 64 |
| Men, national-team tournaments | UEFA Euro 2020 / 2024 | 51 / 51 |
| Men, national-team tournaments | Copa America 2024, AFCON 2023 | 32 / 52 |
| Women, top-flight leagues | Liga F, NWSL, FA WSL, Frauen Bundesliga, Serie A Women (2023/24 or 2023) | 240 / 137 / 132 / 132 / 130 |
| Women, national-team tournaments | Women's World Cup 2019 / 2023, UEFA Women's Euro 2022 | 52 / 64 / 31 |

**2,864 matches** after de-duplication.

Selection rationale and rejected candidates:

- 2015/16 is the only season in the open data in which all four major men's leagues are complete; it defines the same-era cross-league block (T1), separating era drift from style drift.
- La Liga 2020/21 (35 matches), Ligue 1 2022/23 (32 matches) and Bundesliga 2023/24 (34 matches) were considered and excluded because only a few fixtures are present in the repository, which would mistake a partial season for a full one.
- Champions League seasons contain a single match each and cannot support competition-level transfer, so they were excluded.
- WSL 2019/20 (87 matches) and UEFA Women's Euro 2025 (31 matches) were not included: the former overlaps in time with WWC 2019 and is small, the latter is the same era as WWC 2023. They could be added to extend the women's cross-era test if needed.

## 3. Licence red lines and how this study complies

| Requirement | Compliance |
|---|---|
| No editing followed by redistribution, no copying, selling or sharing raw data with third parties | Raw JSON stays in the local `02_data/raw/` only; it is not committed and not uploaded with the manuscript |
| Attribution to StatsBomb in analyses | Credited in the manuscript and the data availability statement |
| No commercial use | Academic research with no commercial party involved |

**Publishable**: processing code, derived feature tables (aggregated statistics where possible under the licence), model parameters, random seeds, result tables, figures.
**Not publishable**: `02_data/raw/**` raw JSON and intermediate tables from which individual events can be reconstructed.

## 4. Coverage and known limitations

1. Coverage changes as the repository is updated; this study is pinned to commit `4b73468`, and reproduction must fetch the same commit.
2. Event data contain no ball speed and no player coordinates (apart from a small number of 360 matches, which this study does not use); defensive pressure is available only through event-level proxies.
3. Coding conventions are consistent across competitions (single provider), but tactical style differs, which is the object of study rather than a data defect.
4. Tournament competitions (World Cup, Euro) are small (31-64 matches); sampling variability of their transfer metrics is reported with clustered bootstrap and not interpreted like league samples.
5. The provider's xG (`shot.statsbomb_xg`) is provider-model output whose version follows the repository; this study uses the values at the retrieval date and neither trains nor tunes it.

## 5. Technical notes on retrieval

- Direct access to `raw.githubusercontent.com` took more than 90 s for a single 2.8 MB file and timed out; `ghproxy.net` and `gh-proxy.com` both worked with variable throughput.
- The final script tries three channels in order: jsdelivr (about 1.0 MB/s with 12 concurrent requests), then gh-proxy, then raw. Every downloaded file is parsed as JSON to reject truncated proxy responses.
- Resumable downloads: existing non-empty files are skipped; a `.part` file plus atomic rename prevents partially written files from being read by later stages.
- Failures: 0 (all files succeeded within three retry rounds).
