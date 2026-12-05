---
title: "Data Wrangling Final Project"
format: gfm
author: Luke Preston
---

## Introduction
In modern college football, games are frequently decided by slim margins. When two evenly matched teams face each other, decision-making and execution in tight situations often dictate the outcome. A critical area of investigation for sports analytics is understanding what statistical factors separate winning teams from losing teams in one-score games (defined as games decided by a margin of 8 points or fewer).

This project investigates the primary statistical drivers of victory in close college football games across seasons 2011 through 2025. 

By analyzing game-level box score data, we aim to quantify the relative impact of turnover margin, fourth-down aggressiveness, and penalty yards to provide insights for coaches, analysts, and fans.

### Research Question
In one-score college football games (margin of 8 points or fewer), how do fourth-down conversion efficiency, turnover creation and protection, and penalty yardage separate winning teams from losing teams?

## Data
The primary dataset for this analysis is `cfb_box-scores_2002-2025.csv`, which contains comprehensive team-level box score statistics for Division I college football games from 2002 through 2025.

### Data Cleaning and Auditing
The following data preparation steps were implemented to ensure the integrity and usability of the dataset for analysis:
1. Filtered the raw box score records to include games from the 2011 to 2025 seasons.
2. Conducted an audit of missing values across key statistical variables (`score_home`, `score_away`, `fourth_down_comp_home`, `fourth_down_att_home`, `fum_home`, `int_home`, `pen_yards_home`, etc.) to ensure data completeness.
3. Filtered out incomplete records and invalid entries where fourth-down completions exceeded attempted conversions (`fourth_down_comp > fourth_down_att`).
4. Calculated absolute scoring margins (`|score_home - score_away|`) and flagged one-score games (`margin <= 8`).

```{python}
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set global plotting style
sns.set_theme(style="whitegrid")

# 1. Load raw box score data
box = pd.read_csv("~/Downloads/cfb_box-scores_2002-2025.csv", low_memory=False)

# Define key statistical columns required for analysis
key_cols = [
    "score_home", "score_away", 
    "fourth_down_comp_home", "fourth_down_att_home", 
    "fourth_down_comp_away", "fourth_down_att_away", 
    "fum_home", "int_home", "fum_away", "int_away", 
    "pen_num_home", "pen_yards_home", "pen_num_away", "pen_yards_away"
]

# Audit missingness rate for 2011-2025 seasons
df_2011_audit = box[box["season"] >= 2011]
max_missing_rate = df_2011_audit[key_cols].isna().mean().max()
print(f"Max missingness rate in key columns (2011-2025): {max_missing_rate:.4%}")

# Filter to 2011-2025, exclude ties/missing entries, and create explicit copy
df = box[(box["season"] >= 2011) & (box["score_home"] != box["score_away"])].dropna(subset=key_cols).copy()

# Remove invalid records where completions exceed attempts
df = df[
    (df["fourth_down_att_home"] >= df["fourth_down_comp_home"]) & 
    (df["fourth_down_att_away"] >= df["fourth_down_comp_away"])
].copy()

# 3. Create game index, point margin, and one-score game indicator
df["margin"] = (df["score_home"] - df["score_away"]).abs()
df["one_score_game"] = df["margin"] <= 8
df["game_index"] = np.arange(len(df))

print(f"Total processed games (2011-2025): {len(df)}")
print(f"Total one-score games: {df['one_score_game'].sum()}")
```

## Methods
Because raw box score records present game data in a wide format (one row per game with separate `_home` and `_away` columns), standard team-level aggregations cannot be performed directly. I implemented a multi-stage data reshaping and feature engineering pipeline:

### 1. Data Reshaping (Wide to Long)
I extracted separate DataFrame structures for home teams and away teams, aligning column names to generic team attributes (`points_for`, `points_against`, `fourth_comp`, `fourth_att`, `fum`, `interceptions`, `pen_yards`). I then concatenated these tables vertically using `pd.concat([home, away], ignore_index=True)` to produce a complete `team_games` dataset.

### 2. Validation Checks
I verified dataset integrity by grouping by `game_idx` to confirm that every game resolved to exactly 2 team records (`n_rows == 2`) and exactly 1 winning team (`n_wins == 1`).

## 3. Opponent Feature Merging (Self-Join)
I performed a self-join of `team_games` on `game_idx` to calculate differential metrics. This allowed me to match each team's performance directly against their opponent's box score stats, creating key metrics:
 `turnovers`: Total giveaways (`fumbles + interceptions`).
 `turnover_margin`: Differential giveaways/takeaways (`opponent turnovers - team turnovers`).
 `fourth_conv_pct`: Fourth-down conversion efficiency (`fourth_comp / fourth_att`).
 `pen_yards_diff`: Penalty yardage differential (`team pen_yards - opponent pen_yards`).

```{python}
# Reshape wide game rows into long team-game rows
home = pd.DataFrame({
    "game_idx": df["game_index"],
    "season": df["season"],
    "team": df["home"],
    "points_for": df["score_home"],
    "points_against": df["score_away"],
    "margin": df["margin"],
    "one_score_game": df["one_score_game"],
    "fourth_comp": df["fourth_down_comp_home"],
    "fourth_att": df["fourth_down_att_home"],
    "fum": df["fum_home"],
    "interceptions": df["int_home"],
    "pen_num": df["pen_num_home"],
    "pen_yards": df["pen_yards_home"]
})

away = pd.DataFrame({
    "game_idx": df["game_index"],
    "season": df["season"],
    "team": df["away"],
    "points_for": df["score_away"],
    "points_against": df["score_home"],
    "margin": df["margin"],
    "one_score_game": df["one_score_game"],
    "fourth_comp": df["fourth_down_comp_away"],
    "fourth_att": df["fourth_down_att_away"],
    "fum": df["fum_away"],
    "interceptions": df["int_away"],
    "pen_num": df["pen_num_away"],
    "pen_yards": df["pen_yards_away"]
})

# Stack home and away records
team_games = pd.concat([home, away], ignore_index=True)
team_games["win"] = (team_games["points_for"] > team_games["points_against"]).astype(int)
team_games["turnovers"] = team_games["fum"] + team_games["interceptions"]
team_games["fourth_conv_pct"] = team_games["fourth_comp"] / team_games["fourth_att"]

# Validation checks
game_checks = team_games.groupby("game_idx").agg(n_rows=("team", "count"), n_wins=("win", "sum"))
print(f"Games with exactly two rows: {np.sum(game_checks['n_rows'] == 2)}")
print(f"Games with exactly one winner: {np.sum(game_checks['n_wins'] == 1)}")

# Self-join to extract opponent statistics per game
opp_cols = ["game_idx", "team", "turnovers", "fourth_att", "pen_num", "pen_yards"]
team_games = team_games.merge(
    team_games[opp_cols].rename(columns={
        "team": "opp_check",
        "turnovers": "opp_turnovers",
        "fourth_att": "opp_fourth_att",
        "pen_num": "opp_pen_num",
        "pen_yards": "opp_pen_yards"
    }),
    on="game_idx"
)

# Remove self-matches
team_games = team_games[team_games["team"] != team_games["opp_check"]].drop(columns=["opp_check"])

# Calculate differential metrics
team_games["turnover_margin"] = team_games["opp_turnovers"] - team_games["turnovers"]
team_games["pen_yards_diff"] = team_games["pen_yards"] - team_games["opp_pen_yards"]
```


## Results
To analyze what separates winners from losers in close contests, I filtered the reshaped dataset to games where `one_score_game == True` and mapped win indicators (`"Winner"` vs. `"Loser"`).

### 1. Summary Statistics Table

Calculated average statistics across key operational metrics for winners and losers in one-score games:

```{python}
# Filter to one-score games
close_games = team_games[team_games["one_score_game"]].copy()
close_games["Outcome"] = close_games["win"].map({1: "Winner", 0: "Loser"})

# Compute mean statistical breakdown by outcome
summary = close_games.groupby("Outcome")[
    ["turnovers", "interceptions", "fum", "fourth_conv_pct", "pen_num", "pen_yards", "turnover_margin"]
].mean()

print("Average Team Metrics in One-Score Games (2011-2025)")
print(summary.round(3))
```

### Statistical Takeaways:
1. **Turnover Margin is the Decisive Differentiator**: Winning teams average a positive turnover margin of **+0.434**, while losing teams average **-0.434**. In close games where total points scored are nearly identical, securing approximately **0.87 additional net turnovers** per game heavily tilts the outcome.
2. **Turnover Counts**: Winners average **1.002 turnovers** (0.428 fumbles, 0.574 interceptions) compared to **1.436 turnovers** (0.589 fumbles, 0.847 interceptions) for losers.
3. **Discipline & Penalties**: Winning teams commit slightly fewer penalty yards (**48.24 yards** per game vs. **51.87 yards** per game for losing teams).

### 2. Visualizations

#### Visualization 1: Average Turnovers Committed by Outcome
The bar chart below compares the average turnovers committed per game between winning and losing teams in one-score contests:

```{python}
plt.figure(figsize=(8, 5))
sns.barplot(
    data=close_games,
    x="Outcome",
    y="turnovers",
    palette="muted"
)
plt.title("Average Turnovers Committed in One-Score Games (2011–2025)", fontsize=12, fontweight="bold")
plt.xlabel("Game Outcome", fontsize=10)
plt.ylabel("Average Turnovers per Game", fontsize=10)
plt.tight_layout()
plt.show()
```

#### Visualization 2: Turnover Margin Distribution
Because turnover margin is a zero-sum metric within each individual matchup (a +2 margin for the winner equals a -2 margin for the loser), the boxplot below highlights the symmetrical distribution of turnover margin around zero:

```{python}
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=close_games,
    x="Outcome",
    y="turnover_margin",
    palette="Set2"
)
plt.title("Turnover Margin Distribution in One-Score Games (2011–2025)", fontsize=12, fontweight="bold")
plt.xlabel("Game Outcome", fontsize=10)
plt.ylabel("Turnover Margin (Opponent Turnovers - Team Turnovers)", fontsize=10)
plt.tight_layout()
plt.show()
```

#### Visualization 3: Average Penalty Yardage by Outcome
The bar chart below illustrates the discipline gap in penalty yardage between winners and losers in close games:

```{python}
plt.figure(figsize=(8, 5))
sns.barplot(
    data=close_games,
    x="Outcome",
    y="pen_yards",
    palette="coolwarm"
)
plt.title("Average Penalty Yards in One-Score Games (2011–2025)", fontsize=12, fontweight="bold")
plt.xlabel("Game Outcome", fontsize=10)
plt.ylabel("Average Penalty Yards per Game", fontsize=10)
plt.tight_layout()
plt.show()
```

## Discussion

### Interpretation of Findings
The results demonstrate that **ball security and turnover creation** represent the most important statistics  separating winners from losers in close college football games. In games decided by 8 points or fewer:
* Winning teams achieve an average turnover margin of **+0.434**, whereas losing teams sustain an average margin of **-0.434**.
* Fourth-down conversion efficiency (`fourth_conv_pct`) shows relatively minor variance between winners and losers in aggregate averages, suggesting that conversion success is highly context-dependent (e.g., distance to go, field position, game script) rather than a static predictor of victory.
* Penalty yardage carries a lesser impact on deciding one score games (a difference of ~3.6 additional penalty yards per game between winners and losers), showing that while discipline is beneficial, turnover prevention plays a far larger role in securing close victories.

### Implications for Football Strategy
Coaches and  analysts often debate aggressive decision-making (e.g., going for it on 4th down) versus conservative game style. The findings indicate that risk mitigation regarding turnovers is paramount in close games. While aggressive 4th-down attempts can yield positive expected points, turnovers (interceptions and fumbles) hand high-leverage field position directly to opponents, effectively deciding one-score games.

### Limitations & Future Research
1. Box score totals do not capture play-by-play leverage, time remaining, or field position during turnovers and 4th-down attempts.
2. Future research could incorporate Play-by-Play Expected Points Added (EPA) or Win Probability Added (WPA) metrics to better evaluate the leverage of each fourth-down conversion attempt and turnover event.

