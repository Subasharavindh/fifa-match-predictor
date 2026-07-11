"""Predict an international football match outcome using historical results.

Usage:
    python train_predict.py "England" "France"
    python train_predict.py "England" "France" --neutral
    python train_predict.py   # prompts for team names
"""
import argparse
import sys

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

FORM_WINDOW = 10


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home_team", nargs="?", help="Home team name")
    parser.add_argument("away_team", nargs="?", help="Away team name")
    parser.add_argument("--neutral", action="store_true", help="Match played at a neutral venue")
    args = parser.parse_args()

    if not args.home_team:
        args.home_team = input("Home team: ").strip()
    if not args.away_team:
        args.away_team = input("Away team: ").strip()
    return args


def load_data():
    df = pd.read_csv("data/results.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["neutral"] = df["neutral"].astype(bool)
    return df


def build_team_history(df):
    """One row per team per match, used to compute rolling form."""
    home = df[["date", "home_team", "away_team", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "away_team": "opponent", "home_score": "gf", "away_score": "ga"}
    )
    away = df[["date", "away_team", "home_team", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "home_team": "opponent", "away_score": "gf", "home_score": "ga"}
    )
    long = pd.concat([home, away]).sort_values(["team", "date"]).reset_index(drop=True)
    long["goal_diff"] = long["gf"] - long["ga"]
    long["win"] = (long["gf"] > long["ga"]).astype(int)

    # rolling form BEFORE each match (shift excludes the current game)
    grp = long.groupby("team")
    long["form_goal_diff"] = grp["goal_diff"].transform(lambda s: s.shift().rolling(FORM_WINDOW, min_periods=1).mean())
    long["form_win_rate"] = grp["win"].transform(lambda s: s.shift().rolling(FORM_WINDOW, min_periods=1).mean())
    long[["form_goal_diff", "form_win_rate"]] = long[["form_goal_diff", "form_win_rate"]].fillna(0)
    return long


def add_features(df, long):
    form_lookup = long[["date", "team", "form_goal_diff", "form_win_rate"]]

    df = df.merge(form_lookup.rename(columns=lambda c: f"home_{c}" if c != "date" else c),
                  on=["date", "home_team"], how="left")
    df = df.merge(form_lookup.rename(columns=lambda c: f"away_{c}" if c != "date" else c),
                  on=["date", "away_team"], how="left")

    # head-to-head: home team's historical win rate vs this exact opponent, prior matches only
    df["h2h_home_win_rate"] = np.nan
    h2h_counts = {}
    for i, row in df.iterrows():
        key = (row["home_team"], row["away_team"])
        rev_key = (row["away_team"], row["home_team"])
        wins, total = h2h_counts.get(key, (0, 0))
        rev_wins, rev_total = h2h_counts.get(rev_key, (0, 0))
        combined_total = total + rev_total
        combined_wins = wins + (rev_total - rev_wins)  # home wins here + home's wins when it was away previously
        df.at[i, "h2h_home_win_rate"] = combined_wins / combined_total if combined_total > 0 else 0.5

        if row["home_score"] > row["away_score"]:
            h2h_counts[key] = (wins + 1, total + 1)
        else:
            h2h_counts[key] = (wins, total + 1)

    df["result"] = np.select(
        [df["home_score"] > df["away_score"], df["home_score"] == df["away_score"]],
        ["home_win", "draw"],
        default="away_win",
    )
    return df


def train_model(df, features):
    data = df.dropna(subset=features).copy()
    data["neutral"] = data["neutral"].astype(int)

    X, y = data[features], data["result"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}\n")
    print(classification_report(y_test, pred))
    return clf


def latest_form(long, team):
    rows = long[long["team"] == team]
    if rows.empty:
        return None
    row = rows.iloc[-1]
    return row["form_goal_diff"], row["form_win_rate"]


def predict_match(clf, df, long, home_team, away_team, neutral):
    known_teams = set(long["team"])
    for team in (home_team, away_team):
        if team not in known_teams:
            sys.exit(f"Unknown team '{team}'. Check spelling against data/results.csv (home_team/away_team columns).")

    home_gd, home_wr = latest_form(long, home_team)
    away_gd, away_wr = latest_form(long, away_team)

    h2h = df[((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
             ((df["home_team"] == away_team) & (df["away_team"] == home_team))]
    h2h_home_wins = ((h2h["home_team"] == home_team) & (h2h["home_score"] > h2h["away_score"])).sum() + \
                    ((h2h["away_team"] == home_team) & (h2h["away_score"] > h2h["home_score"])).sum()
    h2h_rate = h2h_home_wins / len(h2h) if len(h2h) else 0.5

    match = pd.DataFrame([{
        "home_form_goal_diff": home_gd,
        "home_form_win_rate": home_wr,
        "away_form_goal_diff": away_gd,
        "away_form_win_rate": away_wr,
        "h2h_home_win_rate": h2h_rate,
        "neutral": int(neutral),
    }])

    proba = clf.predict_proba(match)[0]
    print(f"\n{home_team} (home) vs {away_team} (away) prediction:")
    for label, p in sorted(zip(clf.classes_, proba), key=lambda x: -x[1]):
        print(f"  {label:10s}: {p:.1%}")


def main():
    args = parse_args()

    df = load_data()
    long = build_team_history(df)
    df = add_features(df, long)

    features = [
        "home_form_goal_diff", "home_form_win_rate",
        "away_form_goal_diff", "away_form_win_rate",
        "h2h_home_win_rate", "neutral",
    ]
    clf = train_model(df, features)
    predict_match(clf, df, long, args.home_team, args.away_team, args.neutral)


if __name__ == "__main__":
    main()
