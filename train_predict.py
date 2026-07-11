"""Predict an international football match outcome using historical results.

Usage:
    python train_predict.py "England" "France"
    python train_predict.py "England" "France" --neutral
    python train_predict.py   # prompts for team names
"""
import argparse
import sys

from model import Predictor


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


def main():
    args = parse_args()
    predictor = Predictor()

    try:
        proba = predictor.predict(args.home_team, args.away_team, args.neutral)
    except ValueError as e:
        sys.exit(f"{e}. Check spelling against data/results.csv (home_team/away_team columns).")

    print(f"\n{args.home_team} (home) vs {args.away_team} (away) prediction:")
    for label, p in sorted(proba.items(), key=lambda x: -x[1]):
        print(f"  {label:10s}: {p:.1%}")


if __name__ == "__main__":
    main()
