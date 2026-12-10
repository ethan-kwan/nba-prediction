"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Tests for data cleaning and rolling-feature processing helpers.
"""

import unittest

import pandas as pd

from clean_data import (
    add_season_column,
    filter_regular_season,
    remove_invalid_score_games
)
from features import (
    MODEL_COLUMNS,
    add_rolling_team_features,
    build_model_dataset
)


class TestSeasonAssignment(unittest.TestCase):
    """Checks NBA season starting-year logic."""

    def test_october_and_january_same_season(self):
        games = pd.DataFrame({
            'gameDate': [
                '2023-10-24 19:00:00',
                '2024-01-15 19:00:00',
                '2024-09-01 19:00:00'
            ]
        })
        result = add_season_column(games)
        self.assertEqual(list(result['season']), [2023, 2023, 2023])


class TestInvalidGameExclusion(unittest.TestCase):
    """Checks that invalid games are removed."""

    def test_non_regular_and_bad_scores_removed(self):
        games = pd.DataFrame({
            'gameType': [
                'Regular Season',
                'Playoffs',
                'Regular Season',
                'Regular Season',
                'Regular Season'
            ],
            'homeScore': [100, 110, 0, 100, 100],
            'awayScore': [90, 100, 0, 100, 95],
            'winner': [1, 1, 1, 1, 1],
            'hometeamId': [1, 1, 1, 1, 1],
            'awayteamId': [2, 2, 2, 2, 2]
        })

        regular = filter_regular_season(games)
        cleaned = remove_invalid_score_games(regular)

        # Keep only the first and last valid regular-season games
        self.assertEqual(len(cleaned), 2)
        self.assertTrue((cleaned['homeScore'] > 0).all())
        self.assertTrue((cleaned['awayScore'] > 0).all())
        self.assertTrue(
            (cleaned['homeScore'] != cleaned['awayScore']).all()
        )


class TestRollingAverages(unittest.TestCase):
    """Checks leak-safe rolling averages."""

    def _make_team_stats(self):
        # One team, one season, 12 games with increasing scores
        rows = []
        for i in range(12):
            rows.append({
                'gameId': 100 + i,
                'teamId': 1,
                'season': 2020,
                'gameDate': pd.Timestamp('2020-11-01') + pd.Timedelta(days=i),
                'home': 1,
                'win': 1 if i % 2 == 0 else 0,
                'teamScore': 100 + i,
                'assists': 20 + i,
                'reboundsTotal': 40 + i,
                'turnovers': 10,
                'fieldGoalsPercentage': 0.40,
                'threePointersPercentage': 0.30
            })

        # Second team/season should not mix into team 1 season 2020
        for i in range(12):
            rows.append({
                'gameId': 200 + i,
                'teamId': 2,
                'season': 2020,
                'gameDate': pd.Timestamp('2020-11-01') + pd.Timedelta(days=i),
                'home': 0,
                'win': 0,
                'teamScore': 50,
                'assists': 5,
                'reboundsTotal': 20,
                'turnovers': 15,
                'fieldGoalsPercentage': 0.30,
                'threePointersPercentage': 0.20
            })

        return pd.DataFrame(rows)

    def test_rolling_excludes_current_and_future_games(self):
        team_stats = self._make_team_stats()
        rolled = add_rolling_team_features(team_stats)
        team_one = rolled[rolled['teamId'] == 1].sort_values('gameDate')

        # First 10 games should have NaN rolling points (need 10 prior games)
        self.assertTrue(team_one['roll_teamScore'].iloc[:10].isna().all())

        # 11th game uses previous 10 scores: 100..109 -> mean 104.5
        self.assertAlmostEqual(team_one['roll_teamScore'].iloc[10], 104.5)
        # Current score 110 must not be included
        self.assertNotAlmostEqual(team_one['roll_teamScore'].iloc[10], 110)

        # 12th game uses 101..110 -> mean 105.5 (still no current 111)
        self.assertAlmostEqual(team_one['roll_teamScore'].iloc[11], 105.5)

    def test_rolling_does_not_mix_teams_or_seasons(self):
        team_stats = self._make_team_stats()
        # Add same teamId in a different season with very different scores
        extra = []
        for i in range(12):
            extra.append({
                'gameId': 300 + i,
                'teamId': 1,
                'season': 2021,
                'gameDate': pd.Timestamp('2021-11-01') + pd.Timedelta(days=i),
                'home': 1,
                'win': 1,
                'teamScore': 200,
                'assists': 1,
                'reboundsTotal': 1,
                'turnovers': 1,
                'fieldGoalsPercentage': 0.50,
                'threePointersPercentage': 0.40
            })
        team_stats = pd.concat(
            [team_stats, pd.DataFrame(extra)], ignore_index=True
        )

        rolled = add_rolling_team_features(team_stats)
        team_one_2020 = rolled[
            (rolled['teamId'] == 1) & (rolled['season'] == 2020)
        ].sort_values('gameDate')

        # Season 2020 rolling mean should stay near 100s, not 200
        self.assertAlmostEqual(
            team_one_2020['roll_teamScore'].iloc[10], 104.5
        )


class TestFeatureDataset(unittest.TestCase):
    """Checks history filtering and unique game IDs."""

    def test_insufficient_history_dropped_and_ids_unique(self):
        # Build a tiny cleaned-style dataset with two teams over 12 games
        games_rows = []
        team_rows = []
        for i in range(12):
            game_id = 1000 + i
            game_date = pd.Timestamp('2020-11-01') + pd.Timedelta(days=i)
            home_id = 1
            away_id = 2
            home_win = 1 if i % 2 == 0 else 0

            games_rows.append({
                'gameId': game_id,
                'gameDate': game_date,
                'season': 2020,
                'hometeamId': home_id,
                'awayteamId': away_id,
                'home_win': home_win
            })

            team_rows.append({
                'gameId': game_id,
                'teamId': home_id,
                'season': 2020,
                'gameDate': game_date,
                'home': 1,
                'win': home_win,
                'teamScore': 100 + i,
                'assists': 20,
                'reboundsTotal': 40,
                'turnovers': 10,
                'fieldGoalsPercentage': 0.45,
                'threePointersPercentage': 0.35
            })
            team_rows.append({
                'gameId': game_id,
                'teamId': away_id,
                'season': 2020,
                'gameDate': game_date,
                'home': 0,
                'win': 1 - home_win,
                'teamScore': 95 + i,
                'assists': 18,
                'reboundsTotal': 38,
                'turnovers': 12,
                'fieldGoalsPercentage': 0.42,
                'threePointersPercentage': 0.33
            })

        games = pd.DataFrame(games_rows)
        team_stats = pd.DataFrame(team_rows)

        model_data, before_drop, after_drop = build_model_dataset(
            games, team_stats
        )

        self.assertEqual(before_drop, 12)
        # First 10 games lack full history for both teams
        self.assertEqual(after_drop, 2)
        self.assertEqual(len(model_data), 2)
        self.assertEqual(model_data['gameId'].nunique(), len(model_data))
        self.assertEqual(list(model_data.columns), MODEL_COLUMNS)


if __name__ == '__main__':
    unittest.main()
