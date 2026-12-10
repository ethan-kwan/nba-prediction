"""
Name: Gabriel Kan
CSE 163 - Autumn 2026
NBA Prediction Project

Synthetic tests for Q3 cross-season splitting and aggregation.
"""

import unittest

import pandas as pd

from experiments_seasons import (
    build_season_pairs,
    evaluate_season_pair,
    split_cross_season,
    summarize_cross_season_results,
    verify_against_q1_results
)
from train_model import FEATURE_COLUMNS


def make_synthetic_data(seasons, games_per_season=40):
    """
    Builds a small model_data-like table with one game per day.
    Home win rate drives the target so a model can learn something.
    """
    rows = []
    game_id = 1
    for season in seasons:
        start = pd.Timestamp(f'{season}-11-01')
        for index in range(games_per_season):
            home_rate = (index % 10) / 10
            row = {
                'gameId': game_id,
                'gameDate': start + pd.Timedelta(days=index),
                'season': season,
                'home_win': 1 if home_rate >= 0.4 else 0
            }
            for column in FEATURE_COLUMNS:
                row[column] = 0.5
            row['home_win_rate'] = home_rate
            row['away_win_rate'] = 1 - home_rate
            rows.append(row)
            game_id += 1
    return pd.DataFrame(rows)


class TestSeasonPairs(unittest.TestCase):
    """Checks consecutive season pairing."""

    def test_pairs_are_consecutive(self):
        data = make_synthetic_data([2015, 2016, 2017], games_per_season=5)
        self.assertEqual(
            build_season_pairs(data), [(2015, 2016), (2016, 2017)]
        )

    def test_gap_in_seasons_is_skipped(self):
        data = make_synthetic_data([2015, 2016, 2018], games_per_season=5)
        self.assertEqual(build_season_pairs(data), [(2015, 2016)])


class TestCrossSeasonSplit(unittest.TestCase):
    """Checks that train and test games come from the right seasons."""

    def test_split_uses_only_requested_seasons(self):
        data = make_synthetic_data([2015, 2016, 2017], games_per_season=10)
        train_games, test_games = split_cross_season(data, 2015, 2016)

        self.assertEqual(set(train_games['season']), {2015})
        self.assertEqual(set(test_games['season']), {2016})
        self.assertEqual(len(train_games), 10)
        self.assertEqual(len(test_games), 10)
        overlap = set(train_games['gameId']) & set(test_games['gameId'])
        self.assertEqual(len(overlap), 0)

    def test_evaluate_pair_counts(self):
        data = make_synthetic_data([2015, 2016], games_per_season=40)
        row = evaluate_season_pair(data, 2015, 2016)

        self.assertEqual(row['train_games'], 40)
        self.assertEqual(row['full_test_games'], 40)
        # Q1 split holds out the last 20% of the test season
        self.assertEqual(row['late_test_games'], 8)
        self.assertEqual(row['within_train_games'], 32)
        self.assertTrue(0 <= row['full_accuracy'] <= 1)
        self.assertTrue(0 <= row['cross_late_accuracy'] <= 1)


class TestCrossSeasonSummary(unittest.TestCase):
    """Checks overall aggregation from per-pair results."""

    def test_summary_uses_summed_counts(self):
        results = pd.DataFrame({
            'full_test_games': [100, 50],
            'full_correct': [60, 35],
            'full_baseline_correct': [55, 25],
            'late_test_games': [20, 30],
            'cross_late_correct': [12, 18],
            'within_late_correct': [14, 16],
            'late_baseline_correct': [10, 15]
        })
        summary = summarize_cross_season_results(results)

        self.assertEqual(summary['full_test_games'], 150)
        self.assertAlmostEqual(summary['full_accuracy'], 95 / 150)
        self.assertAlmostEqual(summary['full_baseline_accuracy'], 80 / 150)
        self.assertAlmostEqual(summary['cross_late_accuracy'], 30 / 50)
        self.assertAlmostEqual(summary['within_late_accuracy'], 30 / 50)
        self.assertAlmostEqual(summary['late_baseline_accuracy'], 25 / 50)


class TestQ1Consistency(unittest.TestCase):
    """Checks the Q1 consistency verification."""

    def setUp(self):
        self.results = pd.DataFrame({
            'test_season': [2016],
            'late_test_games': [200],
            'within_late_correct': [130]
        })

    def test_matching_results_pass(self):
        q1_results = pd.DataFrame({
            'season': [2015, 2016],
            'test_games': [210, 200],
            'test_correct': [140, 130]
        })
        verify_against_q1_results(self.results, q1_results)

    def test_mismatched_results_raise(self):
        q1_results = pd.DataFrame({
            'season': [2016],
            'test_games': [200],
            'test_correct': [129]
        })
        with self.assertRaises(ValueError):
            verify_against_q1_results(self.results, q1_results)


if __name__ == '__main__':
    unittest.main()
