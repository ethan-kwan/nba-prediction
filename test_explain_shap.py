"""
Name: Gabriel Kan
CSE 163 - Autumn 2026
NBA Prediction Project

Synthetic tests for SHAP feature-importance helpers.
"""

import unittest

import numpy as np
import pandas as pd

from explain_shap import (
    PARTIAL_FEATURE_GROUPS,
    compute_all_seasons_shap,
    compute_season_shap,
    summarize_feature_importance,
    summarize_group_importance,
    verify_shap_additivity
)
from train_model import FEATURE_COLUMNS, chronological_train_test_split


def make_synthetic_data(games_per_season=200, seasons=(2015, 2016), seed=0):
    """
    Builds fake model data where only the win-rate gap decides the winner.
    """
    rng = np.random.default_rng(seed)
    frames = []
    game_id = 1
    for season in seasons:
        frame = pd.DataFrame(
            rng.normal(size=(games_per_season, len(FEATURE_COLUMNS))),
            columns=FEATURE_COLUMNS
        )
        win_gap = frame['home_win_rate'] - frame['away_win_rate']
        noise = rng.normal(scale=0.3, size=games_per_season)
        frame['home_win'] = (win_gap + noise > 0).astype(int)
        frame['season'] = season
        frame['gameId'] = range(game_id, game_id + games_per_season)
        frame['gameDate'] = (
            pd.Timestamp(f'{season}-10-20')
            + pd.to_timedelta(np.arange(games_per_season) // 5, unit='D')
        )
        game_id += games_per_season
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class TestSeasonShap(unittest.TestCase):
    """Checks SHAP values for a single season."""

    def setUp(self):
        data = make_synthetic_data(seasons=(2015,))
        self.train, self.test = chronological_train_test_split(data)
        self.result = compute_season_shap(self.train, self.test)

    def test_shape_matches_test_games(self):
        shap_values = self.result['shap_values']
        self.assertEqual(shap_values.shape,
                         (len(self.test), len(FEATURE_COLUMNS)))
        self.assertEqual(list(shap_values.columns), FEATURE_COLUMNS)
        self.assertTrue(shap_values.index.equals(self.test.index))

    def test_additivity_holds(self):
        verify_shap_additivity(
            self.result['shap_values'],
            self.result['base_value'],
            self.result['log_odds']
        )

    def test_additivity_failure_raises(self):
        with self.assertRaises(ValueError):
            verify_shap_additivity(
                self.result['shap_values'],
                self.result['base_value'] + 1.0,
                self.result['log_odds']
            )


class TestImportanceSummaries(unittest.TestCase):
    """Checks feature and group rankings on synthetic data."""

    def setUp(self):
        data = make_synthetic_data()
        self.shap_table = compute_all_seasons_shap(data)

    def test_one_row_per_held_out_game(self):
        self.assertEqual(self.shap_table['gameId'].nunique(),
                         len(self.shap_table))
        self.assertEqual(set(self.shap_table['season']), {2015, 2016})

    def test_win_rates_rank_first(self):
        importance = summarize_feature_importance(self.shap_table)
        top_two = set(importance['feature'].iloc[:2])
        self.assertEqual(top_two, {'home_win_rate', 'away_win_rate'})
        self.assertAlmostEqual(importance['share_of_total'].sum(), 1.0)

        # Higher home win rate pushes toward a home win, and higher away
        # win rate pushes against it (pooled over seasons with different
        # coefficients, so the correlation is high but not exactly 1)
        home_corr = np.corrcoef(self.shap_table['value_home_win_rate'],
                                self.shap_table['home_win_rate'])[0, 1]
        away_corr = np.corrcoef(self.shap_table['value_away_win_rate'],
                                self.shap_table['away_win_rate'])[0, 1]
        self.assertGreater(home_corr, 0.9)
        self.assertLess(away_corr, -0.9)

    def test_win_history_group_ranks_first(self):
        groups = summarize_group_importance(self.shap_table)
        self.assertEqual(len(groups), len(PARTIAL_FEATURE_GROUPS))
        self.assertEqual(groups['feature_group'].iloc[0], 'Win History')
        self.assertAlmostEqual(groups['share_of_total'].sum(), 1.0)


class TestGroupSummaryMath(unittest.TestCase):
    """Checks that group SHAP sums within a game before taking abs."""

    def test_opposite_signs_cancel_within_group(self):
        table = pd.DataFrame(0.0, index=range(2), columns=FEATURE_COLUMNS)
        table['home_win_rate'] = [1.0, -1.0]
        table['away_win_rate'] = [-1.0, 1.0]
        table['home_avg_points'] = [0.5, -0.5]

        groups = summarize_group_importance(table).set_index('feature_group')
        self.assertAlmostEqual(groups.loc['Win History', 'mean_abs_shap'],
                               0.0)
        self.assertAlmostEqual(
            groups.loc['Scoring and Shooting', 'mean_abs_shap'], 0.5
        )


if __name__ == '__main__':
    unittest.main()
