"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Synthetic tests for Q2 feature-group definitions and aggregation.
"""

import unittest

import pandas as pd

from experiments_features import (
    FEATURE_GROUPS,
    summarize_feature_group_results,
    verify_shared_held_out_game_ids
)
from train_model import FEATURE_COLUMNS


class TestFeatureGroupDefinitions(unittest.TestCase):
    """Checks the Q2 feature group lists."""

    def test_group_sizes_and_all_features_match(self):
        self.assertEqual(len(FEATURE_GROUPS['Win History']), 2)
        self.assertEqual(len(FEATURE_GROUPS['Scoring and Shooting']), 6)
        self.assertEqual(len(FEATURE_GROUPS['Other Team Performance']), 6)
        self.assertEqual(len(FEATURE_GROUPS['All Features']), 14)
        self.assertEqual(FEATURE_GROUPS['All Features'], FEATURE_COLUMNS)

    def test_partial_groups_partition_all_features(self):
        win_history = set(FEATURE_GROUPS['Win History'])
        scoring = set(FEATURE_GROUPS['Scoring and Shooting'])
        other = set(FEATURE_GROUPS['Other Team Performance'])
        all_features = set(FEATURE_GROUPS['All Features'])

        # Groups should not overlap
        self.assertEqual(len(win_history & scoring), 0)
        self.assertEqual(len(win_history & other), 0)
        self.assertEqual(len(scoring & other), 0)

        # Together they should exactly equal All Features
        self.assertEqual(win_history | scoring | other, all_features)


class TestExperimentAggregation(unittest.TestCase):
    """Checks overall summary aggregation from season results."""

    def test_summarize_feature_group_results_counts(self):
        season_results = pd.DataFrame({
            'season': [2015, 2016],
            'train_games': [80, 80],
            'test_games': [20, 30],
            'test_correct': [12, 18],
            'baseline_correct': [11, 16],
            'train_accuracy': [0.7, 0.7],
            'test_accuracy': [0.6, 0.6],
            'baseline_accuracy': [0.55, 0.533],
            'random_baseline': [0.5, 0.5]
        })
        feature_columns = FEATURE_GROUPS['Win History']

        summary = summarize_feature_group_results(
            'Win History', feature_columns, season_results
        )

        self.assertEqual(summary['feature_group'], 'Win History')
        self.assertEqual(summary['num_predictors'], 2)
        self.assertEqual(summary['test_games'], 50)
        self.assertEqual(summary['correct_predictions'], 30)
        self.assertAlmostEqual(summary['overall_accuracy'], 0.6)
        self.assertEqual(summary['home_baseline_correct'], 27)
        self.assertAlmostEqual(summary['home_baseline_accuracy'], 0.54)
        self.assertAlmostEqual(
            summary['improvement_over_home_baseline'], 0.06
        )


class TestHeldOutIdVerification(unittest.TestCase):
    """Checks identical held-out game ID verification."""

    def test_identical_id_lists_pass(self):
        ids = [101, 102, 103]
        shared = verify_shared_held_out_game_ids([ids, list(ids), list(ids)])
        self.assertEqual(shared, ids)

    def test_mismatched_id_lists_raise(self):
        with self.assertRaises(ValueError):
            verify_shared_held_out_game_ids([
                [101, 102, 103],
                [101, 102, 104]
            ])


if __name__ == '__main__':
    unittest.main()
