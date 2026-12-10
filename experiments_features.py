"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Q2: Compare prediction accuracy across different feature groups.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from train_model import (
    RESULTS_PATH as Q1_RESULTS_PATH,
    FEATURE_COLUMNS,
    RANDOM_BASELINE,
    add_overall_metrics,
    chronological_train_test_split,
    evaluate_all_seasons,
    load_model_data
)


OVERALL_RESULTS_PATH = 'outputs/q2_feature_comparison.csv'
SEASON_RESULTS_PATH = 'outputs/q2_feature_comparison_by_season.csv'
FIGURE_PATH = 'figures/q2_feature_comparison.png'

# Four feature groups for Q2
FEATURE_GROUPS = {
    'Win History': [
        'home_win_rate',
        'away_win_rate'
    ],
    'Scoring and Shooting': [
        'home_avg_points',
        'away_avg_points',
        'home_avg_fg_pct',
        'away_avg_fg_pct',
        'home_avg_3pt_pct',
        'away_avg_3pt_pct'
    ],
    'Other Team Performance': [
        'home_avg_assists',
        'away_avg_assists',
        'home_avg_rebounds',
        'away_avg_rebounds',
        'home_avg_turnovers',
        'away_avg_turnovers'
    ],
    'All Features': FEATURE_COLUMNS
}


def collect_held_out_game_ids(data):
    """
    Collects held-out test gameId values using the same Q1 split logic.
    """
    held_out_ids = []
    for season in range(2015, 2025):
        season_games = data[data['season'] == season].copy()
        _train_games, test_games = chronological_train_test_split(season_games)
        held_out_ids.extend(test_games['gameId'].tolist())
    return held_out_ids


def summarize_feature_group_results(group_name, feature_columns,
                                    season_results):
    """
    Builds one overall summary row from per-season experiment results.
    """
    (
        overall_accuracy,
        home_baseline,
        random_baseline,
        total_test_games,
        total_correct,
        total_baseline_correct
    ) = add_overall_metrics(season_results)

    return {
        'feature_group': group_name,
        'num_predictors': len(feature_columns),
        'correct_predictions': total_correct,
        'test_games': total_test_games,
        'overall_accuracy': overall_accuracy,
        'home_baseline_accuracy': home_baseline,
        'home_baseline_correct': total_baseline_correct,
        'random_baseline': random_baseline,
        'improvement_over_home_baseline': overall_accuracy - home_baseline
    }


def run_feature_group_experiment(data, group_name, feature_columns):
    """
    Evaluates one feature group across all seasons using Q1 helpers.
    """
    season_results = evaluate_all_seasons(
        data, feature_columns=feature_columns
    )
    season_results = season_results.copy()
    season_results['feature_group'] = group_name
    season_results['num_predictors'] = len(feature_columns)

    summary = summarize_feature_group_results(
        group_name, feature_columns, season_results
    )
    held_out_ids = collect_held_out_game_ids(data)
    return summary, season_results, held_out_ids


def run_all_feature_experiments(data):
    """
    Runs every feature-group experiment and returns summary tables.
    """
    summary_rows = []
    season_tables = []
    held_out_id_lists = []

    for group_name, feature_columns in FEATURE_GROUPS.items():
        print('Running feature group:', group_name)
        summary, season_results, held_out_ids = run_feature_group_experiment(
            data, group_name, feature_columns
        )
        summary_rows.append(summary)
        season_tables.append(season_results)
        held_out_id_lists.append(held_out_ids)

    overall_results = pd.DataFrame(summary_rows)
    season_results = pd.concat(season_tables, ignore_index=True)
    return overall_results, season_results, held_out_id_lists


def verify_shared_held_out_game_ids(held_out_id_lists):
    """
    Verifies every feature group used the exact same held-out game IDs.
    """
    print('=== Held-out game ID checks ===')
    if len(held_out_id_lists) == 0:
        raise ValueError('No held-out game ID lists were provided.')

    reference_ids = list(held_out_id_lists[0])
    reference_set = set(reference_ids)

    for index, game_ids in enumerate(held_out_id_lists):
        if list(game_ids) != reference_ids:
            raise ValueError(
                'Feature group held-out game IDs do not match exactly.'
            )
        if len(game_ids) != len(reference_set):
            raise ValueError(
                'Held-out game IDs contain duplicates for a feature group.'
            )

    print('Shared held-out games:', len(reference_ids))
    print('All feature groups used identical held-out game IDs.')
    print()
    return reference_ids


def verify_against_q1_reference(overall_results, expected_test_games,
                                expected_all_features_correct):
    """
    Optional dataset-specific check against a known Q1 reference result.

    Keep expected counts out of reusable experiment logic by passing them in
    only for this project's verified model_data.csv run.
    """
    print('=== Dataset-specific Q1 reference checks ===')
    test_game_counts = overall_results['test_games'].unique()
    print('Unique test-game counts across groups:', list(test_game_counts))
    if list(test_game_counts) != [expected_test_games]:
        raise ValueError(
            'Feature groups did not all match the Q1 test-game count.'
        )

    all_features = overall_results[
        overall_results['feature_group'] == 'All Features'
    ].iloc[0]
    print(
        'All Features correct predictions:',
        int(all_features['correct_predictions'])
    )
    all_correct = int(all_features['correct_predictions'])
    if all_correct != expected_all_features_correct:
        raise ValueError(
            'All Features did not match the Q1 correct-prediction count.'
        )

    print('Dataset-specific Q1 reference checks passed.')
    print()


def print_feature_comparison_table(overall_results):
    """
    Prints a readable overall summary for the four feature groups.
    """
    print('=== Q2 Feature Group Comparison ===')
    print(
        f"{'Feature Group':<24}  {'#Pred':>5}  {'Correct':>9}  "
        f"{'Test':>5}  {'Accuracy':>8}  {'vs Home':>8}"
    )

    for _, row in overall_results.iterrows():
        print(
            f"{row['feature_group']:<24}  "
            f"{int(row['num_predictors']):>5}  "
            f"{int(row['correct_predictions']):>4}/"
            f"{int(row['test_games']):<4}  "
            f"{int(row['test_games']):>5}  "
            f"{row['overall_accuracy']:>8.3f}  "
            f"{row['improvement_over_home_baseline']:>+8.3f}"
        )

    home_baseline = overall_results['home_baseline_accuracy'].iloc[0]
    print()
    print('Home-team baseline accuracy:', round(home_baseline, 3))
    print('Random-guessing benchmark:', round(RANDOM_BASELINE, 3))
    print()


def plot_feature_comparison(overall_results, figure_path=FIGURE_PATH):
    """
    Saves a bar chart of overall accuracy by feature group.
    """
    group_names = list(overall_results['feature_group'])
    accuracies = list(overall_results['overall_accuracy'])
    home_baseline = float(overall_results['home_baseline_accuracy'].iloc[0])

    plt.figure(figsize=(11, 6))
    bars = plt.bar(group_names, accuracies, color='steelblue', width=0.65)
    plt.bar_label(bars, fmt='%.3f', padding=4, fontsize=11)

    plt.axhline(
        home_baseline,
        color='darkorange',
        linestyle='--',
        linewidth=1.8,
        label=f'Home Baseline ({home_baseline:.3f})'
    )
    plt.axhline(
        RANDOM_BASELINE,
        color='gray',
        linestyle=':',
        linewidth=1.8,
        label='Random Guess (0.500)'
    )

    # Zoom y-axis so small accuracy differences are easier to see
    y_min = min(min(accuracies), home_baseline, RANDOM_BASELINE) - 0.05
    y_max = max(accuracies) + 0.05
    plt.ylim(max(0.0, y_min), min(1.0, y_max))

    plt.ylabel('Overall Test Accuracy')
    plt.xlabel('Feature Group')
    plt.title('Q2: Prediction Accuracy by Feature Group')
    plt.xticks(rotation=20, ha='right')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)
    plt.tight_layout()

    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    plt.savefig(figure_path, bbox_inches='tight')
    plt.close()


def save_feature_experiment_results(overall_results, season_results):
    """
    Saves overall and per-season Q2 results to CSV files.
    """
    os.makedirs('outputs', exist_ok=True)
    overall_results.to_csv(OVERALL_RESULTS_PATH, index=False)
    season_results.to_csv(SEASON_RESULTS_PATH, index=False)


def main():
    data = load_model_data()
    overall_results, season_results, held_out_id_lists = (
        run_all_feature_experiments(data)
    ) # type: ignore

    verify_shared_held_out_game_ids(held_out_id_lists)

    # Reference values come from the Q1 results saved by train_model.py,
    # so the check holds for whichever version of the Kaggle data is used.
    if os.path.exists(Q1_RESULTS_PATH):
        q1_results = pd.read_csv(Q1_RESULTS_PATH)
        verify_against_q1_reference(
            overall_results,
            expected_test_games=int(q1_results['test_games'].sum()),
            expected_all_features_correct=int(
                q1_results['test_correct'].sum()
            )
        )
    else:
        print('Skipping Q1 reference check: run train_model.py first to '
              'create', Q1_RESULTS_PATH)
        print()

    print_feature_comparison_table(overall_results)
    plot_feature_comparison(overall_results)
    save_feature_experiment_results(overall_results, season_results)

    print('Saved overall results to', OVERALL_RESULTS_PATH)
    print('Saved season results to', SEASON_RESULTS_PATH)
    print('Saved figure to', FIGURE_PATH)


if __name__ == '__main__':
    main()
