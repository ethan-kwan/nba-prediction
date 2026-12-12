"""
Name: Gabriel Kan
CSE 163 - Autumn 2026
NBA Prediction Project

Q2 follow-up: explain the Q1 logistic regression models with SHAP to
measure how much each feature (and each Q2 feature group) drives the
predictions on held-out games.

The model is StandardScaler + LogisticRegression, so shap.LinearExplainer
gives exact SHAP values in log-odds space. One model is trained per season
using the same chronological split as Q1/Q2, and SHAP values are computed
for that season's held-out test games only.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from experiments_features import FEATURE_GROUPS
from train_model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    chronological_train_test_split,
    load_model_data,
    make_logistic_pipeline
)


SHAP_VALUES_PATH = 'outputs/shap_values.csv'
FEATURE_IMPORTANCE_PATH = 'outputs/shap_feature_importance.csv'
GROUP_IMPORTANCE_PATH = 'outputs/shap_group_importance.csv'
SEASON_IMPORTANCE_PATH = 'outputs/shap_importance_by_season.csv'
BEESWARM_FIGURE_PATH = 'figures/shap_beeswarm.png'
GROUP_FIGURE_PATH = 'figures/shap_group_importance.png'

# Q2 groups without the 'All Features' superset
PARTIAL_FEATURE_GROUPS = {
    name: columns for name, columns in FEATURE_GROUPS.items()
    if name != 'All Features'
}


def compute_season_shap(train_games, test_games,
                        feature_columns=FEATURE_COLUMNS):
    """
    Trains one season's pipeline and explains its held-out test games.

    Returns a dictionary with the SHAP values (DataFrame indexed like
    test_games), the explainer base value, and the model's log-odds output
    for each test game (used to verify SHAP additivity).
    """
    pipeline = make_logistic_pipeline()
    pipeline.fit(train_games[feature_columns], train_games[TARGET_COLUMN])

    scaler = pipeline.named_steps['scaler']
    model = pipeline.named_steps['model']

    # Explain the model in the scaled space it was trained in, using the
    # training games as the background distribution. max_samples keeps all
    # of them (shap otherwise subsamples to 100 rows at random).
    scaled_train = scaler.transform(train_games[feature_columns])
    scaled_test = scaler.transform(test_games[feature_columns])
    masker = shap.maskers.Independent(
        scaled_train, max_samples=len(scaled_train)
    )
    explainer = shap.LinearExplainer(model, masker)
    explanation = explainer(scaled_test)

    shap_values = pd.DataFrame(
        explanation.values,
        columns=feature_columns,
        index=test_games.index
    )
    base_value = float(np.ravel(explanation.base_values)[0])
    log_odds = pipeline.decision_function(test_games[feature_columns])

    return {
        'shap_values': shap_values,
        'base_value': base_value,
        'log_odds': log_odds
    }


def verify_shap_additivity(shap_values, base_value, log_odds):
    """
    Checks that base value + sum of SHAP values equals the model output.

    This is the defining property of SHAP values, so a failure means the
    explainer and the trained model disagree.
    """
    reconstructed = base_value + shap_values.to_numpy().sum(axis=1)
    if not np.allclose(reconstructed, log_odds, atol=1e-6):
        max_error = float(np.max(np.abs(reconstructed - log_odds)))
        raise ValueError(
            f'SHAP values do not add up to the model output '
            f'(max error {max_error:.2e}).'
        )


def compute_all_seasons_shap(data, feature_columns=FEATURE_COLUMNS):
    """
    Computes SHAP values for every season's held-out games (2015-2024).

    Returns one DataFrame with a row per held-out game: season, gameId,
    the base value, one SHAP column per feature, and one raw-feature column
    per feature (prefixed 'value_') for plotting.
    """
    season_tables = []
    for season in range(2015, 2025):
        season_games = data[data['season'] == season].copy()
        train_games, test_games = chronological_train_test_split(season_games)

        if len(train_games) == 0 or len(test_games) == 0:
            print('Skipping season', season, '- empty train or test split')
            continue

        result = compute_season_shap(train_games, test_games, feature_columns)
        verify_shap_additivity(
            result['shap_values'], result['base_value'], result['log_odds']
        )

        table = result['shap_values'].copy()
        table.insert(0, 'base_value', result['base_value'])
        table.insert(0, 'gameId', test_games['gameId'])
        table.insert(0, 'season', season)
        for column in feature_columns:
            table['value_' + column] = test_games[column]
        season_tables.append(table)

    return pd.concat(season_tables, ignore_index=True)


def summarize_feature_importance(shap_table, feature_columns=FEATURE_COLUMNS):
    """
    Ranks features by mean absolute SHAP value across all held-out games.

    Also reports mean signed SHAP, which shows the average direction a
    feature pushes the prediction (positive = toward a home win).
    """
    values = shap_table[feature_columns]
    importance = pd.DataFrame({
        'feature': feature_columns,
        'mean_abs_shap': values.abs().mean().to_numpy(),
        'mean_shap': values.mean().to_numpy()
    })
    importance['share_of_total'] = (
        importance['mean_abs_shap'] / importance['mean_abs_shap'].sum()
    )
    importance = importance.sort_values('mean_abs_shap', ascending=False)
    return importance.reset_index(drop=True)


def summarize_group_importance(shap_table, groups=PARTIAL_FEATURE_GROUPS):
    """
    Ranks Q2 feature groups by mean absolute group-level SHAP value.

    For each game, a group's SHAP value is the sum of its features' SHAP
    values (SHAP values are additive), so features inside a group that
    cancel each other out (home vs away) are not double counted.
    """
    rows = []
    for group_name, columns in groups.items():
        group_shap = shap_table[columns].sum(axis=1)
        rows.append({
            'feature_group': group_name,
            'num_predictors': len(columns),
            'mean_abs_shap': group_shap.abs().mean()
        })

    importance = pd.DataFrame(rows)
    importance['share_of_total'] = (
        importance['mean_abs_shap'] / importance['mean_abs_shap'].sum()
    )
    importance = importance.sort_values('mean_abs_shap', ascending=False)
    return importance.reset_index(drop=True)


def summarize_importance_by_season(shap_table,
                                   feature_columns=FEATURE_COLUMNS):
    """
    Computes mean absolute SHAP per feature for each season.

    Rows are seasons and columns are features, which shows whether feature
    importance is stable from season to season.
    """
    abs_values = shap_table[feature_columns].abs()
    abs_values['season'] = shap_table['season']
    return abs_values.groupby('season').mean()


def print_importance_tables(feature_importance, group_importance):
    """
    Prints readable feature and group importance rankings.
    """
    print('=== SHAP Feature Importance (mean |SHAP|, log-odds) ===')
    print(f"{'Feature':<22}  {'Mean |SHAP|':>11}  {'Mean SHAP':>9}  "
          f"{'Share':>6}")
    for _, row in feature_importance.iterrows():
        print(
            f"{row['feature']:<22}  "
            f"{row['mean_abs_shap']:>11.4f}  "
            f"{row['mean_shap']:>+9.4f}  "
            f"{row['share_of_total']:>6.1%}"
        )
    print()

    print('=== SHAP Feature Group Importance ===')
    print(f"{'Feature Group':<24}  {'#Pred':>5}  {'Mean |SHAP|':>11}  "
          f"{'Share':>6}")
    for _, row in group_importance.iterrows():
        print(
            f"{row['feature_group']:<24}  "
            f"{int(row['num_predictors']):>5}  "
            f"{row['mean_abs_shap']:>11.4f}  "
            f"{row['share_of_total']:>6.1%}"
        )
    print()


def plot_beeswarm(shap_table, feature_columns=FEATURE_COLUMNS,
                  figure_path=BEESWARM_FIGURE_PATH):
    """
    Saves a SHAP beeswarm plot of every held-out game.

    Each dot is one game; its x position is that feature's SHAP value and
    its color is the raw (unscaled) feature value.
    """
    explanation = shap.Explanation(
        values=shap_table[feature_columns].to_numpy(),
        base_values=shap_table['base_value'].to_numpy(),
        data=shap_table[['value_' + c for c in feature_columns]].to_numpy(),
        feature_names=feature_columns
    )

    plt.figure()
    shap.plots.beeswarm(
        explanation, max_display=len(feature_columns), show=False
    )
    plt.title('SHAP Values for Held-out Games (2015-2024)')
    plt.xlabel('SHAP value (impact on home-win log-odds)')
    plt.tight_layout()

    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    plt.savefig(figure_path, bbox_inches='tight')
    plt.close('all')


def plot_group_importance(group_importance, figure_path=GROUP_FIGURE_PATH):
    """
    Saves a horizontal bar chart of group-level mean |SHAP|.
    """
    ordered = group_importance.sort_values('mean_abs_shap')

    plt.figure(figsize=(9, 4.5))
    bars = plt.barh(
        ordered['feature_group'], ordered['mean_abs_shap'],
        color='steelblue', height=0.6
    )
    labels = [
        f'{value:.3f} ({share:.0%})'
        for value, share in zip(
            ordered['mean_abs_shap'], ordered['share_of_total']
        )
    ]
    plt.bar_label(bars, labels=labels, padding=4, fontsize=11)
    plt.xlim(0, ordered['mean_abs_shap'].max() * 1.25)

    plt.xlabel('Mean |SHAP| (impact on home-win log-odds)')
    plt.ylabel('Feature Group')
    plt.title('Q2: SHAP Importance by Feature Group')
    plt.tight_layout()

    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    plt.savefig(figure_path, bbox_inches='tight')
    plt.close()


def save_shap_results(shap_table, feature_importance, group_importance,
                      season_importance):
    """
    Saves SHAP values and importance summaries to CSV files.
    """
    os.makedirs('outputs', exist_ok=True)
    shap_table.to_csv(SHAP_VALUES_PATH, index=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    group_importance.to_csv(GROUP_IMPORTANCE_PATH, index=False)
    season_importance.to_csv(SEASON_IMPORTANCE_PATH)


def main():
    data = load_model_data()
    shap_table = compute_all_seasons_shap(data)
    print('Explained held-out games:', len(shap_table))
    print('SHAP additivity check passed for every season.')
    print()

    feature_importance = summarize_feature_importance(shap_table)
    group_importance = summarize_group_importance(shap_table)
    season_importance = summarize_importance_by_season(shap_table)

    print_importance_tables(feature_importance, group_importance)
    plot_beeswarm(shap_table)
    plot_group_importance(group_importance)
    save_shap_results(
        shap_table, feature_importance, group_importance, season_importance
    )

    print('Saved SHAP values to', SHAP_VALUES_PATH)
    print('Saved feature importance to', FEATURE_IMPORTANCE_PATH)
    print('Saved group importance to', GROUP_IMPORTANCE_PATH)
    print('Saved season importance to', SEASON_IMPORTANCE_PATH)
    print('Saved figures to', BEESWARM_FIGURE_PATH, 'and', GROUP_FIGURE_PATH)


if __name__ == '__main__':
    main()
