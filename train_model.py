"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Q1: Train and evaluate a logistic regression model by season
using historical rolling features. Reusable helpers for Q2/Q3.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_DATA_PATH = 'data/model_data.csv'
RESULTS_PATH = 'outputs/q1_results.csv'
FIGURE_PATH = 'figures/q1_model_accuracy.png'

# 14 historical predictors only (no IDs, dates, or target)
FEATURE_COLUMNS = [
    'home_win_rate',
    'away_win_rate',
    'home_avg_points',
    'away_avg_points',
    'home_avg_assists',
    'away_avg_assists',
    'home_avg_rebounds',
    'away_avg_rebounds',
    'home_avg_turnovers',
    'away_avg_turnovers',
    'home_avg_fg_pct',
    'away_avg_fg_pct',
    'home_avg_3pt_pct',
    'away_avg_3pt_pct'
]

TARGET_COLUMN = 'home_win'
TRAIN_FRACTION = 0.8
RANDOM_BASELINE = 0.5


def load_model_data(path=MODEL_DATA_PATH):
    """
    Loads the engineered model dataset and parses dates.
    """
    data = pd.read_csv(path)
    data['gameDate'] = pd.to_datetime(data['gameDate'])
    return data


def chronological_train_test_split(games, train_fraction=TRAIN_FRACTION):
    """
    Splits one season's games into earlier train and later test games.

    Games are sorted by date. The split keeps all games on the same
    calendar date together (they are not split across train/test).
    """
    sorted_games = games.sort_values(['gameDate', 'gameId']).copy()
    total_games = len(sorted_games)
    if total_games == 0:
        return sorted_games.copy(), sorted_games.copy()

    split_index = int(total_games * train_fraction)
    if split_index <= 0:
        split_index = 1
    if split_index >= total_games:
        split_index = total_games - 1

    split_date = sorted_games.iloc[split_index]['gameDate']

    # All games before the boundary date -> train
    # All games on/after the boundary date -> test
    train_games = sorted_games[sorted_games['gameDate'] < split_date].copy()
    test_games = sorted_games[sorted_games['gameDate'] >= split_date].copy()

    # Rare edge case: if everything landed on one side, fall back to index cut
    # while still keeping the boundary date together.
    if len(train_games) == 0 or len(test_games) == 0:
        boundary_date = sorted_games.iloc[split_index]['gameDate']
        train_games = sorted_games[
            sorted_games['gameDate'] <= boundary_date
        ].copy()
        test_games = sorted_games[
            sorted_games['gameDate'] > boundary_date
        ].copy()

    return train_games, test_games


def make_logistic_pipeline():
    """
    Builds a scaler + logistic regression pipeline.

    StandardScaler is fit only when the pipeline is fit on training data.
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000))
    ])


def train_season_model(train_games, test_games, feature_columns=None):
    """
    Trains a logistic regression pipeline and evaluates one season.

    Returns a dictionary of metrics for that season.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    train_x = train_games[feature_columns]
    train_y = train_games[TARGET_COLUMN]
    test_x = test_games[feature_columns]
    test_y = test_games[TARGET_COLUMN]

    pipeline = make_logistic_pipeline()
    pipeline.fit(train_x, train_y)

    train_pred = pipeline.predict(train_x)
    test_pred = pipeline.predict(test_x)

    train_accuracy = accuracy_score(train_y, train_pred)
    test_correct = int((test_pred == test_y.to_numpy()).sum())
    test_games_count = len(test_games)
    test_accuracy = test_correct / test_games_count

    # Always predict home win (1) on the same test games
    baseline_correct = int((test_y.to_numpy() == 1).sum())
    baseline_accuracy = baseline_correct / test_games_count

    return {
        'pipeline': pipeline,
        'train_games': len(train_games),
        'test_games': test_games_count,
        'train_accuracy': train_accuracy,
        'test_correct': test_correct,
        'baseline_correct': baseline_correct,
        'test_accuracy': test_accuracy,
        'baseline_accuracy': baseline_accuracy,
        'random_baseline': RANDOM_BASELINE
    }


def evaluate_all_seasons(data, feature_columns=None):
    """
    Trains and evaluates one model per season from 2015 through 2024.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    rows = []
    for season in range(2015, 2025):
        season_games = data[data['season'] == season].copy()
        train_games, test_games = chronological_train_test_split(season_games)

        if len(train_games) == 0 or len(test_games) == 0:
            print('Skipping season', season, '- empty train or test split')
            continue

        result = train_season_model(
            train_games, test_games, feature_columns=feature_columns
        )

        rows.append({
            'season': season,
            'train_games': result['train_games'],
            'test_games': result['test_games'],
            'test_correct': result['test_correct'],
            'baseline_correct': result['baseline_correct'],
            'train_accuracy': result['train_accuracy'],
            'test_accuracy': result['test_accuracy'],
            'baseline_accuracy': result['baseline_accuracy'],
            'random_baseline': result['random_baseline']
        })

    return pd.DataFrame(rows)


def add_overall_metrics(results):
    """
    Computes overall accuracies from summed correct prediction counts.
    """
    total_test_games = int(results['test_games'].sum())
    total_test_correct = int(results['test_correct'].sum())
    total_baseline_correct = int(results['baseline_correct'].sum())

    overall_test = total_test_correct / total_test_games
    overall_baseline = total_baseline_correct / total_test_games
    return (
        overall_test,
        overall_baseline,
        RANDOM_BASELINE,
        total_test_games,
        total_test_correct,
        total_baseline_correct
    )


def print_results_table(results, overall_test, overall_baseline,
                        overall_random, total_test_games,
                        total_test_correct, total_baseline_correct):
    """
    Prints a readable season-by-season results table.
    """
    print('=== Q1 Logistic Regression Results by Season ===')
    print(
        f"{'Season':>6}  {'Train':>5}  {'Test':>5}  "
        f"{'Train Acc':>9}  {'Test Acc':>8}  "
        f"{'Home Base':>9}  {'Random':>6}"
    )
    for _, row in results.iterrows():
        print(
            f"{int(row['season']):>6}  "
            f"{int(row['train_games']):>5}  "
            f"{int(row['test_games']):>5}  "
            f"{row['train_accuracy']:>9.3f}  "
            f"{row['test_accuracy']:>8.3f}  "
            f"{row['baseline_accuracy']:>9.3f}  "
            f"{row['random_baseline']:>6.3f}"
        )

    print()
    print('Overall held-out test games:', total_test_games)
    print(
        'Overall model correct predictions:',
        f'{total_test_correct}/{total_test_games}'
    )
    print(
        'Overall home-baseline correct:',
        f'{total_baseline_correct}/{total_test_games}'
    )
    print('Overall test accuracy:', round(overall_test, 3))
    print('Overall home baseline accuracy:', round(overall_baseline, 3))
    print('Random-guessing benchmark:', round(overall_random, 3))
    print()


def plot_accuracy_comparison(results, figure_path=FIGURE_PATH):
    """
    Saves a bar chart comparing model vs home baseline by season.
    """
    seasons = results['season'].astype(int).astype(str)
    x_positions = range(len(seasons))
    bar_width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(
        [x - bar_width / 2 for x in x_positions],
        results['test_accuracy'],
        width=bar_width,
        label='Logistic Regression',
        color='steelblue'
    )
    plt.bar(
        [x + bar_width / 2 for x in x_positions],
        results['baseline_accuracy'],
        width=bar_width,
        label='Always Predict Home',
        color='orange'
    )
    plt.axhline(
        RANDOM_BASELINE,
        color='gray',
        linestyle='--',
        linewidth=1.5,
        label='Random Guess (50%)'
    )

    plt.xticks(list(x_positions), seasons)
    plt.ylim(0, 1)
    plt.xlabel('Season (starting year)')
    plt.ylabel('Accuracy')
    plt.title('Q1: Test Accuracy vs Home and Random Baselines')
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    plt.savefig(figure_path)
    plt.close()


def save_results(results, path=RESULTS_PATH):
    """
    Saves the season results table to a CSV file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    results.to_csv(path, index=False)


def main():
    data = load_model_data()
    results = evaluate_all_seasons(data)
    (
        overall_test,
        overall_baseline,
        overall_random,
        total_test,
        total_correct,
        total_baseline_correct
    ) = add_overall_metrics(results)

    print_results_table(
        results,
        overall_test,
        overall_baseline,
        overall_random,
        total_test,
        total_correct,
        total_baseline_correct
    )
    plot_accuracy_comparison(results)
    save_results(results)

    print('Saved figure to', FIGURE_PATH)
    print('Saved results to', RESULTS_PATH)


if __name__ == '__main__':
    main()
