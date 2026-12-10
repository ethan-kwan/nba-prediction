"""
Name: Gabriel Kan
CSE 163 - Autumn 2026
NBA Prediction Project

Q3: How does accuracy change when training on one NBA season and testing
on the following season?

For each pair of consecutive seasons, a model is trained on every game of
the earlier season and evaluated two ways:
  1. On every game of the following season (the main Q3 result).
  2. On the late-season games Q1 held out for the following season, so the
     cross-season model can be compared to the Q1 within-season model on
     exactly the same test games.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from train_model import (
    RESULTS_PATH as Q1_RESULTS_PATH,
    FEATURE_COLUMNS,
    RANDOM_BASELINE,
    chronological_train_test_split,
    load_model_data,
    train_season_model
)


RESULTS_PATH = 'outputs/q3_cross_season_results.csv'
FIGURE_PATH = 'figures/q3_cross_season_accuracy.png'


def build_season_pairs(data):
    """
    Returns (train_season, test_season) pairs for consecutive seasons
    that are both present in the data.
    """
    seasons = sorted(int(season) for season in data['season'].unique())
    season_set = set(seasons)
    return [
        (season, season + 1)
        for season in seasons
        if season + 1 in season_set
    ]


def split_cross_season(data, train_season, test_season):
    """
    Splits data into all games of train_season and all games of
    test_season.
    """
    train_games = data[data['season'] == train_season].copy()
    test_games = data[data['season'] == test_season].copy()
    return train_games, test_games


def evaluate_season_pair(data, train_season, test_season,
                         feature_columns=None):
    """
    Trains on one full season and evaluates on the next season.
    Also trains the Q1 within-season model for the test season so both
    models can be compared on the same late-season test games.
    Returns a dictionary of counts and accuracies.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    train_games, next_season_games = split_cross_season(
        data, train_season, test_season
    )
    # Same chronological split Q1 uses for the test season
    within_train_games, late_test_games = chronological_train_test_split(
        next_season_games
    )

    cross_full = train_season_model(
        train_games, next_season_games, feature_columns=feature_columns
    )
    cross_late = train_season_model(
        train_games, late_test_games, feature_columns=feature_columns
    )
    within_late = train_season_model(
        within_train_games, late_test_games, feature_columns=feature_columns
    )

    return {
        'train_season': train_season,
        'test_season': test_season,
        'train_games': cross_full['train_games'],
        'train_accuracy': cross_full['train_accuracy'],
        'full_test_games': cross_full['test_games'],
        'full_correct': cross_full['test_correct'],
        'full_accuracy': cross_full['test_accuracy'],
        'full_baseline_correct': cross_full['baseline_correct'],
        'full_baseline_accuracy': cross_full['baseline_accuracy'],
        'late_test_games': cross_late['test_games'],
        'cross_late_correct': cross_late['test_correct'],
        'cross_late_accuracy': cross_late['test_accuracy'],
        'within_train_games': within_late['train_games'],
        'within_late_correct': within_late['test_correct'],
        'within_late_accuracy': within_late['test_accuracy'],
        'late_baseline_correct': cross_late['baseline_correct'],
        'late_baseline_accuracy': cross_late['baseline_accuracy'],
        'random_baseline': RANDOM_BASELINE
    }


def evaluate_all_season_pairs(data, feature_columns=None):
    """
    Evaluates every consecutive season pair and returns a DataFrame
    with one row per pair.
    """
    rows = []
    for train_season, test_season in build_season_pairs(data):
        rows.append(evaluate_season_pair(
            data, train_season, test_season, feature_columns=feature_columns
        ))
    return pd.DataFrame(rows)


def summarize_cross_season_results(results):
    """
    Computes overall accuracies from summed correct-prediction counts.
    """
    full_games = int(results['full_test_games'].sum())
    late_games = int(results['late_test_games'].sum())

    full_correct = int(results['full_correct'].sum())
    full_baseline_correct = int(results['full_baseline_correct'].sum())
    cross_late_correct = int(results['cross_late_correct'].sum())
    within_late_correct = int(results['within_late_correct'].sum())
    late_baseline_correct = int(results['late_baseline_correct'].sum())

    return {
        'full_test_games': full_games,
        'full_correct': full_correct,
        'full_accuracy': full_correct / full_games,
        'full_baseline_accuracy': full_baseline_correct / full_games,
        'late_test_games': late_games,
        'cross_late_correct': cross_late_correct,
        'cross_late_accuracy': cross_late_correct / late_games,
        'within_late_correct': within_late_correct,
        'within_late_accuracy': within_late_correct / late_games,
        'late_baseline_accuracy': late_baseline_correct / late_games,
        'random_baseline': RANDOM_BASELINE
    }


def verify_against_q1_results(results, q1_results):
    """
    Checks that the within-season models here reproduce the Q1 results
    for the same test seasons.
    """
    print('=== Q1 consistency check ===')
    q1_by_season = q1_results.set_index('season')
    for _, row in results.iterrows():
        season = int(row['test_season'])
        q1_row = q1_by_season.loc[season]
        if (int(row['late_test_games']) != int(q1_row['test_games'])
                or int(row['within_late_correct'])
                != int(q1_row['test_correct'])):
            raise ValueError(
                f'Within-season result for {season} does not match Q1.'
            )
    print('Within-season results match Q1 for every test season.')
    print()


def print_cross_season_table(results, summary):
    """
    Prints a readable table of cross-season results.
    """
    print('=== Q3 Train on One Season, Test on the Next ===')
    print(
        f"{'Train->Test':>11}  {'Train':>5}  {'Next':>5}  "
        f"{'Next Acc':>8}  {'Home':>5}  {'Late':>4}  "
        f"{'Prev->Late':>10}  {'Same->Late':>10}"
    )
    for _, row in results.iterrows():
        pair = f"{int(row['train_season'])}->{int(row['test_season'])}"
        print(
            f"{pair:>11}  "
            f"{int(row['train_games']):>5}  "
            f"{int(row['full_test_games']):>5}  "
            f"{row['full_accuracy']:>8.3f}  "
            f"{row['full_baseline_accuracy']:>5.3f}  "
            f"{int(row['late_test_games']):>4}  "
            f"{row['cross_late_accuracy']:>10.3f}  "
            f"{row['within_late_accuracy']:>10.3f}"
        )
    print()
    print('Columns: Next = every game of the next season;')
    print('Late = the late-season games Q1 held out;')
    print('Prev->Late = trained on the previous season;')
    print('Same->Late = Q1 model trained earlier in the same season.')
    print()

    print('Overall, every game of the next season:')
    print(
        '  Cross-season accuracy:',
        f"{summary['full_correct']}/{summary['full_test_games']}",
        f"= {summary['full_accuracy']:.3f}"
    )
    print('  Home baseline accuracy:',
          round(summary['full_baseline_accuracy'], 3))
    print()
    print('Overall, same late-season games as Q1:')
    print(
        '  Trained on previous season:',
        f"{summary['cross_late_correct']}/{summary['late_test_games']}",
        f"= {summary['cross_late_accuracy']:.3f}"
    )
    print(
        '  Trained earlier in same season (Q1):',
        f"{summary['within_late_correct']}/{summary['late_test_games']}",
        f"= {summary['within_late_accuracy']:.3f}"
    )
    print('  Home baseline accuracy:',
          round(summary['late_baseline_accuracy'], 3))
    print('Random-guessing benchmark:', RANDOM_BASELINE)
    print()


def plot_cross_season_accuracy(results, figure_path=FIGURE_PATH):
    """
    Saves a grouped bar chart comparing cross-season and within-season
    accuracy for each test season.
    """
    labels = [
        f"{int(row['train_season'])}->{int(row['test_season'])}"
        for _, row in results.iterrows()
    ]
    x_positions = list(range(len(labels)))
    bar_width = 0.27

    plt.figure(figsize=(12, 6))
    plt.bar(
        [x - bar_width for x in x_positions],
        results['full_accuracy'],
        width=bar_width,
        label='Previous season -> whole next season',
        color='steelblue'
    )
    plt.bar(
        x_positions,
        results['cross_late_accuracy'],
        width=bar_width,
        label='Previous season -> late next season',
        color='lightskyblue'
    )
    plt.bar(
        [x + bar_width for x in x_positions],
        results['within_late_accuracy'],
        width=bar_width,
        label='Same season (Q1) -> late season',
        color='darkorange'
    )
    plt.axhline(
        RANDOM_BASELINE,
        color='gray',
        linestyle='--',
        linewidth=1.5,
        label='Random Guess (50%)'
    )

    plt.xticks(x_positions, labels)
    plt.ylim(0.4, 0.8)
    plt.xlabel('Training season -> test season (starting year)')
    plt.ylabel('Test Accuracy')
    plt.title('Q3: Training on the Previous Season vs the Same Season')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.tight_layout()

    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    plt.savefig(figure_path, bbox_inches='tight')
    plt.close()


def save_results(results, path=RESULTS_PATH):
    """
    Saves the per-season-pair results table to a CSV file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    results.to_csv(path, index=False)


def main():
    data = load_model_data()
    results = evaluate_all_season_pairs(data)
    summary = summarize_cross_season_results(results)

    if os.path.exists(Q1_RESULTS_PATH):
        verify_against_q1_results(results, pd.read_csv(Q1_RESULTS_PATH))
    else:
        print('Skipping Q1 consistency check: run train_model.py first to '
              'create', Q1_RESULTS_PATH)
        print()

    print_cross_season_table(results, summary)
    plot_cross_season_accuracy(results)
    save_results(results)

    print('Saved results to', RESULTS_PATH)
    print('Saved figure to', FIGURE_PATH)


if __name__ == '__main__':
    main()
