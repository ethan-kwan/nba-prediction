"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Builds leak-safe rolling features from cleaned NBA datasets.
Does not train a machine learning model.
"""

import pandas as pd

from clean_data import clean_datasets, load_raw_data


OUTPUT_PATH = 'data/model_data.csv'
ROLL_WINDOW = 10

# Raw team-stat columns used to build rolling averages
ROLL_SOURCE_COLUMNS = [
    'win',
    'teamScore',
    'assists',
    'reboundsTotal',
    'turnovers',
    'fieldGoalsPercentage',
    'threePointersPercentage'
]

# Final model-table column order
MODEL_COLUMNS = [
    'gameId',
    'gameDate',
    'season',
    'hometeamId',
    'awayteamId',
    'home_win',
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


def add_rolling_team_features(team_stats):
    """
    Adds previous-10-game rolling averages for each team within a season.

    Uses shift(1) before rolling so the current game is not included.
    """
    result = team_stats.copy()
    result = result.sort_values(['teamId', 'season', 'gameDate'])

    grouped = result.groupby(['teamId', 'season'], group_keys=False)

    for column_name in ROLL_SOURCE_COLUMNS:
        rolled = grouped[column_name].transform(
            lambda values: values.shift(1).rolling(
                window=ROLL_WINDOW,
                min_periods=ROLL_WINDOW
            ).mean()
        )
        result['roll_' + column_name] = rolled

    return result


def build_side_features(team_stats, side_name):
    """
    Builds a gameId-indexed table of rolling features for home or away.
    """
    if side_name == 'home':
        side_rows = team_stats[team_stats['home'] == 1].copy()
        prefix = 'home_'
    else:
        side_rows = team_stats[team_stats['home'] == 0].copy()
        prefix = 'away_'

    renamed = pd.DataFrame({
        'gameId': side_rows['gameId'],
        'teamId': side_rows['teamId'],
        prefix + 'win_rate': side_rows['roll_win'],
        prefix + 'avg_points': side_rows['roll_teamScore'],
        prefix + 'avg_assists': side_rows['roll_assists'],
        prefix + 'avg_rebounds': side_rows['roll_reboundsTotal'],
        prefix + 'avg_turnovers': side_rows['roll_turnovers'],
        prefix + 'avg_fg_pct': side_rows['roll_fieldGoalsPercentage'],
        prefix + 'avg_3pt_pct': side_rows['roll_threePointersPercentage']
    })
    return renamed


def merge_home_away_features(games, team_stats_with_rolls):
    """
    Merges home and away rolling features into one row per game.
    """
    home_features = build_side_features(team_stats_with_rolls, 'home')
    away_features = build_side_features(team_stats_with_rolls, 'away')

    model_data = games[[
        'gameId',
        'gameDate',
        'season',
        'hometeamId',
        'awayteamId',
        'home_win'
    ]].copy()

    model_data = model_data.merge(
        home_features,
        left_on=['gameId', 'hometeamId'],
        right_on=['gameId', 'teamId'],
        how='inner'
    )
    model_data = model_data.drop(columns=['teamId'])

    model_data = model_data.merge(
        away_features,
        left_on=['gameId', 'awayteamId'],
        right_on=['gameId', 'teamId'],
        how='inner'
    )
    model_data = model_data.drop(columns=['teamId'])

    return model_data


def drop_games_without_full_history(model_data):
    """
    Drops games where either team lacks 10 prior same-season games.
    """
    feature_columns = [
        column_name for column_name in MODEL_COLUMNS
        if column_name not in [
            'gameId',
            'gameDate',
            'season',
            'hometeamId',
            'awayteamId',
            'home_win'
        ]
    ]
    return model_data.dropna(subset=feature_columns).copy()


def build_model_dataset(games, team_stats):
    """
    Creates the final one-row-per-game feature table.
    """
    team_stats_rolled = add_rolling_team_features(team_stats)
    model_data = merge_home_away_features(games, team_stats_rolled)
    before_drop = len(model_data)
    model_data = drop_games_without_full_history(model_data)
    after_drop = len(model_data)

    model_data = model_data[MODEL_COLUMNS].sort_values(
        ['season', 'gameDate', 'gameId']
    ).reset_index(drop=True)

    return model_data, before_drop, after_drop


def verify_model_data(model_data):
    """
    Checks that each game appears once in the model dataset.
    """
    unique_games = model_data['gameId'].nunique()
    total_rows = len(model_data)
    print('=== Uniqueness checks ===')
    print('Rows:', total_rows)
    print('Unique gameId values:', unique_games)
    print('Each game has exactly one row:', unique_games == total_rows)
    print()


def print_model_summary(model_data, before_drop, after_drop):
    """
    Prints key summaries for the engineered dataset.
    """
    print('=== Feature engineering summary ===')
    print('Games before requiring 10 prior games:', before_drop)
    print('Games after requiring 10 prior games:', after_drop)
    print('Games dropped for insufficient history:',
          before_drop - after_drop)
    print('Final shape:', model_data.shape)
    print('Columns:')
    print(list(model_data.columns))
    print()

    print('=== Missing values ===')
    missing = model_data.isna().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        print('No missing values in model_data.')
    else:
        print(missing)
    print()

    print('=== Games per season ===')
    print(model_data['season'].value_counts().sort_index())
    print()

    print('=== Target distribution (home_win) ===')
    print(model_data['home_win'].value_counts())
    print()

    print('=== Sample rows ===')
    print(model_data.head())
    print()


def main():
    games_raw, team_stats_raw = load_raw_data()
    games_clean, team_stats_clean, _summary = clean_datasets(
        games_raw, team_stats_raw
    )

    model_data, before_drop, after_drop = build_model_dataset(
        games_clean, team_stats_clean
    )

    print_model_summary(model_data, before_drop, after_drop)
    verify_model_data(model_data)

    model_data.to_csv(OUTPUT_PATH, index=False)
    print('Saved model dataset to', OUTPUT_PATH)


if __name__ == '__main__':
    main()
