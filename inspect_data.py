"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Inspects data quality in Games.csv and TeamStatistics.csv
before machine learning. Does not clean or modify the data.
"""

import pandas as pd


GAMES_PATH = 'data/Games.csv'
TEAM_STATS_PATH = 'data/TeamStatistics.csv'


def load_datasets():
    """
    Loads Games and TeamStatistics CSV files into DataFrames.
    """
    games = pd.read_csv(GAMES_PATH, low_memory=False)
    team_stats = pd.read_csv(TEAM_STATS_PATH, low_memory=False)
    return games, team_stats


def print_basic_info(games, team_stats):
    """
    Prints column names, dimensions, and data types for both datasets.
    """
    print('=== Games.csv: basic info ===')
    print('Shape (rows, columns):', games.shape)
    print('Columns:')
    print(list(games.columns))
    print('Data types:')
    print(games.dtypes)
    print()

    print('=== TeamStatistics.csv: basic info ===')
    print('Shape (rows, columns):', team_stats.shape)
    print('Columns:')
    print(list(team_stats.columns))
    print('Data types:')
    print(team_stats.dtypes)
    print()


def identify_date_and_season_columns(games, team_stats):
    """
    Identifies columns that can be used for game dates and NBA seasons.
    """
    print('=== Date / season columns ===')
    print('Games date-related columns:')
    print('  gameDate:', games['gameDate'].dtype)
    print('  gameDateTimeEst:', games['gameDateTimeEst'].dtype)
    print('  Earliest gameDate:', games['gameDate'].min())
    print('  Latest gameDate:', games['gameDate'].max())
    print()

    print('TeamStatistics date-related columns:')
    print('  gameDate:', team_stats['gameDate'].dtype)
    print('  gameDateTimeEst:', team_stats['gameDateTimeEst'].dtype)
    print()

    # There is no explicit season column. NBA seasons usually start in
    # October, so we can approximate season year from the game date.
    print('There is no dedicated season column in either file.')
    print('Useful columns for seasons/dates:')
    print('  - gameDate / gameDateTimeEst: actual game timing')
    print('  - gameType: Regular Season, Playoffs, etc.')
    print('A common approach later: treat Oct-Dec games as season year Y,')
    print('and Jan-Sep games as season year Y-1 (NBA season Y-(Y+1)).')
    print()


def check_duplicates(games, team_stats):
    """
    Checks duplicate game IDs and duplicate gameId/teamId pairs.
    """
    print('=== Duplicate checks ===')

    games_dup_count = games['gameId'].duplicated().sum()
    print('Duplicate gameId rows in Games.csv:', games_dup_count)
    print('Unique gameId in Games.csv:', games['gameId'].nunique())
    print('Total Games rows:', len(games))
    print()

    team_pair_dups = team_stats.duplicated(subset=['gameId', 'teamId']).sum()
    print('Duplicate gameId+teamId rows in TeamStatistics.csv:',
          team_pair_dups)
    print('Unique gameId in TeamStatistics.csv:',
          team_stats['gameId'].nunique())
    print('Unique gameId+teamId pairs:',
          team_stats[['gameId', 'teamId']].drop_duplicates().shape[0])
    print('Total TeamStatistics rows:', len(team_stats))
    print()


def check_scores(games):
    """
    Investigates games with zero or missing final scores.
    """
    print('=== Final score quality (Games.csv) ===')
    missing_home = games['homeScore'].isna().sum()
    missing_away = games['awayScore'].isna().sum()
    zero_home = (games['homeScore'] == 0).sum()
    zero_away = (games['awayScore'] == 0).sum()
    both_zero = ((games['homeScore'] == 0) & (games['awayScore'] == 0)).sum()

    print('Missing homeScore:', missing_home)
    print('Missing awayScore:', missing_away)
    print('homeScore == 0:', zero_home)
    print('awayScore == 0:', zero_away)
    print('Both scores == 0:', both_zero)

    bad_scores = games[
        games['homeScore'].isna()
        | games['awayScore'].isna()
        | (games['homeScore'] == 0)
        | (games['awayScore'] == 0)
    ]
    print('Games with missing or zero score (either team):', len(bad_scores))
    if len(bad_scores) > 0:
        print('Sample of those games:')
        print(bad_scores[
            ['gameId', 'gameDate', 'hometeamName', 'awayteamName',
             'homeScore', 'awayScore', 'gameType']
        ].head(10))
    print()


def check_team_stat_fields(team_stats):
    """
    Investigates missing/invalid values in key TeamStatistics columns.
    """
    print('=== TeamStatistics field quality ===')

    print('win value counts (including missing):')
    print(team_stats['win'].value_counts(dropna=False))
    invalid_win = ~team_stats['win'].isin([0, 1]) & team_stats['win'].notna()
    print('win values that are not 0 or 1 (non-missing):', invalid_win.sum())
    print()

    print('home value counts (including missing):')
    print(team_stats['home'].value_counts(dropna=False))
    invalid_home = (
        ~team_stats['home'].isin([0, 1]) & team_stats['home'].notna()
    )
    print('home values that are not 0 or 1 (non-missing):', invalid_home.sum())
    print('Missing home:', team_stats['home'].isna().sum())
    print()

    fg = team_stats['fieldGoalsPercentage']
    print('fieldGoalsPercentage missing:', fg.isna().sum())
    print('fieldGoalsPercentage < 0:', (fg < 0).sum())
    print('fieldGoalsPercentage > 1:', (fg > 1).sum())
    print('fieldGoalsPercentage describe:')
    print(fg.describe())
    print()

    tp = team_stats['threePointersPercentage']
    print('threePointersPercentage missing:', tp.isna().sum())
    print('threePointersPercentage < 0:', (tp < 0).sum())
    print('threePointersPercentage > 1:', (tp > 1).sum())
    print('threePointersPercentage describe:')
    print(tp.describe())
    print()


def print_regular_season_counts_by_year(games):
    """
    Prints the number of regular-season games by calendar year.
    """
    print('=== Regular-season games by calendar year ===')
    regular = games[games['gameType'] == 'Regular Season'].copy()
    regular['gameDate'] = pd.to_datetime(regular['gameDate'])
    regular['year'] = regular['gameDate'].dt.year

    counts = regular['year'].value_counts().sort_index()
    print(counts)
    print('Total regular-season games:', len(regular))
    print()


def check_home_away_balance(team_stats):
    """
    Checks whether each game has exactly one home and one away team row.
    """
    print('=== Home/away rows per game (TeamStatistics) ===')

    # Count home and away rows for each gameId
    home_counts = team_stats.groupby('gameId')['home'].sum()
    row_counts = team_stats.groupby('gameId').size()

    print('Games with exactly 2 team rows:', (row_counts == 2).sum())
    print('Games with != 2 team rows:', (row_counts != 2).sum())
    print('Games with exactly 1 home row (home sum == 1):',
          (home_counts == 1).sum())
    print('Games with home sum != 1:', (home_counts != 1).sum())

    # A correct game should have one home (1) and one away (0),
    # so home sum should be 1 and there should be 2 rows.
    good_games = (row_counts == 2) & (home_counts == 1)
    print('Games with exactly one home and one away row:', good_games.sum())
    print('Games that do NOT match that pattern:', (~good_games).sum())

    bad_ids = home_counts[home_counts != 1].index
    if len(bad_ids) > 0:
        print('Sample gameIds with unexpected home counts:')
        print(list(bad_ids[:10]))
        sample = team_stats[team_stats['gameId'].isin(bad_ids[:5])]
        print(sample[['gameId', 'teamName', 'home', 'win', 'teamScore']])
    print()


def main():
    games, team_stats = load_datasets()

    print_basic_info(games, team_stats)
    identify_date_and_season_columns(games, team_stats)
    check_duplicates(games, team_stats)
    check_scores(games)
    check_team_stat_fields(team_stats)
    print_regular_season_counts_by_year(games)
    check_home_away_balance(team_stats)


if __name__ == '__main__':
    main()
