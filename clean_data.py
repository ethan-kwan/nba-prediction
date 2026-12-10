"""
Name: Ethan Kwan
CSE 163 - Autumn 2026
NBA Prediction Project

Cleans Games.csv and TeamStatistics.csv for machine learning.
Does not create features or train models.
"""

import pandas as pd


GAMES_PATH = 'data/Games.csv'
TEAM_STATS_PATH = 'data/TeamStatistics.csv'

# NBA season starting years to keep (2015-16 through 2024-25)
MIN_SEASON = 2015
MAX_SEASON = 2024

# Team-stat columns to inspect for missing values after cleaning
TEAM_STAT_COLUMNS = [
    'assists',
    'blocks',
    'steals',
    'fieldGoalsAttempted',
    'fieldGoalsMade',
    'fieldGoalsPercentage',
    'threePointersAttempted',
    'threePointersMade',
    'threePointersPercentage',
    'freeThrowsAttempted',
    'freeThrowsMade',
    'freeThrowsPercentage',
    'reboundsDefensive',
    'reboundsOffensive',
    'reboundsTotal',
    'foulsPersonal',
    'turnovers',
    'plusMinusPoints',
    'teamScore',
    'opponentScore',
    'win',
    'home'
]


def load_raw_data():
    """
    Loads the raw Games and TeamStatistics CSV files.
    """
    games = pd.read_csv(GAMES_PATH, low_memory=False)
    team_stats = pd.read_csv(TEAM_STATS_PATH, low_memory=False)
    return games, team_stats


def add_season_column(data):
    """
    Adds an NBA season column based on the starting year of the season.

    October-December games belong to that calendar year.
    January-September games belong to the previous calendar year.
    Example: Oct 2023 and Jan 2024 both map to season 2023 (2023-24).
    """
    result = data.copy()
    result['gameDate'] = pd.to_datetime(result['gameDate'])

    year = result['gameDate'].dt.year
    month = result['gameDate'].dt.month

    # If month is Jan-Sep, season started the previous year
    result['season'] = year.where(month >= 10, year - 1)
    return result


def filter_regular_season(games):
    """
    Keeps only regular-season games.
    """
    return games[games['gameType'] == 'Regular Season'].copy()


def filter_modern_seasons(games):
    """
    Keeps completed modern seasons from 2015-16 through 2024-25.
    """
    return games[
        (games['season'] >= MIN_SEASON) & (games['season'] <= MAX_SEASON)
    ].copy()


def remove_invalid_score_games(games):
    """
    Removes games with missing/nonpositive scores, ties, or invalid winners.
    """
    valid = (
        games['homeScore'].notna()
        & games['awayScore'].notna()
        & (games['homeScore'] > 0)
        & (games['awayScore'] > 0)
        & (games['homeScore'] != games['awayScore'])
        & (
            (games['winner'] == games['hometeamId'])
            | (games['winner'] == games['awayteamId'])
        )
    )
    return games[valid].copy()


def clean_shooting_percentages(team_stats):
    """
    Sets shooting percentages outside [0, 1] to missing (NaN).

    Does not clip values and does not fill missing values with zero.
    """
    result = team_stats.copy()
    percent_cols = [
        'fieldGoalsPercentage',
        'threePointersPercentage',
        'freeThrowsPercentage'
    ]

    for col in percent_cols:
        if col in result.columns:
            invalid = (result[col] < 0) | (result[col] > 1)
            result.loc[invalid, col] = pd.NA

    return result


def remove_junk_team_rows(team_stats):
    """
    Removes obviously junk TeamStatistics rows.

    Junk rows include missing teamId/teamName or missing home flag.
    """
    result = team_stats.copy()
    valid = (
        result['teamId'].notna()
        & result['teamName'].notna()
        & result['home'].notna()
        & result['home'].isin([0, 1])
    )
    return result[valid].copy()


def keep_matching_team_stats(games, team_stats):
    """
    Keeps team-stat rows that match cleaned games and home/away team IDs.

    Each retained game must have exactly two team rows:
    one for hometeamId and one for awayteamId.
    """
    games_index = games.set_index('gameId')

    # Keep only team rows for games that remain after Games cleaning
    matched = team_stats[team_stats['gameId'].isin(games_index.index)].copy()

    # Attach expected home/away IDs from Games
    matched['expected_home_id'] = matched['gameId'].map(
        games_index['hometeamId']
    )
    matched['expected_away_id'] = matched['gameId'].map(
        games_index['awayteamId']
    )

    is_home_match = (
        (matched['home'] == 1)
        & (matched['teamId'] == matched['expected_home_id'])
    )
    is_away_match = (
        (matched['home'] == 0)
        & (matched['teamId'] == matched['expected_away_id'])
    )
    matched = matched[is_home_match | is_away_match].copy()

    # Require exactly one home and one away matching row per game
    home_counts = matched.groupby('gameId')['home'].sum()
    row_counts = matched.groupby('gameId').size()
    good_game_ids = home_counts[
        (home_counts == 1) & (row_counts == 2)
    ].index

    cleaned_games = games[games['gameId'].isin(good_game_ids)].copy()
    cleaned_team_stats = matched[
        matched['gameId'].isin(good_game_ids)
    ].copy()

    # Drop helper columns used only for matching
    cleaned_team_stats = cleaned_team_stats.drop(
        columns=['expected_home_id', 'expected_away_id']
    )

    return cleaned_games, cleaned_team_stats


def add_home_win_target(games):
    """
    Creates a home_win target column: 1 if home team won, else 0.
    """
    result = games.copy()
    result['home_win'] = (
        result['winner'] == result['hometeamId']
    ).astype(int)
    return result


def print_missing_value_report(team_stats):
    """
    Prints missing-value counts for selected team-stat columns.
    """
    print('=== Missing values in cleaned TeamStatistics ===')
    missing = team_stats[TEAM_STAT_COLUMNS].isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        print('No missing values in the selected team-stat columns.')
    else:
        print(missing)
    print()


def print_season_counts(games):
    """
    Prints cleaned game counts by NBA season starting year.
    """
    print('=== Cleaned regular-season games by season ===')
    counts = games['season'].value_counts().sort_index()
    print(counts)
    print('Total cleaned games:', len(games))
    print()


def clean_datasets(games, team_stats):
    """
    Applies all cleaning steps and returns cleaned DataFrames plus counts.
    """
    original_games = len(games)
    original_team_stats = len(team_stats)

    # 1-2. Regular season + datetime/season label
    games = filter_regular_season(games)
    after_regular = len(games)
    games = add_season_column(games)

    # 3-4. Modern completed seasons only
    games = filter_modern_seasons(games)
    after_modern = len(games)

    # 5. Remove invalid score/winner games
    games = remove_invalid_score_games(games)
    after_scores = len(games)

    # Align team stats to remaining game IDs, then clean rows/percentages
    team_stats = add_season_column(team_stats)
    team_stats = team_stats[team_stats['gameId'].isin(games['gameId'])].copy()
    after_team_game_filter = len(team_stats)

    team_stats = remove_junk_team_rows(team_stats)
    after_junk = len(team_stats)

    team_stats = clean_shooting_percentages(team_stats)

    # 6. Require exact home/away team-id matches (2 rows per game)
    games, team_stats = keep_matching_team_stats(games, team_stats)
    after_match_games = len(games)
    after_match_team = len(team_stats)

    # 9. Target column
    games = add_home_win_target(games)

    summary = {
        'original_games': original_games,
        'original_team_stats': original_team_stats,
        'after_regular': after_regular,
        'after_modern': after_modern,
        'after_scores': after_scores,
        'after_team_game_filter': after_team_game_filter,
        'after_junk': after_junk,
        'final_games': after_match_games,
        'final_team_stats': after_match_team
    }
    return games, team_stats, summary


def print_cleaning_summary(summary):
    """
    Prints original vs cleaned sizes and how many rows were excluded.
    """
    print('=== Cleaning summary ===')
    print('Original Games rows:', summary['original_games'])
    print('Original TeamStatistics rows:', summary['original_team_stats'])
    print()
    print('Games after regular-season filter:', summary['after_regular'])
    print('Games excluded (non-regular):',
          summary['original_games'] - summary['after_regular'])
    print('Games after modern-season filter (2015-2024):',
          summary['after_modern'])
    print('Games excluded (outside 2015-2024 seasons):',
          summary['after_regular'] - summary['after_modern'])
    print('Games after score/winner filter:', summary['after_scores'])
    print('Games excluded (bad scores/ties/winners):',
          summary['after_modern'] - summary['after_scores'])
    print()
    print('TeamStatistics after filtering to cleaned games:',
          summary['after_team_game_filter'])
    print('TeamStatistics after removing junk rows:', summary['after_junk'])
    print('Junk team rows removed:',
          summary['after_team_game_filter'] - summary['after_junk'])
    print()
    print('Final cleaned Games rows:', summary['final_games'])
    print('Final cleaned TeamStatistics rows:', summary['final_team_stats'])
    print('Games excluded during home/away match check:',
          summary['after_scores'] - summary['final_games'])
    print('Total Games excluded overall:',
          summary['original_games'] - summary['final_games'])
    print('Total TeamStatistics excluded overall:',
          summary['original_team_stats'] - summary['final_team_stats'])
    print()


def main():
    games_raw, team_stats_raw = load_raw_data()
    games_clean, team_stats_clean, summary = clean_datasets(
        games_raw, team_stats_raw
    )

    print_cleaning_summary(summary)
    print_missing_value_report(team_stats_clean)
    print_season_counts(games_clean)

    print('=== Quick target check ===')
    print(games_clean['home_win'].value_counts())
    print()
    print('Cleaning complete. No files were written.')
    print('Feature engineering should use these cleaned tables next.')


if __name__ == '__main__':
    main()
