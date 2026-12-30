import unittest

import pandas as pd

from nba_totals.data import filter_completed_games
from nba_totals.features import build_features, make_matchup_rows
from nba_totals.model import total_probabilities


def make_logs(game_count=5):
    rows = []
    for game in range(1, game_count + 1):
        home_points = 110 + game
        away_points = 106 + game
        for team, matchup, points, result, plus_minus in [
            (1, "AAA vs. BBB", home_points, "W", home_points - away_points),
            (2, "BBB @ AAA", away_points, "L", away_points - home_points),
        ]:
            rows.append({
                "GAME_ID": str(game),
                "GAME_DATE": f"2024-01-{game:02d}",
                "TEAM_ID": team,
                "TEAM_ABBREVIATION": "AAA" if team == 1 else "BBB",
                "MATCHUP": matchup,
                "PTS": points,
                "WL": result,
                "PLUS_MINUS": plus_minus,
                "FGA": 85,
                "FTA": 20,
                "OREB": 10,
                "TOV": 12,
                "FG_PCT": 0.48,
                "FG3_PCT": 0.36,
                "FT_PCT": 0.78,
                "AST": 25,
                "REB": 45,
            })
    return pd.DataFrame(rows)


class TestFeaturePipeline(unittest.TestCase):
    def test_feature_pipeline_builds_paired_games(self):
        paired = make_matchup_rows(build_features(make_logs(4)))
        self.assertGreaterEqual(len(paired), 1)
        self.assertIn("target_total", paired.columns)

    def test_incomplete_status_and_missing_scores_never_enter_features(self):
        raw = make_logs(4)
        raw["GAME_STATUS_TEXT"] = "Final"
        partial = raw.iloc[-2:].copy()
        partial["GAME_ID"] = "unfinished"
        partial["GAME_DATE"] = "2024-01-05"
        partial["GAME_STATUS_TEXT"] = "In Progress"
        partial["PTS"] = [180, 177]
        partial["WL"] = ["W", "L"]
        missing_score = raw.iloc[-2:].copy()
        missing_score["GAME_ID"] = "missing-score"
        missing_score.loc[missing_score.index[0], "PTS"] = None
        missing_score.loc[missing_score.index[0], "WL"] = None
        combined = pd.concat([raw, partial, missing_score], ignore_index=True)

        clean = filter_completed_games(combined)
        features = build_features(combined)
        self.assertNotIn("unfinished", set(clean["GAME_ID"]))
        self.assertNotIn("missing-score", set(clean["GAME_ID"]))
        self.assertNotIn("unfinished", set(features["GAME_ID"]))
        self.assertNotIn("missing-score", set(features["GAME_ID"]))

    def test_blank_results_exclude_both_sides_of_a_game_even_with_nonzero_scores(self):
        raw = make_logs(4)
        raw.loc[raw["GAME_ID"] == "4", "WL"] = None
        clean = filter_completed_games(raw)
        self.assertNotIn("4", set(clean["GAME_ID"]))
        self.assertEqual(len(clean), 6)

    def test_exact_duplicate_rows_are_collapsed_and_conflicting_duplicate_games_rejected(self):
        raw = make_logs(4)
        exact_duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        clean = filter_completed_games(exact_duplicate)
        self.assertEqual(len(clean), len(raw))

        conflicting_duplicate = raw.copy()
        duplicate = raw.iloc[[0]].copy()
        duplicate["PTS"] += 1
        conflicting_duplicate = pd.concat([conflicting_duplicate, duplicate], ignore_index=True)
        clean = filter_completed_games(conflicting_duplicate)
        self.assertNotIn("1", set(clean["GAME_ID"]))

    def test_same_team_games_on_one_date_are_rejected_as_ambiguous(self):
        raw = make_logs(4)
        raw.loc[raw["GAME_ID"] == "4", "GAME_DATE"] = "2024-01-03"
        clean = filter_completed_games(raw)
        self.assertNotIn("3", set(clean["GAME_ID"]))
        self.assertNotIn("4", set(clean["GAME_ID"]))

    def test_target_game_result_does_not_change_its_pregame_features(self):
        raw = make_logs(5)
        altered = raw.copy()
        target_mask = altered["GAME_ID"] == "5"
        altered.loc[target_mask & (altered["TEAM_ID"] == 1), ["PTS", "PLUS_MINUS", "WL"]] = [300, 100, "W"]
        altered.loc[target_mask & (altered["TEAM_ID"] == 2), ["PTS", "PLUS_MINUS", "WL"]] = [200, -100, "L"]

        original_features = make_matchup_rows(build_features(raw)).set_index("GAME_ID")
        altered_features = make_matchup_rows(build_features(altered)).set_index("GAME_ID")
        pregame_columns = [
            column for column in original_features
            if column.startswith(("home_", "away_", "diff_"))
        ]
        pd.testing.assert_series_equal(
            original_features.loc["5", pregame_columns],
            altered_features.loc["5", pregame_columns],
        )

    def test_walk_forward_folds_never_train_on_their_test_dates(self):
        from nba_totals.backtest import _date_blocks

        data = pd.DataFrame({
            "GAME_DATE": pd.date_range("2024-01-01", periods=8, freq="D"),
            "target_total": range(200, 208),
        })
        folds = list(_date_blocks(data, min_train=3, step=2))
        self.assertTrue(folds)
        for train, test in folds:
            self.assertLess(train["GAME_DATE"].max(), test["GAME_DATE"].min())

    def test_empirical_total_probabilities_are_complementary_and_line_sensitive(self):
        artifact = {"calibration_residuals": [-4, -2, 0, 2, 4] * 6, "sigma": 3}
        over, under = total_probabilities(220, 220, artifact)
        lower_over, higher_under = total_probabilities(220, 222, artifact)
        self.assertEqual(over, 0.5)
        self.assertEqual(under, 0.5)
        self.assertAlmostEqual(lower_over, 0.3)
        self.assertAlmostEqual(higher_under, 0.7)
