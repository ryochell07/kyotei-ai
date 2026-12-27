CREATE TABLE IF NOT EXISTS fetch_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, url TEXT NOT NULL, fetched_at TEXT NOT NULL,
  http_status INTEGER, bytes INTEGER, attempts INTEGER, ok INTEGER NOT NULL, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_fetch ON fetch_log(source, fetched_at);
CREATE TABLE IF NOT EXISTS fetch_cooldown (source TEXT PRIMARY KEY, http_status INTEGER NOT NULL, until_at TEXT NOT NULL);
-- 予測台帳。締切前の予測だけを追記し、更新と削除はトリガーで拒否する。配列は float32 を zlib で圧縮して持つ
CREATE TABLE IF NOT EXISTS prediction (
  prediction_id TEXT PRIMARY KEY, race_id TEXT NOT NULL, predicted_at TEXT NOT NULL, closed_at TEXT NOT NULL,
  minutes_to_close REAL NOT NULL, stage TEXT NOT NULL,          -- base (出走表まで) / late (直前情報あり)
  model_id TEXT NOT NULL, git_commit TEXT, input_hash TEXT NOT NULL,
  absent TEXT NOT NULL DEFAULT '',         -- 予測時点で欠場と分かっていた艇
  probs BLOB NOT NULL,                     -- 3連単120通りの対数確率
  payouts BLOB NOT NULL                    -- 当たったときの平均払戻の推定 (value.VALUE_BETS の順)
);
CREATE INDEX IF NOT EXISTS idx_pred_race ON prediction(race_id, predicted_at);
CREATE TRIGGER IF NOT EXISTS prediction_no_update BEFORE UPDATE ON prediction BEGIN SELECT RAISE(ABORT, '予測台帳は変更できません'); END;
CREATE TRIGGER IF NOT EXISTS prediction_no_delete BEFORE DELETE ON prediction BEGIN SELECT RAISE(ABORT, '予測台帳は削除できません'); END;
CREATE TRIGGER IF NOT EXISTS prediction_only_before_close BEFORE INSERT ON prediction WHEN NEW.minutes_to_close <= 0
  BEGIN SELECT RAISE(ABORT, '締切後の予測は記録できません'); END;
