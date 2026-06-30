from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from swingopt.calendar import events_in_window, fit_event_weights, generate_sample_calendar, load_calendar
from swingopt.data.market import (
    compute_atr_pct,
    compute_momentum,
    estimate_iv_proxy,
    fetch_daily_bars,
    fetch_vix_daily,
    realized_vol_20d,
)
from swingopt.indices import build_index_row, fit_index_normalizers
from swingopt.labels import confusion_matrix_report, label_history
from swingopt.news.classifier import RegimeClassifier
from swingopt.strategy_table import build_strategy_table, save_strategy_table


class Trainer:
    def __init__(self, config: dict):
        self.config = config
        self.model_dir = Path(config["paths"]["model_dir"])

    def run(self, start: str = "2020-01-01", end: str | None = None) -> dict:
        symbol = self.config["symbol"]
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")

        daily = fetch_daily_bars(symbol, start, end)
        if daily.empty:
            raise RuntimeError(f"No market data for {symbol}")

        vix = fetch_vix_daily(start, end)
        daily["vix"] = vix.reindex(daily.index).ffill().bfill().fillna(20.0)
        daily["atr_pct"] = compute_atr_pct(daily).bfill().fillna(0.01)
        daily["iv_proxy"] = estimate_iv_proxy(daily)
        daily["realized_vol"] = realized_vol_20d(daily).bfill().fillna(0.15)
        daily["momentum"] = compute_momentum(daily, self.config["indices"]["momentum_days"]).fillna(0.0)
        daily["tsti"] = daily["vix"] / daily["realized_vol"].clip(0.05)

        cal_path = Path(self.config["paths"]["calendar_file"])
        calendar = load_calendar(cal_path) if cal_path.exists() else pd.DataFrame()
        if calendar.empty:
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            generate_sample_calendar(start, end).to_csv(cal_path, index=False)
            calendar = load_calendar(cal_path)

        labels = label_history(daily, self.config["label_thresholds"])
        if labels.empty:
            raise RuntimeError("Not enough history to build forward labels")

        # Forward sigma for event weight fitting
        fwd_days = self.config["label_thresholds"]["forward_days"]
        sigma_by_date = {}
        for i, d in enumerate(daily.index):
            if i + fwd_days < len(daily):
                w = daily.iloc[i + 1 : i + 1 + fwd_days]
                sigma_by_date[d.strftime("%Y-%m-%d")] = float(w["close"].pct_change().dropna().std())

        event_weights = fit_event_weights(calendar, pd.Series(sigma_by_date))
        norm = fit_index_normalizers(
            pd.DataFrame(
                {
                    "vix": daily["vix"],
                    "atr_pct": daily["atr_pct"],
                    "abs_momentum": daily["momentum"].abs(),
                    "spread_pct": 0.06,
                    "log_volume": np.log(daily["volume"].clip(1)),
                    "tsti": daily["tsti"],
                }
            )
        )

        classifier = RegimeClassifier()

        X_rows, y = [], []
        label_dates = list(labels.index)
        for d in label_dates:
            dt = pd.Timestamp(d)
            if dt not in daily.index:
                continue
            row = daily.loc[dt]
            events = events_in_window(calendar, dt, forward_days=7)
            idx = build_index_row(
                events,
                event_weights,
                float(row["vix"]),
                float(row["atr_pct"]),
                float(row["momentum"]),
                0.06,
                float(row["volume"]),
                float(row["iv_proxy"]),
                daily["iv_proxy"],
                float(row["realized_vol"]),
                norm,
                self.config["indices"]["meii_decay_days"],
                self.config["indices"]["iv_rank_window"],
            )
            X_rows.append(classifier.build_feature_vector(idx, events))
            y.append(labels.loc[d])

        X = np.nan_to_num(np.vstack(X_rows), nan=0.0)
        n = len(y)
        train_n = max(int(n * self.config["training"]["train_frac"]), 1)
        val_n = max(int(n * self.config["training"]["val_frac"]), 1)

        classifier.fit(X[:train_n], y[:train_n])

        y_val_pred = [classifier.predict(X[i])[0] for i in range(train_n, min(train_n + val_n, n))]
        report = confusion_matrix_report(y[train_n : train_n + len(y_val_pred)], y_val_pred)

        regime_entries: dict[str, list[int]] = {}
        date_to_idx = {daily.index[i].strftime("%Y-%m-%d"): i for i in range(len(daily))}
        for d in label_dates[:train_n]:
            regime = labels.loc[d]
            idx = date_to_idx.get(d)
            if idx is not None:
                regime_entries.setdefault(regime, []).append(idx)

        table = build_strategy_table(
            regime_entries,
            daily,
            self.config["simulation"],
            self.config["dte"],
            self.config["training"]["utility_lambda_std"],
            self.config["training"]["utility_mu_max_dd"],
        )

        self.model_dir.mkdir(parents=True, exist_ok=True)
        classifier.save(self.model_dir / "classifier.joblib")
        classifier.export_metrics(self.model_dir / "confusion_matrix.json", report)
        save_strategy_table(table, self.model_dir / "strategy_table.json")

        meta = {
            "event_weights": event_weights,
            "index_normalizers": norm,
            "n_days": n,
            "macro_f1": report["macro_f1"],
            "train_end": label_dates[train_n - 1],
            "horizon": "swing",
            "dte": self.config["dte"],
        }
        (self.model_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

        return {
            "macro_f1": report["macro_f1"],
            "per_class": report["per_class"],
            "strategy_table": table,
            "model_dir": str(self.model_dir),
        }
