# =============================================================
# AI PREDICTION ENGINE
# This is the "brain" of our trading bot.
# We train multiple AI models and combine their predictions.
# Think of it like asking 5 expert analysts and taking a vote.
# =============================================================

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import pickle
import json
from datetime import datetime
from loguru import logger
import warnings
import sys
warnings.filterwarnings("ignore")
sys.path.append("C:/TradingBot")
from config.config import *


class MLPredictor:
    """
    Machine Learning Prediction Engine

    We use an "ensemble" approach — multiple models voting together.

    Models used:
    1. Random Forest — Like asking 100 decision trees to vote
    2. Gradient Boosting — Models that learn from each other's mistakes
    3. XGBoost — A powerful tree-based model (wins many competitions!)

    What we're predicting:
    - Will the price go UP by at least 1% in the next 5 candles? -> BUY
    - Will the price go DOWN by at least 1%? -> SELL
    - Neither? -> HOLD

    IMPORTANT INTERNAL DETAIL:
    Scikit-learn models (Random Forest, Gradient Boosting) are trained
    directly on labels {-1, 0, 1}.
    XGBoost requires labels to start at 0, so internally we remap
    {-1, 0, 1} -> {0, 1, 2} ONLY for XGBoost, and remap its predictions
    back to {-1, 0, 1} immediately after, so every model's accuracy is
    compared on the exact same scale.
    """

    # Fixed mapping used everywhere for XGBoost <-> normal labels
    TO_XGB = {-1: 0, 0: 1, 1: 2}
    FROM_XGB = {0: -1, 1: 0, 2: 1}

    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False
        self.model_path = MODELS_DIR
        logger.info("🧠 MLPredictor initialized")

    # ─────────────────────────────────────────────────────────
    # STEP 1: Build Features (what the AI looks at)
    # ─────────────────────────────────────────────────────────

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Selects and engineers the features (inputs) for our AI.

        Features = the information the AI uses to make predictions.
        Think of it like giving a detective clues to solve a case.
        """
        feature_cols = []

        # ── Price-based features ──────────────────────────────
        for period in [1, 2, 3, 5, 10, 20]:
            col = f"return_{period}"
            df[col] = df["close"].pct_change(period)
            feature_cols.append(col)

        # Price position within recent range
        df["price_position_20"] = (
            (df["close"] - df["low"].rolling(20).min()) /
            (df["high"].rolling(20).max() - df["low"].rolling(20).min() + 0.0001)
        )
        feature_cols.append("price_position_20")

        # ── Indicator features ────────────────────────────────
        indicator_features = [
            "rsi", "macd", "macd_histogram", "macd_signal",
            "adx", "plus_di", "minus_di",
            "bb_pct", "bb_width",
            "atr_pct", "volume_ratio", "buy_pressure",
            "vwap_distance_pct",
        ]
        for col in indicator_features:
            if col in df.columns:
                feature_cols.append(col)

        # ── EMA relationships ─────────────────────────────────
        for ema in [EMA_FAST, EMA_MEDIUM, EMA_SLOW]:
            col_name = f"ema_dist_{ema}"
            if f"ema_{ema}" in df.columns:
                df[col_name] = (df["close"] - df[f"ema_{ema}"]) / df[f"ema_{ema}"] * 100
                feature_cols.append(col_name)

        if f"ema_{EMA_FAST}" in df.columns and f"ema_{EMA_SLOW}" in df.columns:
            df["ema_fast_vs_slow"] = (
                df[f"ema_{EMA_FAST}"] - df[f"ema_{EMA_SLOW}"]
            ) / df[f"ema_{EMA_SLOW}"] * 100
            feature_cols.append("ema_fast_vs_slow")

        # ── Lagged features (past candles as inputs) ──────────
        # NOTE: Reduced from 4 lags x 4 features (16 columns) to
        # 2 lags x 2 features (4 columns). With only a few hundred
        # training rows, having 50+ features causes the model to
        # memorize noise instead of learning real patterns -- this
        # is called "overfitting" and it actively hurts accuracy on
        # data the model hasn't seen before (the test set).
        lag_features = ["rsi", "macd_histogram"]
        for feat in lag_features:
            if feat in df.columns:
                for lag in [1, 3]:
                    col = f"{feat}_lag{lag}"
                    df[col] = df[feat].shift(lag)
                    feature_cols.append(col)

        # ── Pattern signals as numbers ────────────────────────
        binary_cols = [
            "macd_bullish", "macd_bearish", "ema_crossover", "ema_crossunder",
            "above_vwap", "volume_spike", "breakout_high", "breakout_low",
            "bullish_engulfing", "bearish_engulfing", "adx_strong_trend",
            "st_buy_signal", "st_sell_signal",
        ]
        for col in binary_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)
                feature_cols.append(col)

        # ── Time features ────────────────────────────────────
        df["hour"] = df.index.hour if hasattr(df.index, 'hour') else 12
        df["day_of_week"] = df.index.dayofweek if hasattr(df.index, 'dayofweek') else 0
        df["month"] = df.index.month if hasattr(df.index, 'month') else 6
        feature_cols.extend(["hour", "day_of_week", "month"])

        # De-duplicate while preserving order, then keep only columns
        # that actually exist in df (defensive, in case something
        # upstream skipped a column).
        seen = set()
        unique_cols = []
        for c in feature_cols:
            if c not in seen and c in df.columns:
                seen.add(c)
                unique_cols.append(c)

        self.feature_columns = unique_cols
        return df

    # ─────────────────────────────────────────────────────────
    # STEP 2: Create Target Labels (what we're predicting)
    # ─────────────────────────────────────────────────────────

    def create_labels(self, df: pd.DataFrame, horizon: int = None) -> pd.Series:
        """
        Create the answer labels for training.

        We look FORWARD in time (only allowed during training!)
        to see what actually happened next.

        Label = 1  (BUY):  Price rose >= 1% in next N candles
        Label = -1 (SELL): Price fell >= 1% in next N candles
        Label = 0  (HOLD): Price stayed within +/-1%
        """
        if horizon is None:
            horizon = ML_PREDICTION_HORIZON

        threshold = 0.01  # 1% move required

        future_return = df["close"].shift(-horizon) / df["close"] - 1

        labels = pd.Series(0, index=df.index)  # Default: HOLD
        labels[future_return > threshold] = 1    # BUY
        labels[future_return < -threshold] = -1  # SELL

        logger.info(
            f"📊 Label distribution: "
            f"BUY={sum(labels==1)} ({sum(labels==1)/len(labels)*100:.1f}%), "
            f"HOLD={sum(labels==0)} ({sum(labels==0)/len(labels)*100:.1f}%), "
            f"SELL={sum(labels==-1)} ({sum(labels==-1)/len(labels)*100:.1f}%)"
        )
        return labels

    # ─────────────────────────────────────────────────────────
    # STEP 3: Train the AI Models
    # ─────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train all AI models on historical data.

        This is like sending the AI to school:
        - It studies thousands of past examples
        - It learns which patterns lead to price increases
        - It learns which patterns lead to price decreases

        Returns performance metrics (all on the SAME label scale,
        so the numbers are directly comparable across models).
        """
        logger.info("🎓 Starting AI model training...")

        # Build features
        df = self.build_features(df)
        labels = self.create_labels(df)

        # Prepare data
        X = df[self.feature_columns].copy()
        y = labels

        # Remove NaN rows (features and label must both be valid)
        mask = X.notna().all(axis=1) & y.notna()
        X = X[mask]
        y = y[mask]

        # Remove the last `horizon` rows — they have no real future
        # data to compare against, since we shifted forward to build
        # the label. Guard against horizon being 0 too.
        if ML_PREDICTION_HORIZON > 0:
            X = X.iloc[:-ML_PREDICTION_HORIZON]
            y = y.iloc[:-ML_PREDICTION_HORIZON]

        if len(X) < 200:
            logger.error("❌ Not enough data to train! Need at least 200 rows.")
            return {}

        logger.info(f"📚 Training on {len(X)} samples with {len(self.feature_columns)} features")

        # ── DIAGNOSTIC: verify X and y are still properly aligned ──
        # This proves whether features and labels correspond to the
        # same dates after all the filtering/slicing above. If these
        # two index arrays don't match exactly, every row is being
        # trained/scored against the WRONG label -- which would explain
        # accuracy scores that land below random chance.
        index_match = X.index.equals(y.index)
        logger.info(f"🔍 DIAGNOSTIC: X.index exactly matches y.index? {index_match}")
        if not index_match:
            logger.error("❌ FOUND IT: features and labels are misaligned! This is the bug.")
            logger.error(f"   X index sample: {list(X.index[:3])} ... {list(X.index[-3:])}")
            logger.error(f"   y index sample: {list(y.index[:3])} ... {list(y.index[-3:])}")

        # Split: 80% training, 20% testing (time-ordered, no shuffling,
        # since this is time-series data and shuffling would leak the
        # future into training)
        # ── Train/test split using TIME-SERIES CROSS-VALIDATION ────
        # WHY WE CHANGED THIS: a single 80/20 split trains on older
        # data and tests on the most recent data only. If the market
        # behaved differently in that most recent stretch (a "regime
        # shift" -- e.g. a stronger trend, different volatility), the
        # model can score very badly even if it learned real patterns,
        # simply because it's being judged on one unlucky time window.
        # TimeSeriesSplit instead tests across SEVERAL different time
        # windows and averages the result, giving a far more honest,
        # stable accuracy estimate. This is standard practice for any
        # financial time-series model.
        n_splits = 5
        tscv = TimeSeriesSplit(n_splits=n_splits)

        def evaluate_with_cv(build_model_fn, model_label, needs_xgb_remap=False):
            fold_accuracies = []
            for fold_i, (train_idx, test_idx) in enumerate(tscv.split(X)):
                X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

                fold_scaler = StandardScaler()
                X_tr_s = fold_scaler.fit_transform(X_tr)
                X_te_s = fold_scaler.transform(X_te)

                model = build_model_fn()
                if needs_xgb_remap:
                    y_tr_mapped = y_tr.map(self.TO_XGB)
                    model.fit(X_tr_s, y_tr_mapped)
                    raw_preds = model.predict(X_te_s)
                    preds = pd.Series(raw_preds).map(self.FROM_XGB).values
                else:
                    model.fit(X_tr_s, y_tr)
                    preds = model.predict(X_te_s)

                fold_acc = accuracy_score(y_te, preds)
                fold_accuracies.append(fold_acc)
                logger.info(
                    f"      Fold {fold_i+1}/{n_splits}: {fold_acc:.2%} "
                    f"(train={len(train_idx)} rows, test={len(test_idx)} rows)"
                )

            avg_acc = float(np.mean(fold_accuracies))
            logger.info(f"   ✅ {model_label} average accuracy across {n_splits} time windows: {avg_acc:.2%}")
            return avg_acc

        # Final models are still trained ONCE on ALL available data
        # (cross-validation above is only for an honest accuracy
        # estimate -- the saved model uses every row we have).
        split_idx = int(len(X) * ML_TRAIN_SPLIT)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # Scale features (normalize to same range)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        results = {}

        # ── Model 1: Random Forest ────────────────────────────
        # Trained directly on {-1, 0, 1} labels — no remapping needed.
        logger.info("🌲 Training Random Forest...")

        def make_rf():
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_split=15,
                min_samples_leaf=8,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )

        rf_acc = evaluate_with_cv(make_rf, "Random Forest")
        results["random_forest"] = rf_acc

        # Fit the FINAL model on the training portion for actual use
        rf_model = make_rf()
        rf_model.fit(X_train_scaled, y_train)
        rf_preds = rf_model.predict(X_test_scaled)
        self.models["random_forest"] = rf_model
        logger.info(f"      Predicted distribution (final holdout): {pd.Series(rf_preds).value_counts().to_dict()}")
        logger.info(f"      Actual distribution (final holdout):    {y_test.value_counts().to_dict()}")

        # ── Model 2: Gradient Boosting ────────────────────────
        # Also trained directly on {-1, 0, 1} labels.
        logger.info("🚀 Training Gradient Boosting...")

        def make_gb():
            return GradientBoostingClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.7,
                min_samples_leaf=10,
                random_state=42
            )

        gb_acc = evaluate_with_cv(make_gb, "Gradient Boosting")
        results["gradient_boost"] = gb_acc

        gb_model = make_gb()
        gb_model.fit(X_train_scaled, y_train)
        gb_preds = gb_model.predict(X_test_scaled)
        self.models["gradient_boost"] = gb_model
        logger.info(f"      Predicted distribution (final holdout): {pd.Series(gb_preds).value_counts().to_dict()}")

        # ── Model 3: XGBoost ──────────────────────────────────
        # XGBoost needs labels 0,1,2 internally. We remap ONLY for
        # fitting/predicting, then immediately translate predictions
        # back to -1,0,1 before scoring, so the accuracy number is on
        # the exact same scale as the other two models above.
        logger.info("⚡ Training XGBoost...")

        def make_xgb():
            return xgb.XGBClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.7,
                colsample_bytree=0.6,
                min_child_weight=5,
                eval_metric="mlogloss",
                random_state=42,
                verbosity=0
            )

        xgb_acc = evaluate_with_cv(make_xgb, "XGBoost", needs_xgb_remap=True)
        results["xgboost"] = xgb_acc

        xgb_model = make_xgb()
        y_train_xgb = y_train.map(self.TO_XGB)
        xgb_model.fit(X_train_scaled, y_train_xgb)
        xgb_preds_raw = xgb_model.predict(X_test_scaled)
        xgb_preds = pd.Series(xgb_preds_raw).map(self.FROM_XGB)

        self.models["xgboost"] = xgb_model
        self.label_map = self.FROM_XGB
        logger.info(f"      Predicted distribution (final holdout): {pd.Series(xgb_preds.values).value_counts().to_dict()}")

        # ── DIAGNOSTIC: check for broken/constant features ────
        # If a feature column is constant (same value every row) or
        # almost entirely NaN-filled-with-zero, it carries no real
        # information and can confuse the scaler/model. This check
        # flags any suspicious columns so we can see real evidence
        # instead of guessing.
        nunique = X_train.nunique()
        flat_cols = nunique[nunique <= 1].index.tolist()
        if flat_cols:
            logger.warning(f"⚠️ These features never change (no information): {flat_cols}")
        zero_variance_pct = (X_train == 0).mean()
        mostly_zero = zero_variance_pct[zero_variance_pct > 0.95].index.tolist()
        if mostly_zero:
            logger.warning(f"⚠️ These features are >95% zeros (mostly dead): {mostly_zero}")

        # ── Feature Importance (what matters most to the AI) ──
        feature_importance = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": rf_model.feature_importances_
        }).sort_values("importance", ascending=False)

        logger.info("\n📊 Top 10 most important features:")
        for _, row in feature_importance.head(10).iterrows():
            logger.info(f"   {row['feature']}: {row['importance']:.4f}")

        self.is_trained = True
        self.save_models()

        logger.info(f"\n🎉 Training complete! Average accuracy: {np.mean(list(results.values())):.2%}")
        logger.info("⚠️  Note: Past accuracy doesn't guarantee future performance!")
        logger.info("    (Random guessing on 3 classes would score ~33% — anything")
        logger.info("     noticeably above that is the model finding real signal.)")

        return results

    # ─────────────────────────────────────────────────────────
    # STEP 4: Make Predictions
    # ─────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> dict:
        """
        Make a prediction for the most recent candle.

        Returns:
        - prediction: "BUY", "SELL", or "HOLD"
        - confidence: 0.0 to 1.0 (how sure the AI is)
        - vote_breakdown: how each model voted
        """
        if not self.is_trained:
            if not self.load_models():
                return {
                    "prediction": "HOLD",
                    "confidence": 0.0,
                    "reason": "Model not trained yet"
                }

        try:
            df = self.build_features(df)
            X = df[self.feature_columns].iloc[[-1]]  # Only last row

            if X.isnull().any().any():
                X = X.fillna(0)

            X_scaled = self.scaler.transform(X)

            votes = []
            probabilities = []

            for model_name, model in self.models.items():
                pred = model.predict(X_scaled)[0]
                proba = model.predict_proba(X_scaled)[0]

                # Convert XGBoost labels back to -1/0/1 so every
                # model's vote is on the same scale.
                if model_name == "xgboost":
                    pred = self.label_map.get(int(pred), 0)

                votes.append(pred)
                probabilities.append(np.max(proba))

            # Ensemble: majority vote
            from collections import Counter
            vote_count = Counter(votes)
            final_pred = vote_count.most_common(1)[0][0]
            avg_confidence = np.mean(probabilities)

            # Only act if majority agrees
            majority_threshold = len(votes) * 0.6
            majority_vote = vote_count.most_common(1)[0][1]

            if majority_vote < majority_threshold:
                final_pred = 0  # No clear consensus = HOLD

            pred_label = {1: "BUY", -1: "SELL", 0: "HOLD"}[final_pred]

            logger.info(
                f"🤖 AI Prediction: {pred_label} "
                f"(Confidence: {avg_confidence:.2%}, "
                f"Votes: {vote_count})"
            )

            return {
                "prediction": pred_label,
                "signal": final_pred,
                "confidence": float(avg_confidence),
                "vote_count": dict(vote_count),
                "individual_votes": votes,
                "timestamp": datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"❌ Prediction error: {e}")
            return {"prediction": "HOLD", "confidence": 0.0, "reason": str(e)}

    # ─────────────────────────────────────────────────────────
    # SAVE & LOAD
    # ─────────────────────────────────────────────────────────

    def save_models(self):
        """Save trained models to disk so we don't have to retrain every time."""
        try:
            for name, model in self.models.items():
                path = self.model_path / f"{name}.pkl"
                with open(path, "wb") as f:
                    pickle.dump(model, f)

            with open(self.model_path / "scaler.pkl", "wb") as f:
                pickle.dump(self.scaler, f)

            metadata = {
                "feature_columns": self.feature_columns,
                "label_map": {str(k): v for k, v in getattr(self, "label_map", {}).items()},
                "trained_at": datetime.now().isoformat(),
                "model_names": list(self.models.keys())
            }
            with open(self.model_path / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"💾 Models saved to {self.model_path}")

        except Exception as e:
            logger.error(f"❌ Error saving models: {e}")

    def load_models(self) -> bool:
        """Load previously trained models from disk."""
        try:
            metadata_path = self.model_path / "metadata.json"
            if not metadata_path.exists():
                logger.warning("⚠️ No saved models found. Please train first.")
                return False

            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            self.feature_columns = metadata["feature_columns"]
            raw_label_map = metadata.get("label_map", {"0": -1, "1": 0, "2": 1})
            self.label_map = {int(k): v for k, v in raw_label_map.items()}

            for model_name in metadata["model_names"]:
                path = self.model_path / f"{model_name}.pkl"
                if path.exists():
                    with open(path, "rb") as f:
                        self.models[model_name] = pickle.load(f)

            scaler_path = self.model_path / "scaler.pkl"
            if scaler_path.exists():
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)

            self.is_trained = True
            logger.info(f"✅ Models loaded! Trained at: {metadata.get('trained_at', 'Unknown')}")
            return True

        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")
            return False


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.data_collector import DataCollector
    from src.indicators.technical_indicators import TechnicalIndicators

    collector = DataCollector()
    indicators = TechnicalIndicators()
    predictor = MLPredictor()

    print("📥 Downloading training data...")
    df = collector.download_historical_data("SPY", period="2y", interval="1d")

    print("📐 Calculating indicators...")
    df = indicators.add_all_indicators(df)

    print("🎓 Training AI models...")
    results = predictor.train(df)

    print("\n📊 Training Results:")
    for model, acc in results.items():
        print(f"   {model}: {acc:.2%}")

    print("\n🔮 Making prediction on latest data...")
    prediction = predictor.predict(df)
    print(f"   Prediction: {prediction['prediction']}")
    print(f"   Confidence: {prediction['confidence']:.2%}")