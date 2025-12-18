import pandas as pd
import numpy as np
import warnings

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    _SKLEARN_AVAILABLE = True
except Exception as e:
    _SKLEARN_AVAILABLE = False
    warnings.warn(
        "scikit-learn or one of its compiled dependencies failed to import: "
        f"{e}\nFalling back to a minimal numpy-based LinearRegression and simple metrics."
    )

    class LinearRegression:
        """Minimal replacement for sklearn.linear_model.LinearRegression."""

        def __init__(self):
            self.coef_ = None
            self.intercept_ = 0.0

        def fit(self, X, y):
            X_arr = np.asarray(X)
            y_arr = np.asarray(y)
            ones = np.ones((X_arr.shape[0], 1))
            A = np.hstack([ones, X_arr])
            sol, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
            self.intercept_ = float(sol[0])
            self.coef_ = np.asarray(sol[1:])
            return self

        def predict(self, X):
            X_arr = np.asarray(X)
            return (self.intercept_ + X_arr.dot(self.coef_)).ravel()

    def mean_absolute_error(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        return np.mean(np.abs(y_true - y_pred))

    def mean_squared_error(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        return np.mean((y_true - y_pred) ** 2)

from datetime import datetime, timedelta


def build_model_from_csv(csv_path: str = 'bawang_merah_bappebti.csv'):
        """
        Build and return a trained model, feature column list, and the
        resampled dataframe (with 'price' column) from the given CSV.

        Returns:
            model, feature_columns, df_ts
        """
        df = pd.read_csv(csv_path)
        df_ts = prepare_time_series_data(df)
        
        df_features = create_time_series_features(df_ts.copy())
        model, feature_columns = train_time_series_model(df_features)
        return model, feature_columns, df_ts

_TF_AVAILABLE = False

def prepare_time_series_data(df):
    """
    Menyiapkan data time series dengan feature engineering
    """
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    df = df.groupby('date')['price'].mean().reset_index()
    df = df.set_index('date')

    df = df.resample('D').mean()
    df['price'] = df['price'].fillna(method='ffill')

    return df

def create_time_series_features(df):
    """
    Membuat features untuk time series forecasting
    """
    # Create lag features (7 hari sebelumnya)
    for i in range(1, 8):
        df[f'lag_{i}'] = df['price'].shift(i)

    # Create rolling statistics
    df['rolling_mean_7'] = df['price'].rolling(window=7).mean()
    df['rolling_std_7'] = df['price'].rolling(window=7).std().fillna(0)

    # Seasonal features
    df['day_of_week'] = df.index.dayofweek
    df['day_of_month'] = df.index.day
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['day_of_year'] = df.index.dayofyear

    df = df.dropna()
    return df

def train_time_series_model(df):
    """
    Melatih model untuk time series forecasting.
    Jika TensorFlow tersedia, latih model Keras sederhana dan bandingkan MAE.
    """
    feature_columns = [col for col in df.columns if col != 'price']
    X = df[feature_columns]
    y = df['price']

    # Time-based holdout (80% train, 20% val)
    n = len(df)
    split = max(int(n * 0.8), 1)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    # Train sklearn / fallback LinearRegression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    try:
        lr_val_pred = lr.predict(X_val)
    except Exception:
        lr_val_pred = lr.predict(X_val.values)
    lr_mae = mean_absolute_error(y_val, lr_val_pred)

    # Validation diagnostics (help find why metrics might be zero)
    try:
        val_y = np.asarray(y_val)
        val_y_pred = np.asarray(lr_val_pred)
        val_mae = float(np.mean(np.abs(val_y - val_y_pred)))
        val_rmse = float(np.sqrt(np.mean((val_y - val_y_pred) ** 2)))
        ss_res_val = np.sum((val_y - val_y_pred) ** 2)
        ss_tot_val = np.sum((val_y - np.mean(val_y)) ** 2)
        val_r2 = 1.0 - ss_res_val / ss_tot_val if ss_tot_val != 0 else float('nan')
        warnings.warn(
            f"Validation metrics: MAE={val_mae:.4f}, RMSE={val_rmse:.4f}, R2={val_r2:.4f}, n_val={len(val_y)}"
        )
    except Exception:
        pass

    # Fit final model on full data using selected linear regressor
    try:
        lr.fit(X, y)
        final_model = lr
    except Exception:
        # fallback: try fitting on numpy arrays
        lr.fit(X.values, y.values)
        final_model = lr

    # Evaluate on training set (simple diagnostics)
    try:
        y_pred = final_model.predict(X)
    except Exception:
        y_pred = final_model.predict(X.values)

    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    # compute R^2 manually to avoid depending on sklearn's score
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0

    # Training diagnostics: check targets/predictions for degenerate cases
    try:
        y_arr = np.asarray(y)
        pred_arr = np.asarray(y_pred)
        unique_y = np.unique(y_arr).size
        unique_pred = np.unique(pred_arr).size
        std_y = float(np.std(y_arr))
        all_equal = bool(np.allclose(y_arr, pred_arr))
        warnings.warn(
            f"Train metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, n={len(y_arr)}, "
            f"unique_y={unique_y}, unique_pred={unique_pred}, std_y={std_y:.6f}, all_equal={all_equal}"
        )
        if mae == 0 or rmse == 0:
            if unique_y == 1:
                warnings.warn("All target values are identical; metrics zero because target is constant.")
            elif all_equal:
                warnings.warn("Predictions exactly match targets (possible exact fit).")
    except Exception:
        pass

    # minimal logging
    warnings.warn(f"Model trained: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}")

    return final_model, feature_columns


def compute_success_rate(y_true, y_pred, rel_tol=0.1):
    """
    Menghitung persentase prediksi yang dianggap "berhasil".

    Keberhasilan didefinisikan sebagai error relatif <= `rel_tol`.
    Untuk nilai target very-close-to-zero, pembagi diganti menjadi 1.0
    agar perhitungan tetap stabil (menggunakan absolute error pada kasus itu).

    Args:
        y_true: array-like dari nilai aktual
        y_pred: array-like dari nilai prediksi
        rel_tol: ambang error relatif (mis. 0.1 = 10%)

    Returns:
        success_rate (float): persentase (0-100)
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.size == 0:
        return 0.0

    # hindari pembagian dengan 0: pakai 1.0 jika target hampir nol
    denom = np.where(np.abs(y_true) > 1e-8, np.abs(y_true), 1.0)
    rel_err = np.abs(y_true - y_pred) / denom
    success = rel_err <= rel_tol
    return float(100.0 * np.sum(success) / success.size)


def evaluate_holdout_metrics(df, feature_columns, model, rel_tol=0.1):
    """
    Evaluasi model pada holdout time-based (80% train, 20% val) dan
    kembalikan MAE, RMSE, R2, serta persentase keberhasilan prediksi.

    Args:
        df: dataframe fitur (hasil `create_time_series_features`) yang berisi kolom `price` dan feature_columns
        feature_columns: list of feature column names
        model: model terlatih yang mempunyai method `predict`
        rel_tol: ambang error relatif untuk menganggap prediksi berhasil

    Returns:
        dict dengan keys: `mae`, `rmse`, `r2`, `success_rate`, `n_val`
    """
    X = df[feature_columns]
    y = df['price']
    n = len(df)
    split = max(int(n * 0.8), 1)
    X_val = X.iloc[split:]
    y_val = y.iloc[split:]

    if y_val.size == 0:
        return {"mae": None, "rmse": None, "r2": None, "success_rate": None, "n_val": 0}

    try:
        y_pred = model.predict(X_val)
    except Exception:
        y_pred = model.predict(X_val.values)

    y_arr = np.asarray(y_val)
    pred_arr = np.asarray(y_pred)

    mae = float(np.mean(np.abs(y_arr - pred_arr)))
    rmse = float(np.sqrt(np.mean((y_arr - pred_arr) ** 2)))
    ss_res = np.sum((y_arr - pred_arr) ** 2)
    ss_tot = np.sum((y_arr - np.mean(y_arr)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else float('nan')

    success_rate = compute_success_rate(y_arr, pred_arr, rel_tol=rel_tol)

    return {"mae": mae, "rmse": rmse, "r2": r2, "success_rate": success_rate, "n_val": int(y_arr.size)}


def compute_time_series_errors(df, feature_columns, model, rolling_window: int = 30):
    """
    Mengembalikan DataFrame berisi nilai aktual, prediksi, error absolute dan rolling MAE/RMSE.

    Args:
        df: dataframe hasil `create_time_series_features()` dengan index bertipe datetime
        feature_columns: list of feature column names
        model: trained model dengan method `predict`
        rolling_window: window (hari) untuk rolling MAE/RMSE

    Returns:
        df_err: DataFrame yang menambahkan kolom `y_pred`, `abs_err`, `sq_err`,
                `mae_rolling`, `rmse_rolling`.
    """
    X = df[feature_columns]
    y = df['price']
    try:
        y_pred = model.predict(X)
    except Exception:
        y_pred = model.predict(X.values)

    df_err = df.copy()
    df_err = df_err.assign(y_pred=np.asarray(y_pred))
    df_err['abs_err'] = np.abs(df_err['price'] - df_err['y_pred'])
    df_err['sq_err'] = (df_err['price'] - df_err['y_pred']) ** 2
    df_err['mae_rolling'] = df_err['abs_err'].rolling(window=rolling_window, min_periods=1).mean()
    df_err['rmse_rolling'] = np.sqrt(df_err['sq_err'].rolling(window=rolling_window, min_periods=1).mean())

    return df_err


def degradation_summary(df_err, recent_days: int = 90, baseline_days: int = 365, rel_threshold: float = 0.2):
    """
    Menilai apakah terjadi degradasi akurasi pada periode recent dibanding baseline.

    - recent_days: periode terakhir (dalam hari) untuk menilai performa sekarang
    - baseline_days: periode sebelum recent yang dijadikan baseline
    - rel_threshold: ambang persentase kenaikan MAE (mis. 0.2 = 20%) untuk menandai degradasi

    Returns dict:
        {"mae_recent", "mae_baseline", "pct_increase", "degraded" , "n_recent", "n_baseline"}
    """
    if not isinstance(df_err.index, pd.DatetimeIndex):
        try:
            df_err = df_err.set_index(pd.to_datetime(df_err.index))
        except Exception:
            raise ValueError("df_err index must be datetime-like")

    end = df_err.index.max()
    start_recent = end - pd.Timedelta(days=recent_days - 1)
    start_baseline = max(df_err.index.min(), end - pd.Timedelta(days=recent_days + baseline_days - 1))

    recent = df_err.loc[start_recent:end]
    baseline = df_err.loc[start_baseline:start_recent - pd.Timedelta(days=1)] if start_baseline < start_recent else pd.DataFrame()

    mae_recent = float(recent['abs_err'].mean()) if not recent.empty else float('nan')
    mae_baseline = float(baseline['abs_err'].mean()) if not baseline.empty else float('nan')

    if np.isnan(mae_baseline) or mae_baseline == 0:
        pct_increase = float('inf') if not np.isnan(mae_recent) and mae_recent > 0 else 0.0
    else:
        pct_increase = (mae_recent - mae_baseline) / mae_baseline

    degraded = False
    if not np.isnan(pct_increase) and np.isfinite(pct_increase):
        degraded = pct_increase >= rel_threshold

    return {
        "mae_recent": mae_recent,
        "mae_baseline": mae_baseline,
        "pct_increase": pct_increase,
        "degraded": bool(degraded),
        "n_recent": int(len(recent)),
        "n_baseline": int(len(baseline)),
    }


def predict_on_historical(model, df_ts, feature_columns):
    """
    Buat prediksi model untuk semua tanggal historis yang memiliki fitur.

    Returns DataFrame with columns: price, y_pred, abs_err, pct_err
    Index is datetime index matching the feature rows.
    """
    df_features = create_time_series_features(df_ts.copy())
    X = df_features[feature_columns]
    try:
        y_pred = model.predict(X)
    except Exception:
        y_pred = model.predict(X.values)

    df_out = df_features.copy()
    df_out['y_pred'] = np.asarray(y_pred)
    df_out['abs_err'] = np.abs(df_out['price'] - df_out['y_pred'])
    df_out['pct_err'] = np.where(df_out['price'] != 0, df_out['abs_err'] / df_out['price'] * 100.0, np.nan)
    return df_out


def historical_metrics(df_preds):
    """
    Hitung MAE, RMSE, R2 pada DataFrame hasil `predict_on_historical`.

    Returns dict: {mae, rmse, r2, n}
    """
    y = df_preds['price'].values
    y_pred = df_preds['y_pred'].values
    mae = float(np.mean(np.abs(y - y_pred)))
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else float('nan')
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y))}


def yearly_metrics(df_preds, year: int):
    """
    Hitung MAE, RMSE untuk tahun tertentu dari DataFrame hasil predict_on_historical.

    Args:
        df_preds: DataFrame dengan index datetime (hasil predict_on_historical)
        year: tahun yang ingin dievaluasi (mis. 2024)

    Returns:
        dict: {mae, rmse, n, start_date, end_date} atau None jika tahun tidak ada
    """
    if not isinstance(df_preds.index, pd.DatetimeIndex):
        try:
            df_preds = df_preds.set_index(pd.to_datetime(df_preds.index))
        except Exception:
            return None

    year_data = df_preds[df_preds.index.year == year]
    if year_data.empty:
        return None

    y = year_data['price'].values
    y_pred = year_data['y_pred'].values
    mae = float(np.mean(np.abs(y - y_pred)))
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

    return {
        "mae": mae,
        "rmse": rmse,
        "n": int(len(y)),
        "start_date": year_data.index.min().date(),
        "end_date": year_data.index.max().date(),
    }

def predict_specific_date(model, df, feature_columns, target_date):
    """
    Memprediksi harga pada tanggal tertentu
    """
    if isinstance(target_date, str):
        target_date = datetime.strptime(target_date, '%Y-%m-%d')

    if target_date in df.index:
        actual_price = df.loc[target_date, 'price']
        return actual_price, True

    last_date = df.index[-1]
    days_ahead = (target_date - last_date).days

    if days_ahead <= 0:
        print("Tanggal yang diminta sudah lewat atau sama dengan data terakhir.")
        return None, False

    current_data = df.copy()
    predictions = []

    for day in range(1, days_ahead + 1):
        prediction_date = last_date + timedelta(days=day)

        features = {}
        recent_prices = list(current_data['price'].iloc[-7:]) + predictions

        for lag in range(1, 8):
            if len(recent_prices) >= lag:
                features[f'lag_{lag}'] = recent_prices[-lag]
            else:
                features[f'lag_{lag}'] = current_data['price'].iloc[-1]

        window_prices = recent_prices[-7:] if len(recent_prices) >= 7 else recent_prices
        features['rolling_mean_7'] = np.mean(window_prices) if window_prices else current_data['price'].iloc[-1]
        features['rolling_std_7'] = np.std(window_prices) if len(window_prices) > 1 else 0

        features['day_of_week'] = prediction_date.dayofweek
        features['day_of_month'] = prediction_date.day
        features['month'] = prediction_date.month
        features['quarter'] = (prediction_date.month - 1) // 3 + 1
        features['day_of_year'] = prediction_date.timetuple().tm_yday

        feature_df = pd.DataFrame([features])
        # ensure columns order and fill missing with 0
        for col in feature_columns:
            if col not in feature_df.columns:
                feature_df[col] = 0.0
        feature_df = feature_df[feature_columns]

        # Make prediction: wrapper and sklearn accept DataFrame/array
        try:
            prediction = model.predict(feature_df)[0]
        except Exception:
            prediction = model.predict(feature_df.values)[0]

        prediction = max(0, float(prediction))
        predictions.append(prediction)

        if prediction_date == target_date:
            return prediction, False

        # append to current_data for next iteration
        new_row = pd.DataFrame({'price': prediction}, index=[prediction_date])
        current_data = pd.concat([current_data, new_row])

    return predictions[-1], False

def display_result(target_date, predicted_price, is_actual=False):
    """
    Menampilkan hasil prediksi/harga aktual dengan format yang rapi
    """
    print("\n" + "="*50)

    if is_actual:
        print("🎯 HASIL - DATA AKTUAL")
        print("="*50)
        print(f"📅 Tanggal    : {target_date.strftime('%A, %d %B %Y')}")
        print(f"💰 Harga      : Rp {predicted_price:,.0f}")
        print(f"📊 Status     : Data Historis Tersedia")
    else:
        print("🎯 HASIL - PREDIKSI")
        print("="*50)
        print(f"📅 Tanggal    : {target_date.strftime('%A, %d %B %Y')}")
        print(f"🔮 Harga      : Rp {predicted_price:,.0f}")
        print(f"📊 Status     : Prediksi AI")

    print("="*50)

def main():
    """
    Fungsi utama untuk interaksi dengan user
    """
    import os
    import sys

    default_csv = 'bawang_merah_bappebti.csv'
    csv_path = default_csv

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]

    print(f"Memuat data harga bawang merah dari: {csv_path}...")

    if not os.path.isabs(csv_path):
        csv_path = os.path.abspath(csv_path)

    if not os.path.exists(csv_path):
        print("❌ File CSV tidak ditemukan.")
        print(f"  Mencari di working directory: {os.getcwd()}")
        print(f"  Dicari path lengkap: {csv_path}")
        print("Solusi: pastikan file CSV ada di lokasi tersebut, atau jalankan:\n  python prediction.py <path_ke_csv>")
        return

    df = pd.read_csv(csv_path)
    df_ts = prepare_time_series_data(df)
    df_features = create_time_series_features(df_ts)

    print("Melatih model...")
    model, feature_columns = train_time_series_model(df_features)

    print(f"Data terakhir yang tersedia: {df_ts.index[-1].strftime('%Y-%m-%d')}")
    print(f"Harga terakhir: Rp {df_ts['price'].iloc[-1]:,.0f}")

    # simple CLI loop
    while True:
        try:
            target_date_str = input('Masukkan tanggal (YYYY-MM-DD) atau "quit": ').strip()
        except EOFError:
            break

        if target_date_str.lower() == 'quit':
            print("Selesai.")
            break

        try:
            target_date = datetime.strptime(target_date_str, '%Y-%m-%d')
        except ValueError:
            print("Format tanggal tidak valid. Gunakan YYYY-MM-DD")
            continue

        if target_date < df_ts.index[0]:
            print(f"Tanggal terlalu awal. Data tersedia dari {df_ts.index[0].strftime('%Y-%m-%d')}")
            continue

        predicted_price, is_actual = predict_specific_date(model, df_ts, feature_columns, target_date)
        if predicted_price is not None:
            display_result(target_date, predicted_price, is_actual)
        else:
            print("Tidak dapat membuat prediksi untuk tanggal tersebut.")

if __name__ == "__main__":
    main()