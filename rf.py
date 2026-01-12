import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
warnings.filterwarnings('ignore')

# ============================================
# FUNGSI MAPE
# ============================================
def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ============================================
# KONFIGURASI CLEANING
# ============================================
cleaning_steps = {
    'qc_awal': 'QC awal - tandai nilai tidak masuk akal sebagai NaN',
    'missing_data': 'Isi nilai kosong dengan interpolasi/KNN imputer',
    'outliers': 'Deteksi dan handle outliers dengan winsorization',
    'quality_control': 'Validasi dan koreksi data yang tidak konsisten'
}

# ============================================
# 1. LOAD DATA
# ============================================
df = pd.read_csv('final.csv')

print("=" * 60)
print("INFORMASI DATA AWAL")
print("=" * 60)
print(f"Jumlah baris: {len(df)}")
print(f"Jumlah kolom: {len(df.columns)}")
print(f"\nKolom data:\n{df.columns.tolist()}")
print(f"\nSample data:\n{df.head()}")
print(f"\nStatistik deskriptif:\n{df.describe()}")

# ============================================
# 2. DATA CLEANING
# ============================================
print("\n" + "=" * 60)
print("PROSES DATA CLEANING")
print("=" * 60)

# Konversi kolom date
df['date'] = pd.to_datetime(df['date'], format='%m/%d/%Y', errors='coerce')

# Backup data original
df_original = df.copy()

# Step 0: QC AWAL - Tandai nilai tidak masuk akal sebagai NaN SEBELUM imputasi
print(f"\n0. {cleaning_steps['qc_awal']}")
print(f"   - Mendeteksi dan menandai nilai tidak masuk akal sebagai NaN")

# Kolom yang HARUS positif (konsentrasi polutan tidak boleh negatif)
must_positive_cols = ['pm25', 'CO', 'NO2_tropo', 'O3', 'SO2']

qc_stats = []
for col in must_positive_cols:
    if col in df.columns:
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            df.loc[df[col] < 0, col] = np.nan  # Tandai sebagai NaN, bukan 0
            qc_stats.append({'column': col, 'invalid_values': negative_count})
            print(f"   - {col}: {negative_count} nilai negatif → dijadikan NaN")

# Validasi rentang ekstrem yang tidak realistis (di luar batas fisik)
extreme_validations = {
    'pm25': (0, 1000),      # PM2.5 ekstrem tinggi di atas 1000 μg/m³ sangat tidak realistis
    'T2m_C': (-90, 70),     # Suhu di luar rentang ini tidak realistis untuk pengukuran permukaan
    'WindSpeed': (0, 100),  # Kecepatan angin > 100 m/s sangat tidak realistis
}

for col, (min_val, max_val) in extreme_validations.items():
    if col in df.columns:
        out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
        if out_of_range > 0:
            df.loc[(df[col] < min_val) | (df[col] > max_val), col] = np.nan
            print(f"   - {col}: {out_of_range} nilai ekstrem di luar [{min_val}, {max_val}] → dijadikan NaN")

if not qc_stats:
    print(f"   ✓ Tidak ada nilai tidak masuk akal yang ditemukan")

print(f"   - Total missing setelah QC awal: {df.isnull().sum().sum()}")

# Step 1: Handle missing data dengan IMPUTATION
print(f"\n1. {cleaning_steps['missing_data']}")
print(f"   - Baris awal: {len(df)}")
print(f"   - Missing values per kolom:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# Pisahkan kolom numerik dan non-numerik
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Handle missing values dengan strategi berbeda
df_cleaned = df.copy()

# Untuk missing values yang sedikit (<5%), gunakan forward fill
for col in numeric_cols:
    missing_pct = df_cleaned[col].isnull().sum() / len(df_cleaned) * 100
    if 0 < missing_pct < 5:
        df_cleaned[col] = df_cleaned[col].fillna(method='ffill').fillna(method='bfill')
        print(f"   - {col}: {missing_pct:.2f}% missing → filled dengan forward/backward fill")

# Untuk missing values yang banyak (>=5%), gunakan KNN Imputer
high_missing_cols = [col for col in numeric_cols
                     if df_cleaned[col].isnull().sum() / len(df_cleaned) * 100 >= 5]

if high_missing_cols:
    print(f"   - Kolom dengan missing tinggi: {high_missing_cols}")
    print(f"   - Menggunakan KNN Imputer untuk imputation...")

    imputer = KNNImputer(n_neighbors=5, weights='distance')
    df_cleaned[numeric_cols] = imputer.fit_transform(df_cleaned[numeric_cols])
    print(f"   ✓ Imputation selesai")

print(f"   - Baris setelah imputation: {len(df_cleaned)}")
print(f"   - Missing values tersisa: {df_cleaned[numeric_cols].isnull().sum().sum()}")

# Step 2: Handle outliers dengan WINSORIZATION
print(f"\n2. {cleaning_steps['outliers']}")
print(f"   - Menggunakan Winsorization (cap extreme values)")

outlier_stats = []
for col in numeric_cols:
    Q1 = df_cleaned[col].quantile(0.25)
    Q3 = df_cleaned[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers_lower = (df_cleaned[col] < lower_bound).sum()
    outliers_upper = (df_cleaned[col] > upper_bound).sum()
    total_outliers = outliers_lower + outliers_upper

    if total_outliers > 0:
        df_cleaned[col] = df_cleaned[col].clip(lower=lower_bound, upper=upper_bound)
        outlier_stats.append({
            'column': col,
            'outliers': total_outliers,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        })
        print(f"   - {col}: {total_outliers} outliers di-cap (winsorized)")

print(f"   - Baris tetap: {len(df_cleaned)} (TIDAK ADA yang dihapus)")

# Step 3: Quality control AKHIR (setelah imputasi dan winsorization)
print(f"\n3. {cleaning_steps['quality_control']}")

# Validasi final - pastikan tidak ada nilai yang melanggar constraint dasar
# Untuk kolom polutan, pastikan >= 0 (seharusnya sudah aman dari QC awal + imputasi)
for col in must_positive_cols:
    if col in df_cleaned.columns:
        negative_count = (df_cleaned[col] < 0).sum()
        if negative_count > 0:
            df_cleaned.loc[df_cleaned[col] < 0, col] = 0
            print(f"   - {col}: {negative_count} nilai negatif tersisa (post-imputation) → dikoreksi ke 0")
        else:
            print(f"   ✓ {col}: Tidak ada nilai negatif")

# Validasi rentang operasional (lebih ketat dari QC awal)
print(f"   - Validasi rentang operasional (clipping outlier ekstrem):")
operational_validations = {
    'pm25': (0, 500),       # Batas operasional AQI
    'T2m_C': (-50, 60),     # Rentang suhu yang lebih wajar untuk analisis
    'WindSpeed': (0, 50),   # Kecepatan angin operasional
}

for col, (min_val, max_val) in operational_validations.items():
    if col in df_cleaned.columns:
        out_of_range = ((df_cleaned[col] < min_val) | (df_cleaned[col] > max_val)).sum()
        if out_of_range > 0:
            df_cleaned[col] = df_cleaned[col].clip(lower=min_val, upper=max_val)
            print(f"   - {col}: {out_of_range} nilai di luar rentang operasional [{min_val}, {max_val}] → di-clip")
        else:
            print(f"   ✓ {col}: Semua nilai dalam rentang operasional")

print(f"   - Baris akhir: {len(df_cleaned)}")

# ============================================
# 3. PREPARE DATA (TANPA FEATURE ENGINEERING)
# ============================================
print("\n" + "=" * 60)
print("PERSIAPAN DATA UNTUK MODEL")
print("=" * 60)

# Simpan kolom date sebelum di-drop untuk digunakan nanti
date_column = df_cleaned['date'].copy()

# Drop kolom date saja, tidak ada feature engineering
df_model = df_cleaned.drop(['date'], axis=1)

print(f"✓ TIDAK ADA Feature Engineering - Menggunakan fitur asli dari CSV")
print(f"Total fitur: {len(df_model.columns)}")

target_col = 'pm25'
feature_cols = [col for col in df_model.columns if col != target_col]

X = df_model[feature_cols]
y = df_model[target_col]

print(f"\nTarget: {target_col}")
print(f"Features: {len(feature_cols)}")
print(f"Fitur yang digunakan: {feature_cols}")
print(f"Total samples: {len(X)}")

# Split data
min_samples = 50
if len(X) < min_samples:
    print(f"\n⚠ WARNING: Data terlalu sedikit ({len(X)} samples)")
    test_size = 0.15
else:
    test_size = 0.2

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, shuffle=True
)

# Simpan date untuk test set
date_test = date_column.loc[X_test.index]

print(f"\nData split:")
print(f"  - Training: {len(X_train)} samples ({(1-test_size)*100:.0f}%)")
print(f"  - Testing: {len(X_test)} samples ({test_size*100:.0f}%)")

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

# ============================================
# 4. RANDOM FOREST MODEL (OPTIMIZED)
# ============================================
print("\n" + "=" * 60)
print("TRAINING RANDOM FOREST MODEL (OPTIMIZED)")
print("=" * 60)

print("Mencari hyperparameter terbaik...")

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'min_samples_split': [10, 15],
    'min_samples_leaf': [4, 6],
    'max_features': ['sqrt', 'log2']
}

rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    rf_base,
    param_grid,
    cv=min(5, len(X_train)//10),
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\n✓ Best parameters: {grid_search.best_params_}")
print(f"✓ Best CV R² score: {grid_search.best_score_:.4f}")

# Buat tabel perbandingan hasil GridSearchCV
print("\n" + "=" * 60)
print("TABEL PERBANDINGAN HASIL GRIDSEARCHCV")
print("=" * 60)

cv_results = pd.DataFrame(grid_search.cv_results_)
results_table = cv_results[[
    'param_n_estimators',
    'param_max_depth',
    'param_max_features',
    'param_min_samples_split',
    'param_min_samples_leaf',
    'mean_test_score',
    'std_test_score',
    'rank_test_score'
]].copy()

# Rename kolom untuk lebih jelas
results_table.columns = [
    'n_estimators',
    'max_depth',
    'max_features',
    'min_samples_split',
    'min_samples_leaf',
    'Mean CV R²',
    'Std CV R²',
    'Rank'
]

# Sort berdasarkan rank (terbaik di atas)
results_table = results_table.sort_values('Rank')

print(f"\nTotal kombinasi yang diuji: {len(results_table)}")
print(f"\nTop 10 Kombinasi Hyperparameter:\n")
print(results_table.head(10).to_string(index=False))

print(f"\n\nBottom 5 Kombinasi Hyperparameter:\n")
print(results_table.tail(5).to_string(index=False))

# Simpan tabel lengkap ke CSV
results_table.to_csv('gridsearch_results.csv', index=False)
print(f"\n✓ Tabel lengkap disimpan ke: gridsearch_results.csv")

rf_model = grid_search.best_estimator_

y_pred_train = rf_model.predict(X_train_scaled)
y_pred_test = rf_model.predict(X_test_scaled)

# ============================================
# 5. EVALUASI MODEL (DENGAN MAPE)
# ============================================
print("\n" + "=" * 60)
print("HASIL EVALUASI MODEL")
print("=" * 60)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
train_mae = mean_absolute_error(y_train, y_pred_train)
test_mae = mean_absolute_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

# MAPE Calculation
train_mape = mean_absolute_percentage_error(y_train, y_pred_train)
test_mape = mean_absolute_percentage_error(y_test, y_pred_test)

# Accuracy based on MAPE
train_accuracy = 100 - train_mape
test_accuracy = 100 - test_mape

print(f"\nTraining Set:")
print(f"  - RMSE: {train_rmse:.4f}")
print(f"  - MAE:  {train_mae:.4f}")
print(f"  - R²:   {train_r2:.4f}")
print(f"  - MAPE: {train_mape:.2f}%")
print(f"  - Accuracy: {train_accuracy:.2f}%")

print(f"\nTesting Set:")
print(f"  - RMSE: {test_rmse:.4f}")
print(f"  - MAE:  {test_mae:.4f}")
print(f"  - R²:   {test_r2:.4f}")
print(f"  - MAPE: {test_mape:.2f}%")
print(f"  - Accuracy: {test_accuracy:.2f}%")

# Overfitting check
print(f"\nOverfitting Check:")
diff_r2 = train_r2 - test_r2
if diff_r2 < 0.1:
    print(f"  ✓ Model generalisasi baik (diff R²: {diff_r2:.4f})")
elif diff_r2 < 0.2:
    print(f"  ⚠ Model sedikit overfit (diff R²: {diff_r2:.4f})")
else:
    print(f"  ✗ Model overfit (diff R²: {diff_r2:.4f})")

# Cross-validation
if len(X_train) >= 10:
    cv_folds = min(5, len(X_train)//10)
    cv_scores = cross_val_score(rf_model, X_train_scaled, y_train,
                                cv=cv_folds, scoring='r2', n_jobs=-1)
    print(f"\nCross-Validation ({cv_folds}-fold):")
    print(f"  - R² scores: {cv_scores}")
    print(f"  - Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# ============================================
# 5.5. TABEL HASIL PREDIKSI VS AKTUAL
# ============================================
print("\n" + "=" * 60)
print("TABEL HASIL PREDIKSI VS AKTUAL (10 DATA PERTAMA)")
print("=" * 60)

# Buat DataFrame untuk hasil prediksi
pred_df = pd.DataFrame({
    'Tanggal': date_test.values,
    'PM2.5 Aktual': y_test.values,
    'PM2.5 Prediksi': y_pred_test,
})
pred_df['Error (Aktual - Prediksi)'] = pred_df['PM2.5 Aktual'] - pred_df['PM2.5 Prediksi']

# Reset index dan tambahkan nomor urut
pred_df.reset_index(drop=True, inplace=True)
pred_df.index = pred_df.index + 1  # Mulai dari 1
pred_df.index.name = 'No'

# Format tanggal ke yyyy-mm-dd
pred_df['Tanggal'] = pd.to_datetime(pred_df['Tanggal']).dt.strftime('%Y-%m-%d')

# Tampilkan 10 data pertama
print("\n" + pred_df.head(10).to_string())

# Simpan ke CSV
pred_df.to_csv('prediksi_pm25_testing.csv', index=True)
print(f"\n✓ Tabel lengkap ({len(pred_df)} data) disimpan ke: prediksi_pm25_testing.csv")

# Statistik error
print(f"\n📊 Statistik Error:")
print(f"  - Mean Error: {pred_df['Error (Aktual - Prediksi)'].mean():.4f}")
print(f"  - Std Error: {pred_df['Error (Aktual - Prediksi)'].std():.4f}")
print(f"  - Min Error: {pred_df['Error (Aktual - Prediksi)'].min():.4f}")
print(f"  - Max Error: {pred_df['Error (Aktual - Prediksi)'].max():.4f}")

# ============================================
# 6. FEATURE IMPORTANCE
# ============================================
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance)

# ============================================
# 7. VISUALISASI
# ============================================
print("\n" + "=" * 60)
print("MEMBUAT VISUALISASI")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Feature Importance
top_n = min(10, len(feature_importance))
axes[0, 0].barh(range(top_n), feature_importance['importance'][:top_n])
axes[0, 0].set_yticks(range(top_n))
axes[0, 0].set_yticklabels(feature_importance['feature'][:top_n])
axes[0, 0].set_xlabel('Importance')
axes[0, 0].set_title(f'Top {top_n} Feature Importance')
axes[0, 0].invert_yaxis()

# Plot 2: Actual vs Predicted
axes[0, 1].scatter(y_test, y_pred_test, alpha=0.6, edgecolors='k', s=50)
axes[0, 1].plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0, 1].set_xlabel('Actual PM2.5')
axes[0, 1].set_ylabel('Predicted PM2.5')
axes[0, 1].set_title(f'Actual vs Predicted\n(R² = {test_r2:.4f}, MAPE = {test_mape:.2f}%)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Residuals
residuals = y_test - y_pred_test
axes[1, 0].scatter(y_pred_test, residuals, alpha=0.6, edgecolors='k', s=50)
axes[1, 0].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1, 0].set_xlabel('Predicted PM2.5')
axes[1, 0].set_ylabel('Residuals')
axes[1, 0].set_title('Residual Plot')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Residuals Distribution
axes[1, 1].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
axes[1, 1].set_xlabel('Residuals')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Residuals Distribution')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_evaluation_complete.png', dpi=300, bbox_inches='tight')
print("✓ Visualisasi disimpan: model_evaluation_complete.png")

# ============================================
# 8. SUMMARY
# ============================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"\n📊 Data Processing:")
print(f"  - Data awal: {len(df_original)} rows")
print(f"  - Data akhir: {len(df_cleaned)} rows")
print(f"  - Data retention: {(len(df_cleaned)/len(df_original)*100):.1f}%")
print(f"  - Strategy: QC Awal → Imputation → Winsorization → QC Akhir")
print(f"  - Feature Engineering: TIDAK DIGUNAKAN (hanya fitur asli CSV)")

print(f"\n🎯 Model Performance:")
print(f"  - Test R²: {test_r2:.4f}")
print(f"  - Test RMSE: {test_rmse:.4f}")
print(f"  - Test MAE: {test_mae:.4f}")
print(f"  - Test MAPE: {test_mape:.2f}%")
print(f"  - Test Accuracy: {test_accuracy:.2f}%")

print(f"\n⚙ Best Hyperparameters:")
for param, value in grid_search.best_params_.items():
    print(f"  - {param}: {value}")

print(f"\n🔍 Interpretasi MAPE:")
if test_mape < 10:
    print(f"  ✓ Excellent prediction accuracy (MAPE < 10%)")
elif test_mape < 20:
    print(f"  ✓ Good prediction accuracy (MAPE 10-20%)")
elif test_mape < 30:
    print(f"  ⚠ Acceptable prediction accuracy (MAPE 20-30%)")
else:
    print(f"  ✗ Poor prediction accuracy (MAPE > 30%)")

print("\n✅ SELESAI! Model dengan QC ideal dan metrik MAPE.")

# ============================================
# 9. SIMPAN MODEL
# ============================================
print("\n" + "=" * 60)
print("MENYIMPAN MODEL")
print("=" * 60)

# Kumpulkan semua komponen penting ke dalam satu 'bundle'
model_bundle = {
    'model': rf_model,  # Model Random Forest terbaik (grid_search.best_estimator_)
    'scaler': scaler,   # Scaler yang sudah di-fit
    'feature_cols': feature_cols # Daftar nama fitur (penting untuk urutan)
}

# Tentukan nama file
model_filename = 'rf_pm25_model_bundle.joblib'

# Simpan bundle ke file
try:
    joblib.dump(model_bundle, model_filename)
    print(f"✓ Model, scaler, dan daftar fitur berhasil disimpan ke: {model_filename}")
except Exception as e:
    print(f"✗ Gagal menyimpan model: {e}")