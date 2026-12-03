# Feature preprocessing from the WinBet notebook ridge_pipeline_tuning_submission.ipynb, code cell 6.
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

def engineer_football_features_v4(df: pd.DataFrame) -> pd.DataFrame:
    """
    Upgraded v4 stateless feature engineering:
    - Semua upgrade v3 (log monetary + drop raw, usia_sq, top-3 degree-2 terms)
    - [NEW] Role Flags: is_gk, is_defender, is_midfielder, is_striker
            (otomatis infer role dari atribut tertinggi jika posisi_utama == 'Unknown')
    - [NEW] Composite Skill Scores: avg_gk_skill, avg_def_skill, avg_mid_skill, avg_att_skill, avg_pace_skill
    - [NEW] Role-Specific Interactions agar Linear Regression bisa mempelajari slope berbeda per peran!
    """
    data = df.copy()
    monetary_cols = ["klausul_pelepasan", "nilai_pasar", "gaji"]

    # 1. Log transforms untuk kolom moneter + rasio
    for col in monetary_cols:
        if col in data.columns:
            data[f"log_{col}"] = np.log1p(np.maximum(data[col], 0.0))

    if {"gaji", "nilai_pasar"}.issubset(data.columns):
        data["wage_to_value_ratio"] = data["gaji"] / (data["nilai_pasar"] + 1.0)
    if {"log_klausul_pelepasan", "log_nilai_pasar"}.issubset(data.columns):
        data["log_clause_premium"] = (
            data["log_klausul_pelepasan"] - data["log_nilai_pasar"]
        )

    # Drop raw monetary columns setelah log1p & rasio dihitung
    data = data.drop(columns=[c for c in monetary_cols if c in data.columns])

    # 2. Non-linear age curve (inverted-U peak)
    for age_col in ["usia", "umur"]:
        if age_col in data.columns:
            data[f"{age_col}_sq"] = data[age_col] ** 2

    # 3. Composite Skill Scores per Kelompok Atribut
    gk_cols = [c for c in data.columns if c.startswith("kiper_")]
    def_cols = [c for c in ["tekel_berdiri", "tekel_meluncur", "intersepsi", "kesadaran_menjaga", "akurasi_sundulan", "kekuatan"] if c in data.columns]
    mid_cols = [c for c in ["umpan_pendek", "umpan_panjang", "visi", "kontrol_bola", "stamina", "skill_dribel"] if c in data.columns]
    att_cols = [c for c in ["penyelesaian", "posisi_mental", "kekuatan_tembakan", "tendangan_voli", "penalti", "skill_dribel"] if c in data.columns]
    pace_cols = [c for c in ["akselerasi", "kecepatan_sprint", "kelincahan"] if c in data.columns]
    ball_cols = [c for c in ["skill_dribel", "kontrol_bola"] if c in data.columns]

    data["avg_gk_skill"] = data[gk_cols].mean(axis=1) if gk_cols else 0.0
    data["avg_def_skill"] = data[def_cols].mean(axis=1) if def_cols else 0.0
    data["avg_mid_skill"] = data[mid_cols].mean(axis=1) if mid_cols else 0.0
    data["avg_att_skill"] = data[att_cols].mean(axis=1) if att_cols else 0.0
    data["avg_pace_skill"] = data[pace_cols].mean(axis=1) if pace_cols else 0.0
    data["avg_ball_control"] = data[ball_cols].mean(axis=1) if ball_cols else 0.0

    # 4. [NEW] Role Flags: is_gk, is_defender, is_midfielder, is_striker
    pos = data["posisi_utama"].astype(str) if "posisi_utama" in data.columns else pd.Series("Unknown", index=data.index)
    is_unknown = (pos == "Unknown")

    is_gk = (pos == "Kiper") | (is_unknown & (data["avg_gk_skill"] > 45.0))
    is_def = pos.str.startswith("Bek")
    is_mid = pos.str.startswith("Gelandang")
    is_att = pos.str.startswith("Penyerang")

    # Infer role untuk baris dengan posisi_utama == 'Unknown' & bukan kiper
    unk_outfield = is_unknown & (~is_gk)
    if unk_outfield.any():
        scores = np.vstack([
            data.loc[unk_outfield, "avg_def_skill"].values,
            data.loc[unk_outfield, "avg_mid_skill"].values,
            data.loc[unk_outfield, "avg_att_skill"].values,
        ])
        best_role = np.argmax(scores, axis=0)
        unk_idx = data.index[unk_outfield]
        is_def.loc[unk_idx] = (best_role == 0)
        is_mid.loc[unk_idx] = (best_role == 1)
        is_att.loc[unk_idx] = (best_role == 2)

    data["is_gk"] = is_gk.astype(np.float64)
    data["is_defender"] = is_def.astype(np.float64)
    data["is_midfielder"] = is_mid.astype(np.float64)
    data["is_striker"] = is_att.astype(np.float64)

    # 5. [NEW] Role-Specific Interactions
    data["gk_interaction"] = data["is_gk"] * data["avg_gk_skill"]
    data["def_interaction"] = data["is_defender"] * data["avg_def_skill"]
    data["mid_interaction"] = data["is_midfielder"] * data["avg_mid_skill"]
    data["att_interaction"] = data["is_striker"] * data["avg_att_skill"]

    # Skor gabungan: seberapa bagus pemain pada skill utama posisinya
    data["role_primary_skill"] = (
        data["gk_interaction"]
        + data["def_interaction"]
        + data["mid_interaction"]
        + data["att_interaction"]
    )

    # Interaksi lintas atribut penting per peran
    data["outfield_ball_interaction"] = (1.0 - data["is_gk"]) * data["avg_ball_control"]
    data["def_pace_interaction"] = data["is_defender"] * data["avg_pace_skill"]
    data["mid_def_interaction"] = data["is_midfielder"] * data["avg_def_skill"]
    data["mid_att_interaction"] = data["is_midfielder"] * data["avg_att_skill"]
    data["att_pace_interaction"] = data["is_striker"] * data["avg_pace_skill"]

    if "reaksi" in data.columns:
        data["gk_reaksi_inter"] = data["is_gk"] * data["reaksi"]
        data["def_reaksi_inter"] = data["is_defender"] * data["reaksi"]
        data["mid_reaksi_inter"] = data["is_midfielder"] * data["reaksi"]
        data["att_reaksi_inter"] = data["is_striker"] * data["reaksi"]

    # 5B. [NEW v5] Role x Mental Attribute Interactions (agresivitas, posisi_mental, visi, ketenangan, intersepsi)
    mental_cols = [c for c in ["reaksi", "ketenangan", "visi", "posisi_mental", "intersepsi", "agresivitas"] if c in data.columns]
    att_mental_cols = [c for c in ["posisi_mental", "ketenangan", "agresivitas", "visi"] if c in data.columns]
    def_mental_cols = [c for c in ["intersepsi", "agresivitas", "ketenangan", "reaksi"] if c in data.columns]

    data["avg_mental_skill"] = data[mental_cols].mean(axis=1) if mental_cols else 0.0
    data["avg_att_mental"] = data[att_mental_cols].mean(axis=1) if att_mental_cols else 0.0
    data["avg_def_mental"] = data[def_mental_cols].mean(axis=1) if def_mental_cols else 0.0

    # Interaksi Role x Mental spesifik
    if "agresivitas" in data.columns:
        data["att_agresivitas_inter"] = data["is_striker"] * data["agresivitas"]
        data["def_agresivitas_inter"] = data["is_defender"] * data["agresivitas"]
        data["mid_agresivitas_inter"] = data["is_midfielder"] * data["agresivitas"]
        data["att_skill_x_agresivitas"] = data["avg_att_skill"] * data["agresivitas"]
        data["def_skill_x_agresivitas"] = data["avg_def_skill"] * data["agresivitas"]
    if "posisi_mental" in data.columns:
        data["att_posisi_mental_inter"] = data["is_striker"] * data["posisi_mental"]
        data["mid_posisi_mental_inter"] = data["is_midfielder"] * data["posisi_mental"]
        data["att_skill_x_posisi_mental"] = data["avg_att_skill"] * data["posisi_mental"]
    if "visi" in data.columns:
        data["mid_visi_inter"] = data["is_midfielder"] * data["visi"]
        data["att_visi_inter"] = data["is_striker"] * data["visi"]
        data["gk_visi_inter"] = data["is_gk"] * data["visi"]
        data["mid_skill_x_visi"] = data["avg_mid_skill"] * data["visi"]
    if "intersepsi" in data.columns:
        data["def_intersepsi_inter"] = data["is_defender"] * data["intersepsi"]
        data["mid_intersepsi_inter"] = data["is_midfielder"] * data["intersepsi"]
        data["def_skill_x_intersepsi"] = data["avg_def_skill"] * data["intersepsi"]
    if "ketenangan" in data.columns:
        data["att_ketenangan_inter"] = data["is_striker"] * data["ketenangan"]
        data["mid_ketenangan_inter"] = data["is_midfielder"] * data["ketenangan"]
        data["def_ketenangan_inter"] = data["is_defender"] * data["ketenangan"]
        data["gk_ketenangan_inter"] = data["is_gk"] * data["ketenangan"]

    data["att_mental_inter"] = data["is_striker"] * data["avg_att_mental"]
    data["def_mental_inter"] = data["is_defender"] * data["avg_def_mental"]
    data["mid_mental_inter"] = data["is_midfielder"] * data["avg_mental_skill"]

    # 5C. [NEW v5] Sub-Role Interactions (CB vs Fullback, CDM vs CAM vs Wide)
    is_cb = (pos == "Bek Tengah").astype(np.float64)
    is_fb = pos.isin(["Bek Kanan", "Bek Kiri"]).astype(np.float64)
    is_cdm = (pos == "Gelandang Bertahan").astype(np.float64)
    is_cam = (pos == "Gelandang Serang").astype(np.float64)
    is_wide = pos.isin(["Gelandang Kiri", "Gelandang Kanan", "Penyerang Sayap Kiri", "Penyerang Sayap Kanan"]).astype(np.float64)

    if {"akurasi_sundulan", "kekuatan", "tekel_berdiri"}.issubset(data.columns):
        data["cb_core_inter"] = is_cb * data[["akurasi_sundulan", "kekuatan", "tekel_berdiri"]].mean(axis=1)
    if {"umpan_silang", "kecepatan_sprint", "stamina"}.issubset(data.columns):
        data["fb_core_inter"] = is_fb * data[["umpan_silang", "kecepatan_sprint", "stamina"]].mean(axis=1)
    if {"intersepsi", "tekel_berdiri", "agresivitas"}.issubset(data.columns):
        data["cdm_core_inter"] = is_cdm * data[["intersepsi", "tekel_berdiri", "agresivitas"]].mean(axis=1)
    if {"visi", "penyelesaian", "skill_dribel"}.issubset(data.columns):
        data["cam_core_inter"] = is_cam * data[["visi", "penyelesaian", "skill_dribel"]].mean(axis=1)
    if {"umpan_silang", "akselerasi", "skill_dribel"}.issubset(data.columns):
        data["wide_core_inter"] = is_wide * data[["umpan_silang", "akselerasi", "skill_dribel"]].mean(axis=1)

    # 5D. [NEW] General Relevance & Prestige (potensi, reputasi_internasional, level_liga)
    # Catatan: level_liga lebih kecil = liga lebih tinggi (Tier 1 > Tier 4), jadi di-invers menjadi league_prestige
    if "level_liga" in data.columns:
        data["league_prestige"] = 1.0 / np.maximum(data["level_liga"], 0.5)

    if {"potensi", "reputasi_internasional"}.issubset(data.columns):
        data["potensi_x_reputasi"] = data["potensi"] * data["reputasi_internasional"]

    if {"potensi", "league_prestige"}.issubset(data.columns):
        data["potensi_x_league_prestige"] = data["potensi"] * data["league_prestige"]

    if {"reputasi_internasional", "league_prestige"}.issubset(data.columns):
        data["reputasi_x_league_prestige"] = data["reputasi_internasional"] * data["league_prestige"]

    if {"potensi", "reputasi_internasional", "league_prestige"}.issubset(data.columns):
        data["general_relevance_score"] = (
            (data["potensi"] / 100.0) * data["reputasi_internasional"] * data["league_prestige"]
        )

    if {"potensi", "usia"}.issubset(data.columns):
        data["potensi_x_usia"] = data["potensi"] * data["usia"]

    # 5E. [NEW] Overall Physical Prowess (kelincahan, keseimbangan, lompatan, stamina, kekuatan, pace, tinggi/berat)
    phys_cols = [c for c in ["akselerasi", "kecepatan_sprint", "kelincahan", "keseimbangan", "lompatan", "stamina", "kekuatan"] if c in data.columns]
    agil_cols = [c for c in ["kelincahan", "keseimbangan"] if c in data.columns]
    power_cols = [c for c in ["kekuatan", "lompatan", "stamina"] if c in data.columns]

    phys_feats = {}
    if phys_cols:
        phys_feats["overall_physical_prowess"] = data[phys_cols].mean(axis=1)
    if agil_cols:
        phys_feats["agility_balance_score"] = data[agil_cols].mean(axis=1)
    if power_cols:
        phys_feats["power_endurance_score"] = data[power_cols].mean(axis=1)
    if {"tinggi_cm", "berat_kg"}.issubset(data.columns):
        height_m = np.maximum(data["tinggi_cm"] / 100.0, 1.0)
        phys_feats["bmi"] = data["berat_kg"] / (height_m ** 2)
    if {"tinggi_cm", "lompatan"}.issubset(data.columns):
        phys_feats["aerial_dominance"] = (data["tinggi_cm"] / 100.0) * data["lompatan"]

    # Role x Physical interactions
    if "power_endurance_score" in phys_feats:
        phys_feats["def_physical_inter"] = data["is_defender"] * phys_feats["power_endurance_score"]
    if "overall_physical_prowess" in phys_feats:
        phys_feats["mid_physical_inter"] = data["is_midfielder"] * phys_feats["overall_physical_prowess"]
    if "agility_balance_score" in phys_feats:
        phys_feats["att_agility_inter"] = data["is_striker"] * phys_feats["agility_balance_score"]
    if "aerial_dominance" in phys_feats:
        phys_feats["gk_aerial_inter"] = data["is_gk"] * phys_feats["aerial_dominance"]

    if phys_feats:
        data = pd.concat([data, pd.DataFrame(phys_feats, index=data.index)], axis=1)

    # 6. Degree-2 terms pada top 3 fitur berkorelasi dengan target
    for top_col in ["reaksi", "ketenangan", "potensi"]:
        if top_col in data.columns:
            data[f"{top_col}_sq"] = data[top_col] ** 2

    return data.copy()


class UpgradedFootballPreprocessor:
    def __init__(
        self,
        missing_flag_threshold=0.05,
        ratio_clip_quantile=0.995,
        n_oof_splits=5,
        te_smoothing=10.0,
        random_state=42,
    ):
        self.missing_flag_threshold = missing_flag_threshold
        self.ratio_clip_quantile = ratio_clip_quantile
        self.n_oof_splits = n_oof_splits
        self.te_smoothing = te_smoothing
        self.random_state = random_state

        self.pos_zscore_cols_ = [
            'reaksi', 'ketenangan', 'potensi', 'kontrol_bola', 'skill_dribel',
            'umpan_pendek', 'penyelesaian', 'tekel_berdiri', 'stamina', 'lompatan',
            'avg_gk_skill', 'role_primary_skill'
        ]

        self.numeric_cols_ = []
        self.cat_cols_ = []
        self.medians_ = {}
        self.missing_flag_cols_ = []
        self.ratio_cap_ = None
        self.pos_group_stats_ = {}
        self.pos_global_stats_ = {}
        self.freq_maps_ = {}
        self.te_maps_ = {}
        self.global_target_mean_ = None
        self.ohe_columns_ = []
        self.scale_cols_ = []
        self.means_ = None
        self.stds_ = None
        self.feature_names_ = []

    def _impute_and_engineer_base(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if 'klausul_pelepasan' in df.columns:
            df['is_missing_klausul'] = df['klausul_pelepasan'].isnull().astype(np.float64)
        for col in self.missing_flag_cols_:
            if col != 'klausul_pelepasan':
                df[f'is_missing_{col}'] = df[col].isnull().astype(np.float64)

        for col in self.numeric_cols_:
            df[col] = df[col].fillna(self.medians_[col]).astype(np.float64)

        for col in self.cat_cols_:
            df[col] = df[col].fillna('Unknown').astype(str)

        df = engineer_football_features_v4(df)
        return df

    def _apply_position_zscores(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'posisi_utama' not in df.columns:
            return df
        df = df.copy()
        pos = df['posisi_utama']
        for col in self.pos_zscore_cols_:
            if col not in df.columns:
                continue
            g_mean, g_std = self.pos_global_stats_[col]
            grp_means = pos.map(self.pos_group_stats_[col]['mean']).fillna(g_mean)
            grp_stds = pos.map(self.pos_group_stats_[col]['std']).fillna(g_std).replace(0.0, g_std)
            df[f'{col}_pos_z'] = (df[col] - grp_means) / grp_stds
        return df

    def _fit_target_encoding_map(self, series: pd.Series, y: np.ndarray, global_mean: float) -> dict:
        stats = pd.DataFrame({'cat': series.values, 'y': y}).groupby('cat')['y'].agg(['count', 'mean'])
        smooth = (stats['count'] * stats['mean'] + self.te_smoothing * global_mean) / (
            stats['count'] + self.te_smoothing
        )
        return smooth.to_dict()

    def fit_transform(self, df_train: pd.DataFrame, y_train: np.ndarray) -> np.ndarray:
        df = df_train.drop(columns=[c for c in ['id', 'target'] if c in df_train.columns]).copy()
        y_train = np.asarray(y_train, dtype=np.float64)

        self.numeric_cols_ = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols_ = df.select_dtypes(exclude=[np.number]).columns.tolist()
        self.missing_flag_cols_ = [
            col for col in self.numeric_cols_
            if (df[col].isnull().mean() > self.missing_flag_threshold)
        ]
        self.medians_ = {col: float(df[col].median()) for col in self.numeric_cols_}

        df_proc = self._impute_and_engineer_base(df)

        # Clip wage_to_value_ratio di 99.5th percentile (train only)
        if 'wage_to_value_ratio' in df_proc.columns:
            self.ratio_cap_ = float(np.quantile(df_proc['wage_to_value_ratio'], self.ratio_clip_quantile))
            df_proc['wage_to_value_ratio'] = np.clip(df_proc['wage_to_value_ratio'], 0.0, self.ratio_cap_)

        # Position-relative Z-scores (train only)
        if 'posisi_utama' in df_proc.columns:
            for col in self.pos_zscore_cols_:
                if col not in df_proc.columns:
                    continue
                g_mean = float(df_proc[col].mean())
                g_std = float(df_proc[col].std())
                g_std = g_std if g_std > 0 else 1.0
                self.pos_global_stats_[col] = (g_mean, g_std)

                grp = df_proc.groupby('posisi_utama')[col].agg(['mean', 'std'])
                grp['std'] = grp['std'].fillna(g_std).replace(0.0, g_std)
                self.pos_group_stats_[col] = {
                    'mean': grp['mean'].to_dict(),
                    'std': grp['std'].to_dict(),
                }
            df_proc = self._apply_position_zscores(df_proc)

        # OOF Target Encoding + Frequency Encoding (train only)
        self.global_target_mean_ = float(np.mean(y_train))
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state)

        for col in self.cat_cols_:
            freq_map = df_proc[col].value_counts(normalize=True).to_dict()
            self.freq_maps_[col] = freq_map
            df_proc[f'{col}_freq'] = df_proc[col].map(freq_map).fillna(0.0).astype(np.float64)

            self.te_maps_[col] = self._fit_target_encoding_map(df_proc[col], y_train, self.global_target_mean_)

            oof_vals = np.full(len(df_proc), self.global_target_mean_, dtype=np.float64)
            for tr_idx, va_idx in kf.split(df_proc):
                fold_mean = float(np.mean(y_train[tr_idx]))
                fold_map = self._fit_target_encoding_map(df_proc[col].iloc[tr_idx], y_train[tr_idx], fold_mean)
                oof_vals[va_idx] = df_proc[col].iloc[va_idx].map(fold_map).fillna(fold_mean).to_numpy(dtype=np.float64)
            df_proc[f'{col}_oof_te'] = oof_vals

        # One-Hot Encoding (drop_first=True)
        df_encoded = pd.get_dummies(df_proc, columns=self.cat_cols_, drop_first=True, dtype=np.float64)
        self.ohe_columns_ = df_encoded.columns.tolist()

        # Standarisasi hanya fitur numerik kontinyu; semua flag biner (is_gk, is_defender, is_midfielder, is_striker, is_missing_*) & OHE tetap 0/1
        binary_skip = set(
            [c for c in df_encoded.columns if c.startswith('is_missing_')]
            + ['is_gk', 'is_defender', 'is_midfielder', 'is_striker']
        )
        ohe_generated = set(df_encoded.columns) - set(df_proc.columns)
        self.scale_cols_ = [
            c for c in df_encoded.columns
            if c not in binary_skip and c not in ohe_generated
        ]

        self.means_ = df_encoded[self.scale_cols_].mean(axis=0)
        self.stds_ = df_encoded[self.scale_cols_].std(axis=0).replace(0.0, 1.0)
        self.feature_names_ = self.ohe_columns_

        df_encoded[self.scale_cols_] = (df_encoded[self.scale_cols_] - self.means_) / self.stds_
        return df_encoded.to_numpy(dtype=np.float64)

    def transform(self, df_input: pd.DataFrame) -> np.ndarray:
        df = df_input.drop(columns=[c for c in ['id', 'target'] if c in df_input.columns]).copy()
        df_proc = self._impute_and_engineer_base(df)

        if 'wage_to_value_ratio' in df_proc.columns and self.ratio_cap_ is not None:
            df_proc['wage_to_value_ratio'] = np.clip(df_proc['wage_to_value_ratio'], 0.0, self.ratio_cap_)

        df_proc = self._apply_position_zscores(df_proc)

        for col in self.cat_cols_:
            df_proc[f'{col}_freq'] = df_proc[col].map(self.freq_maps_[col]).fillna(0.0).astype(np.float64)
            df_proc[f'{col}_oof_te'] = df_proc[col].map(self.te_maps_[col]).fillna(self.global_target_mean_).astype(np.float64)

        df_encoded = pd.get_dummies(df_proc, columns=self.cat_cols_, drop_first=True, dtype=np.float64)
        df_encoded = df_encoded.reindex(columns=self.ohe_columns_, fill_value=0.0)
        df_encoded[self.scale_cols_] = (df_encoded[self.scale_cols_] - self.means_) / self.stds_
        return df_encoded.to_numpy(dtype=np.float64)


def prepare_train_val_test(df: pd.DataFrame, val_size=0.15, test_size=0.15, random_state=42):
    holdout_size = val_size + test_size
    df_train, df_temp = train_test_split(df, test_size=holdout_size, random_state=random_state)
    rel_test_size = test_size / holdout_size
    df_val, df_test = train_test_split(df_temp, test_size=rel_test_size, random_state=random_state)

    y_train = df_train['target'].to_numpy(dtype=np.float64)
    y_val = df_val['target'].to_numpy(dtype=np.float64)
    y_test = df_test['target'].to_numpy(dtype=np.float64)

    preprocessor = UpgradedFootballPreprocessor(random_state=random_state)
    X_train = preprocessor.fit_transform(df_train, y_train)
    X_val = preprocessor.transform(df_val)
    X_test = preprocessor.transform(df_test)

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor.feature_names_, preprocessor
