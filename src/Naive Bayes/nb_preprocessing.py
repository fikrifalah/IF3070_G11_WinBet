import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS = (
    "alamat_ip", "token_https", "domain_punycode", "port_nonstandar",
    "tld_di_path", "tld_di_subdomain", "subdomain_abnormal", "awalan_akhiran",
    "domain_acak", "layanan_pemendek", "ekstensi_path", "domain_di_merek",
    "merek_di_subdomain", "merek_di_path", "tld_mencurigakan", "laporan_statistik",
    "formulir_login", "favicon_eksternal", "penggunaan_iframe", "jendela_popup",
    "event_onmouseover", "klik_kanan", "judul_kosong", "domain_di_judul",
    "domain_dengan_copyright", "domain_terdaftar_whois", "catatan_dns", "indeks_google",
)
MISSING_SENTINELS = ("durasi_registrasi_domain", "usia_domain", "lalu_lintas_web")


def read_features(frame):
    features = frame.drop(columns=["id", "target"], errors="ignore").copy()
    for column in MISSING_SENTINELS:
        if column in features:
            features[column] = features[column].replace(-1, np.nan)
    return features


class NBPreprocessor:
    # keep: jika diisi, hanya kolom ini yang dipakai (hasil forward selection)
    def __init__(self, mode="gaussian", log_numeric=True, max_levels=10, n_bins=10, max_corr=None,
                 keep=None):
        self.mode = mode
        self.log_numeric = log_numeric
        self.max_levels = max_levels
        self.n_bins = n_bins
        self.max_corr = max_corr
        self.keep = keep

    def fit(self, frame):
        features = read_features(frame)
        self.columns = list(features.columns)

        self.cat_columns = [
            c for c in self.columns
            if c in CATEGORICAL_COLUMNS or features[c].nunique() <= self.max_levels
        ]
        self.num_columns = [c for c in self.columns if c not in self.cat_columns]

        self.log_columns = []
        if self.log_numeric:
            self.log_columns = [c for c in self.num_columns if features[c].min() >= 0]

        self.dropped = []
        if self.keep is not None:
            # kolom hasil forward selection sudah lolos filter korelasi di setiap fold
            self.columns = [c for c in self.columns if c in self.keep]
            self.cat_columns = [c for c in self.cat_columns if c in self.keep]
            self.num_columns = [c for c in self.num_columns if c in self.keep]
        elif self.max_corr is not None:
            corr = pd.DataFrame(self._numeric(features)).corr().abs()
            kept = []
            for c in self.num_columns:
                if any(corr.loc[c, k] > self.max_corr for k in kept):
                    self.dropped.append(c)
                else:
                    kept.append(c)
            self.columns = [c for c in self.columns if c not in self.dropped]
            self.num_columns = kept

        self.edges = {}
        if self.mode == "binning":
            numeric = self._numeric(features)
            quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            for c in self.num_columns:
                self.edges[c] = np.unique(np.nanquantile(numeric[c], quantiles))
        return self

    def _numeric(self, features):
        numeric = {}
        for c in self.num_columns:
            x = features[c].to_numpy(dtype=float)
            if c in self.log_columns:
                x = np.round(np.log1p(np.clip(x, 0, None)), 9)
            numeric[c] = x
        return numeric

    def transform(self, frame):
        features = read_features(frame)[self.columns]
        numeric = self._numeric(features)
        for c in self.num_columns:
            x = numeric[c]
            if self.mode == "binning":
                x = np.where(np.isnan(x), np.nan, np.digitize(x, self.edges[c]))
            features[c] = x
        return features.to_numpy(dtype=object)

    def categorical_index(self):
        if self.mode == "binning":
            return list(range(len(self.columns)))
        return [self.columns.index(c) for c in self.cat_columns]
