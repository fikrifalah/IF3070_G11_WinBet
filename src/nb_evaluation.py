# perbandingan Naive Bayes from scratch dengan yang pakai scikit-learn
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import OrdinalEncoder
from src.naive_bayes import NaiveBayes
from src.nb_preprocessing import NBPreprocessor

def make_preprocessor(config):
    return NBPreprocessor(
        mode=config["mode"], log_numeric=config["log_numeric"],
        n_bins=config.get("n_bins") or 10, max_corr=config.get("max_corr"),
        keep=config.get("keep"),
    )

def fit_scratch(train_frame, y_train, config):
    prep = make_preprocessor(config).fit(train_frame)
    model = NaiveBayes(alpha=config["alpha"], categorical=prep.categorical_index())
    model.fit(prep.transform(train_frame), y_train)
    return prep, model

class SklearnNB:
    def __init__(self, alpha, categorical):
        self.alpha = alpha
        self.categorical = categorical

    def _split(self, X):
        X = X.astype(float)
        numeric = [j for j in range(X.shape[1]) if j not in self.categorical]
        return X[:, numeric], X[:, self.categorical]

    def fit(self, X, y):
        numeric, category = self._split(X)
        self.gaussian = None
        if numeric.shape[1]:
            self.num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            self.gaussian = GaussianNB().fit(self.num_imputer.fit_transform(numeric), y)

        self.cat_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        codes = self.encoder.fit_transform(self.cat_imputer.fit_transform(category))
        self.levels = np.array([len(c) for c in self.encoder.categories_])
        self.categorical_nb = CategoricalNB(alpha=self.alpha, min_categories=self.levels + 1)
        self.categorical_nb.fit(codes, y)
        self.classes_ = self.categorical_nb.classes_
        return self

    def predict_proba(self, X):
        numeric, category = self._split(X)
        codes = self.encoder.transform(self.cat_imputer.transform(category))
        codes = np.where(codes < 0, self.levels, codes)
        jll = self.categorical_nb.predict_joint_log_proba(codes)
        if self.gaussian is not None:
            jll += self.gaussian.predict_joint_log_proba(self.num_imputer.transform(numeric))
            jll -= self.categorical_nb.class_log_prior_
        jll -= jll.max(axis=1, keepdims=True)
        prob = np.exp(jll)
        return prob / prob.sum(axis=1, keepdims=True)


def evaluate(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, prob),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]),
        "roc_curve": roc_curve(y_true, prob)[:2],
        "prob": prob,
    }


def compare_models(train_frame, y_train, valid_frame, y_valid, config):
    prep, scratch = fit_scratch(train_frame, y_train, config)
    X_train, X_valid = prep.transform(train_frame), prep.transform(valid_frame)
    library = SklearnNB(config["alpha"], prep.categorical_index()).fit(X_train, y_train)
    results = {
        "NB from scratch": evaluate(y_valid, scratch.predict_proba(X_valid)[:, 1]),
        "scikit-learn": evaluate(y_valid, library.predict_proba(X_valid)[:, 1]),
    }
    return results, prep, scratch


def plot_validation(results):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="gray")
    for name, result in results.items():
        fpr, tpr = result["roc_curve"]
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {result['roc_auc']:.4f})")
    axes[0].set(title="Kurva ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(loc="lower right")

    classes = ["Sah (0)", "Phishing (1)"]
    for ax, (name, result) in zip(axes[1:], results.items()):
        matrix = result["confusion_matrix"]
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
                ax.text(j, i, matrix[i, j], ha="center", va="center", color=color)
        ax.set(title=name, xlabel="Prediksi", ylabel="Label asli",
               xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes)
    figure.tight_layout()
    plt.show()
