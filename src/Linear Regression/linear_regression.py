import pickle
import numpy as np
import matplotlib.pyplot as plt


class linear_regression():
    def __init__(self, penalty=None, lmbda=0.01, l1_ratio=0.5, method='gradient_descent', batch_size=None):
        """
        Parameters:
        - penalty: None, 'l2' (Ridge), 'l1' (Lasso), atau 'elasticnet' (Elastic Net)
        - lmbda: kekuatan regularisasi / alpha (float)
        - l1_ratio: rasio campuran L1 pada Elastic Net (0 <= l1_ratio <= 1)
                    l1_ratio = 1 -> L1 (Lasso), l1_ratio = 0 -> L2 (Ridge)
        - method: 'gradient_descent' atau 'normal_equation'
        - batch_size: None (Batch GD) atau int (Mini-Batch GD)
        """
        self.penalty = penalty.lower() if isinstance(penalty, str) else penalty
        self.lmbda = lmbda
        self.l1_ratio = l1_ratio
        self.method = method
        self.batch_size = batch_size

    def _elastic_net_penalty(self, weights: np.array) -> tuple:
        
        w_no_bias = weights.copy()
        w_no_bias[0] = 0.0

        if self.penalty == 'l2':
            penalty_loss = self.lmbda * np.sum(w_no_bias ** 2)
            penalty_grad = 2 * self.lmbda * w_no_bias
        elif self.penalty == 'l1':
            penalty_loss = self.lmbda * np.sum(np.abs(w_no_bias))
            penalty_grad = self.lmbda * np.sign(w_no_bias)
        elif self.penalty in ('elasticnet', 'elastic_net'):
            l1_term = self.l1_ratio * np.sum(np.abs(w_no_bias))
            l2_term = 0.5 * (1.0 - self.l1_ratio) * np.sum(w_no_bias ** 2)
            penalty_loss = self.lmbda * (l1_term + l2_term)
            penalty_grad = self.lmbda * (
                self.l1_ratio * np.sign(w_no_bias) + (1.0 - self.l1_ratio) * w_no_bias
            )
        else:
            penalty_loss = 0.0
            penalty_grad = np.zeros_like(weights)

        return penalty_loss, penalty_grad

    def gradient_descend(self, features: np.array, target: np.array, weights: np.array, max_iter=10000, learning_rate=0.001, tol=1e-5):
        n = features.shape[0]
        self.loss_history = []
        rng = np.random.default_rng(42)

        for step in range(max_iter):
            if self.batch_size is not None and self.batch_size < n:
                indices = rng.choice(n, size=self.batch_size, replace=False)
                X_batch = features[indices]
                y_batch = target[indices]
                n_batch = self.batch_size
            else:
                X_batch = features
                y_batch = target
                n_batch = n

            predicted_values = X_batch @ weights
            error = predicted_values - y_batch

            # Hitung MSE loss
            mse_loss = np.mean(error ** 2)
            self.loss_history.append(mse_loss)

            # Hitung gradien MSE + gradien penalti (L1 / L2 / Elastic Net)
            gradient = (2 / n_batch) * (X_batch.T @ error)
            _, penalty_grad = self._elastic_net_penalty(weights)
            gradient += penalty_grad

            if np.linalg.norm(gradient) < tol:
                break

            step_size = gradient * learning_rate
            weights = weights - step_size

        return weights

    def normal_equation(self, features: np.array, target: np.array):
        d = features.shape[1]
        if self.penalty == 'l2':
            # (X^T X + n * lambda * I)^(-1) X^T y, dengan I[0,0] = 0 agar bias tidak diregularisasi
            I = np.eye(d)
            I[0, 0] = 0.0
            n = features.shape[0]
            return np.linalg.pinv(features.T @ features + n * self.lmbda * I) @ (features.T @ target)
        else:
            return np.linalg.pinv(features.T @ features) @ (features.T @ target)

    def fit(self, features: np.array, target: np.array, max_iter=10000, learning_rate=0.001, tol=1e-5):
        self.features = np.column_stack([np.ones(features.shape[0]), features])
        self.target = target

        # Jika method adalah 'normal_equation' tapi penalty mengandung L1 ('l1' atau 'elasticnet'),
        # otomatis beralih ke Gradient Descent karena L1 tidak punya solusi closed-form.
        use_normal_eq = (
            self.method == 'normal_equation'
            and self.penalty not in ('l1', 'elasticnet', 'elastic_net')
        )

        if self.method == 'normal_equation' and not use_normal_eq:
            print(f"[Info] Penalty '{self.penalty}' tidak memiliki solusi closed-form (Normal Equation). "
                  f"Otomatis beralih ke Gradient Descent.")

        if use_normal_eq:
            self.weights = self.normal_equation(self.features, self.target)
            pred = self.features @ self.weights
            self.loss_history = [np.mean((pred - self.target) ** 2)]
        else:
            rng = np.random.default_rng(42)
            shape = (self.features.shape[1],)
            self.weights = rng.random(shape)
            self.weights = self.gradient_descend(
                self.features, self.target, self.weights,
                max_iter=max_iter, learning_rate=learning_rate, tol=tol
            )

    def predict(self, features):
        features_with_bias = np.column_stack([np.ones(features.shape[0]), features])
        return features_with_bias @ self.weights

    def plot_loss(self, title='Loss Curve per Iterasi'):
        """Plot loss curve over iterations."""
        if not hasattr(self, 'loss_history') or len(self.loss_history) == 0:
            print("Model belum di-fit!")
            return
        plt.figure(figsize=(8, 5))
        plt.plot(self.loss_history, label='Loss (MSE)', color='blue')
        plt.title(title)
        plt.xlabel('Iterasi / Step')
        plt.ylabel('Mean Squared Error')
        plt.grid(True)
        plt.legend()
        plt.show()

    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model berhasil disimpan ke {filepath}")

    @classmethod
    def load(cls, filepath: str):
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"Model berhasil dimuat dari {filepath}")
        return model
