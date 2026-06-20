import numpy as np


class Perceptron:
    def fit(self, X, y, epochs=10, lr=1, with_bias=True):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        n_samples, n_features = X.shape

        w = np.zeros(n_features)
        w0 = 0.0
        self.history = []

        for epoch in range(epochs):
            epoch_errors = 0
            for i in range(n_samples):
                output = y[i] * (np.dot(w, X[i]) + w0)
                misclassified = output <= 0
                if misclassified:
                    w = w + lr * y[i] * X[i]
                    if with_bias:
                        w0 = w0 + lr * y[i]
                    epoch_errors += 1
                self.history.append({
                    "epoch":         epoch,
                    "sample":        i,
                    "w":             w.copy(),
                    "w0":            w0,
                    "misclassified": misclassified,
                })
            if epoch_errors == 0:
                break

        self.w = w
        self.w0 = w0
        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        return np.sign(np.dot(X, self.w) + self.w0)


# Toy dataset from the example — linearly separable
X_default = [[-4, 2], [-2, 1], [-1, -1], [2, 2], [1, -2]]
y_default  = [1, 1, -1, -1, -1]


if __name__ == "__main__":
    model = Perceptron().fit(X_default, y_default)

    print(f"Final weights : w = {model.w}, w0 = {model.w0}")
    print(f"Training steps: {len(model.history)}")
    total_errors = sum(1 for s in model.history if s["misclassified"])
    print(f"Total updates : {total_errors}")

    preds = model.predict(X_default)
    print(f"Predictions   : {preds}")
    print(f"Labels        : {y_default}")
    print(f"Converged     : {list(preds) == y_default}")
