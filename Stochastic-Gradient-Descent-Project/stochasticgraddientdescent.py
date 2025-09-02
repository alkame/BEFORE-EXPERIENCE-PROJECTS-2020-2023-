import numpy as np

def add_bias(X: np.ndarray):
    return np.c_[np.ones((X.shape[0], 1)), X]

def compute_cost(X: np.ndarray, y: np.ndarray, W: np.ndarray):
    return 0.5 * np.mean((X @ W - y) ** 2)

def apply_momentum(W, gradients, velocity, lr, momentum):
    if momentum is None:
        return W - lr * gradients, velocity
    velocity = momentum * (velocity if velocity is not None else 0) + lr * gradients
    return W - velocity, velocity


def stochastic_gradient_descent(X, y, W, lr, n_iter, decay=0.0, momentum=None):
    cost_history = np.empty(n_iter)
    velocity = None
    rng = np.random.default_rng()
    for t in range(n_iter):
        for idx in rng.permutation(len(y)):
            X_i = X[idx:idx+1]
            y_i = y[idx:idx+1]
            gradients = X_i.T @ (X_i @ W - y_i)
            lr_t = lr / (1.0 + decay * (t + 1))
            W, velocity = apply_momentum(W, gradients, velocity, lr_t, momentum)
        cost_history[t] = compute_cost(X, y, W)
    return W, cost_history




