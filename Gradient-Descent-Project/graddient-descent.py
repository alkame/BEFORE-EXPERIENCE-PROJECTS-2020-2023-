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

def gradient_descent(X, y, W, lr, n_iter, decay=0.0, momentum=None):
    cost_history = np.empty(n_iter)
    velocity = None
    for t in range(n_iter):
        gradients = X.T @ (X @ W - y) / len(y)
        lr_t = lr / (1.0 + decay * t)
        W, velocity = apply_momentum(W, gradients, velocity, lr_t, momentum)
        cost_history[t] = compute_cost(X, y, W)
    return W, cost_history


