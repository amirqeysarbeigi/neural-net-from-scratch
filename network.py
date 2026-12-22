import numpy as np


def affine_forward(x, w, b):
    x_reshaped = x.reshape(x.shape[0], -1)
    out = x_reshaped.dot(w) + b
    cache = (x, w, b)
    return (out, cache)


def affine_backward(dout, cache):
    x, w, _b = cache
    N = x.shape[0]
    x_reshaped = x.reshape(N, -1)
    dw = x_reshaped.T.dot(dout)
    db = np.sum(dout, axis=0)
    dx_reshaped = dout.dot(w.T)
    dx = dx_reshaped.reshape(x.shape)
    return (dx, dw, db)


def relu_forward(x):
    out = np.maximum(0, x)
    cache = x
    return (out, cache)


def relu_backward(dout, cache):
    x = cache
    dx = dout * (x > 0)
    return dx


def sigmoid_forward(x):
    return (np.exp(-np.logaddexp(0, -x)), x)


def sigmoid_backward(dout, cache):
    s, _ = sigmoid_forward(cache)
    return dout * s * (1 - s)


def mse_loss(x, y):
    pred = np.asarray(x).reshape(-1)
    target = np.asarray(y).reshape(-1)
    if not len(pred) or pred.shape != target.shape:
        raise ValueError("Expected one target per prediction")
    delta = pred - target
    return (np.mean(delta**2), (2 * delta / len(pred)).reshape(x.shape))


class FullyConnectedNet:
    category = "regression"

    def __init__(
        self,
        hidden_dims,
        input_dim,
        output_dim,
        reg=0.0,
        weight_scale=0.01,
        dtype=np.float32,
    ):
        self.params = {}
        self.num_layers = len(hidden_dims) + 1
        self.reg, self.dtype = (reg, dtype)
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        for i in range(self.num_layers):
            self.params[f"W{i + 1}"] = np.random.normal(
                0, weight_scale, (layer_dims[i], layer_dims[i + 1])
            )
            self.params[f"b{i + 1}"] = np.zeros(layer_dims[i + 1])
        self.params = {key: array.astype(dtype) for key, array in self.params.items()}

    def loss(self, X, y=None):
        X = np.asarray(X, dtype=self.dtype)
        out = X
        self.layer_cache = {}
        for i in range(self.num_layers - 1):
            W = self.params[f"W{i + 1}"]
            b = self.params[f"b{i + 1}"]
            out, affine_cache = affine_forward(out, W, b)
            out, relu_cache = relu_forward(out)
            self.layer_cache[f"layer{i + 1}"] = (affine_cache, relu_cache)
        W = self.params[f"W{self.num_layers}"]
        b = self.params[f"b{self.num_layers}"]
        out, affine_cache = affine_forward(out, W, b)
        self.layer_cache[f"layer{self.num_layers}"] = affine_cache
        if y is None:
            return out
        grads = {}
        loss, dyhat = mse_loss(out, y)
        for i in range(self.num_layers):
            W = self.params[f"W{i + 1}"]
            loss += 0.5 * self.reg * np.sum(W * W)
        affine_cache = self.layer_cache[f"layer{self.num_layers}"]
        dout, dW, db = affine_backward(dyhat, affine_cache)
        grads[f"W{self.num_layers}"] = (
            dW + self.reg * self.params[f"W{self.num_layers}"]
        )
        grads[f"b{self.num_layers}"] = db
        for i in range(self.num_layers - 1, 0, -1):
            affine_cache, relu_cache = self.layer_cache[f"layer{i}"]
            dout = relu_backward(dout, relu_cache)
            dout, dW, db = affine_backward(dout, affine_cache)
            grads[f"W{i}"] = dW + self.reg * self.params[f"W{i}"]
            grads[f"b{i}"] = db
        return (loss, grads)


def sgd_momentum(w, dw, config):
    v = config.get("velocity", np.zeros_like(w))
    v = config["momentum"] * v - config["learning_rate"] * dw
    next_w = w + v
    config["velocity"] = v
    return (next_w, config)
