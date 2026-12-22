import numpy as np
import pytest
from network import FullyConnectedNet, mse_loss, sgd_momentum
from train import fit, rmse


def test_single():
    loss, grad = mse_loss(np.array([[2.0]]), np.array([1.0]))
    assert loss == 1 and grad.tolist() == [[2.0]]
    with pytest.raises(ValueError):
        mse_loss(np.ones((2, 1)), np.ones(1))


@pytest.mark.parametrize("reg", [0.0, 0.2])
def test_backward(reg):
    np.random.seed(3)
    x = np.array([[1.0, 2.0], [3.0, 1.0]])
    y = np.array([0.5, 0.8])
    m = FullyConnectedNet([3], 2, 1, reg=reg, dtype=np.float64, weight_scale=0.2)
    _, grads = m.loss(x, y)
    for k, w in m.params.items():
        for index in np.ndindex(w.shape):
            origin = w[index]
            w[index] = origin + 1e-6
            plus = m.loss(x, y)[0]
            w[index] = origin - 1e-6
            minus = m.loss(x, y)[0]
            w[index] = origin
            np.testing.assert_allclose(
                grads[k][index], (plus - minus) / 2e-6, atol=1e-7
            )


def test_checkpoint_and_tail():
    x = np.ones((101, 2))
    y = np.ones(101, dtype=np.float32)
    m, h = fit(x, y, x, -y, ([3], 0.0, 0.01), 3)
    assert h[-1] > min(h)
    assert rmse(-y, m.loss(x)) == pytest.approx(min(h))
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_velocity():
    z = np.zeros(1)
    w, c = sgd_momentum(z, np.ones(1), {"learning_rate": 0.1, "momentum": 0.9})
    assert sgd_momentum(w, z, c)[0][0] == pytest.approx(-0.19)
