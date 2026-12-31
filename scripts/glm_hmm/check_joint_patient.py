"""Local checks without submission or production output."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product

import numpy as np
from scipy.optimize import approx_fprime
from scipy.special import expit
from scripts.glm_hmm import joint_patient as jp


def check_math():
    rng = np.random.default_rng(567)
    pair = [(rng.normal(size=(4, 6)), np.array([1.0, 0.0, 0.0, 1.0]), np.array([True, False, True, True])) for _ in range(2)]
    for model in jp.MODELS:
        theta = rng.normal(size=jp.layout(model)[2] + 1)
        val, grad = jp.objective(theta, model, [pair])
        est = approx_fprime(theta, lambda t: jp.objective(t, model, [pair])[0], 1e-6)
        np.testing.assert_allclose(grad, est, atol=2e-6)
        w, a, pi = jp.unpack(theta, model)
        mass = 0
        for path in product(range(2), repeat=8):
            if a is None and len(set(path)) > 1:
                continue
            p = pi[path[0]]
            for m, (x, y, mask) in enumerate(pair):
                if m and a is not None:
                    p *= pi[path[4]]
                for t in range(4):
                    k = path[4 * m + t]
                    if t and a is not None:
                        p *= a[m, path[4 * m + t - 1], k]
                    if mask[t]:
                        p *= expit((2 * y[t] - 1) * x[t] @ w[m, k])
            mass += p
        np.testing.assert_allclose(-np.log(mass), val, atol=1e-9)


def main():
    check_math()
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for task in range(36):
            data = jp.shard(task, 2 if task == 0 else 1, True)
            (folder / f"{task}.json").write_text(json.dumps(data, allow_nan=False))
        jp.finalize(folder, True)
        try:
            jp.finalize(folder, False)
        except ValueError:
            print("Production correctly rejected smoke-test results")
        else:
            raise AssertionError("Accepted smoke-test results")


if __name__ == "__main__":
    main()
