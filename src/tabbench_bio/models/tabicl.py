"""Native estimator factory for TabICL v2."""

import numpy as np

from tabbench_bio.models._tfm import torch_device


class _TabICLEstimator:
    def __init__(self, task: str, *, fit_device: str, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.random_state = random_state
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        # Deferred so that importing this module and the registry it backs does not
        # require the TabICL package; only a model that is actually prepared does.
        from tabicl import TabICLClassifier, TabICLRegressor

        estimator = TabICLRegressor if self.regression else TabICLClassifier
        self.model = estimator(batch_size=1, device=self.fit_device, random_state=self.random_state)

    def fit(self, X, y):
        self.prepare()
        assert self.model is not None
        self.model.fit(X, y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(X)

    def predict_proba(self, X):
        assert not self.regression and self.model is not None
        return self.model.predict_proba(X)


def create_tabicl(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabICLEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"TABICL does not accept parameters: {sorted(params)}"
    assert time_limit is None or time_limit > 0, f"time_limit must be > 0, got {time_limit}"
    fit_device = torch_device(device, num_cpus, "TabICL")
    return _TabICLEstimator(task, fit_device=fit_device, random_state=random_state)
