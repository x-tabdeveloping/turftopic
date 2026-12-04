"""This file implements semi-NMF, where doc_topic proportions are not allowed to be negative, but components are unbounded."""

import random
import warnings
from typing import Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans

from turftopic.merging import MergeHistory, get_merge_fn
from turftopic.utils import safe_binarize

EPSILON = np.finfo(np.float32).eps

try:
    import jax.numpy as jnp
    from jax import jit
    from jax.lax import while_loop
except ModuleNotFoundError:
    warnings.warn("JAX not found, continuing with NumPy implementation.")
    jnp = np

    # Dummy JIT as the identity function
    def jit(f):
        return f

    # Naive Python implementation of JAX's while_loop
    def while_loop(cond_fun, body_fun, init_val):
        val = init_val
        while cond_fun(val):
            val = body_fun(val)
        return val


def init_G(
    X, n_components: int, constant=0.2, random_state=None, init_method="kmeans"
) -> np.ndarray:
    """Returns W"""
    if n_components > X.shape[1]:
        return np.random.default_rng(random_state).normal(
            0, 1, size=(X.shape[1], n_components)
        )
    if init_method == "kmeans":
        kmeans = KMeans(n_components, random_state=random_state).fit(X.T)
        labels = kmeans.labels_
    elif init_method == "emeans":
        try:
            from faiss.contrib.e_means import NumpyEmeans
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Couldn't import e-means. Install faiss to be able to use it. See instructions here: https://github.com/facebookresearch/faiss/tree/main/contrib/e_means"
            ) from e
        seed = (
            random_state
            if random_state is not None
            else random.randint(0, 10_000)
        )
        em = NumpyEmeans(X.T.shape[1], n_components, seed=seed)
        centroids, labels = em.train(X.T)
    else:
        raise ValueError(
            f"init_method must be 'kmeans' or 'emeans', got {init_method}"
        )
    # n_components, n_columns
    G = safe_binarize(labels, classes=np.arange(n_components))
    return G + constant


def add_G(G, n_add: int, constant=0.2):
    new_components = jnp.broadcast_to(
        jnp.mean(G, axis=1), (n_add, G.shape[0])
    ).T
    new_components = jnp.where(new_components < 0, constant, new_components)
    return jnp.concatenate([G, new_components], axis=1)


def separate(A):
    abs_A = jnp.abs(A)
    pos = (abs_A + A) / 2
    neg = (abs_A - A) / 2
    return pos, neg


def update_F(X, G, F, n_freeze=None):
    inv = jnp.linalg.pinv(G.T @ G)
    F_new = jnp.linalg.multi_dot([X, G, inv])
    if n_freeze is None:
        return F_new
    else:
        return jnp.concatenate([F[:, :n_freeze], F_new[:, n_freeze:]], axis=1)


def update_G(X, G, F, sparsity=0, n_freeze=None):
    G_new = G
    pos_xtf, neg_xtf = separate(X.T @ F)
    pos_gftf, neg_gftf = separate(jnp.linalg.multi_dot([G_new, F.T, F]))
    numerator = pos_xtf + neg_gftf
    denominator = neg_xtf + pos_gftf
    denominator += sparsity
    denominator = jnp.maximum(denominator, EPSILON)
    delta_G_new = jnp.sqrt(numerator / denominator)
    G_new *= delta_G_new
    row_norms = jnp.maximum(jnp.linalg.norm(G_new, axis=1), EPSILON)
    G_new = (G_new.T / row_norms).T
    if n_freeze is None:
        return G_new
    else:
        return jnp.concatenate([G[:n_freeze], G_new[n_freeze:]], axis=0)


def rec_err(X, F, G):
    err = X - (F @ G.T)
    return jnp.linalg.norm(err)


def step(G, F, X, sparsity=0, n_freeze=None):
    G = update_G(X.T, G, F, sparsity, n_freeze=n_freeze)
    F = update_F(X.T, G, F, n_freeze=n_freeze)
    error = rec_err(X.T, F, G)
    return G, F, error


def inference_loop(
    X,
    G,
    F,
    sparsity=0,
    n_freeze=None,
    tol=1e-5,
    max_iter=200,
    track_convergence=True,
    freeze_F=False,
    freeze_G=False,
):
    init_error = rec_err(X.T, F, G)
    init_state = {
        "G": G,
        "F": F,
        "error": init_error,
        "error_diff": np.inf,
        "n_iter": 0,
    }

    def _cond_fn(state):
        keep_running = state["n_iter"] < max_iter
        if track_convergence:
            converged = jnp.logical_and(
                state["error"] < init_error,
                (state["error_diff"] / init_error) < tol,
            )
            keep_running = jnp.logical_and(
                keep_running, (jnp.logical_not(converged))
            )
        return keep_running

    def _body_fn(state):
        if not freeze_F:
            G, F, new_error = step(
                state["G"],
                state["F"],
                X,
                sparsity=sparsity,
                n_freeze=n_freeze,
            )
        else:
            G = update_G(
                X.T,
                state["G"],
                state["F"],
                sparsity=sparsity,
                n_freeze=n_freeze,
            )
            F = state["F"]
            new_error = rec_err(X.T, F, G)
        return {
            "G": G,
            "F": F,
            "error": new_error,
            "error_diff": state["error"] - new_error,
            "n_iter": state["n_iter"] + 1,
        }

    if freeze_G:
        F = update_F(X.T, G, F, n_freeze=n_freeze)
        new_error = rec_err(X.T, F, G)
        return {
            "G": G,
            "F": F,
            "error": new_error,
            "error_diff": init_state["error"] - new_error,
            "n_iter": 1,
        }
    return while_loop(_cond_fn, _body_fn, init_state)


@jit
def infer_doc_topic(
    X,
    G,
    F,
    sparsity=0,
    tol=1e-5,
    max_iter=200,
):
    return inference_loop(
        X,
        G,
        F,
        sparsity=sparsity,
        tol=tol,
        max_iter=max_iter,
        track_convergence=True,
        freeze_F=True,
    )


@jit
def infer_components(
    X,
    G,
    F,
    sparsity=0,
    tol=1e-5,
    max_iter=200,
):
    return inference_loop(
        X,
        G,
        F,
        sparsity=sparsity,
        tol=tol,
        max_iter=max_iter,
        track_convergence=True,
        freeze_F=False,
        freeze_G=True,
    )


@jit
def infer_model(
    X,
    G,
    F,
    sparsity=0,
    tol=1e-5,
    max_iter=200,
):
    return inference_loop(
        X,
        G,
        F,
        sparsity=sparsity,
        tol=tol,
        max_iter=max_iter,
        track_convergence=True,
        freeze_F=False,
    )


def infer_bic(G_init, F, X, sparsity, tol, max_iter):
    last_state = inference_loop(
        X=X,
        G=G_init,
        F=F,
        sparsity=sparsity,
        n_freeze=None,
        tol=tol,
        max_iter=max_iter,
        track_convergence=True,
        freeze_F=True,
    )
    rss = jnp.square(rec_err(X.T, F, last_state["G"]))
    n_components = G_init.shape[1]
    n_docs, n_dims = X.shape
    # BIC1 from https://pmc.ncbi.nlm.nih.gov/articles/PMC9181460/
    bic1 = jnp.log(rss) + n_components * (
        (n_docs + n_dims) / (n_docs * n_dims)
    ) * jnp.log((n_docs * n_dims) / (n_docs + n_dims))
    return bic1


class SNMF(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        n_components: int,
        tol: float = 1e-5,
        max_iter: int = 200,
        progress_bar: bool = True,
        random_state: Optional[int] = None,
        sparsity: float = 0.0,
        F=None,
        G=None,
        init_method="kmeans",
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.tol = tol
        self.max_iter = max_iter
        self.progress_bar = progress_bar
        self.random_state = random_state
        self.sparsity = sparsity
        self.verbose = verbose
        self.F = F
        self.G = G
        self.freeze_G = False
        self.freeze_F = False
        self.init_method = init_method
        if self.F is not None:
            self.components_ = np.array(F).T
            self.freeze_F = True
        if self.G is not None:
            self.freeze_G = True

    def fit_transform(self, X: np.ndarray, y=None):
        if self.G is None:
            G = init_G(
                X.T,
                self.n_components,
                random_state=self.random_state,
                init_method=self.init_method,
            )
        else:
            G = jnp.array(self.G)
        if self.F is None:
            F = update_F(X.T, G, F=None)
        else:
            F = self.F
        self.error_at_init = rec_err(X.T, F, G)
        if not (self.freeze_F or self.freeze_G):
            inference_fn = infer_model
        elif self.freeze_F:
            inference_fn = infer_doc_topic
        else:
            inference_fn = infer_components
        last_state = inference_fn(
            X,
            G,
            F,
            sparsity=self.sparsity,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self.components_ = np.array(last_state["F"].T)
        self.reconstruction_err_ = float(last_state["error"])
        self.n_datapoints_ = X.shape[0]
        self.n_iter_ = int(last_state["n_iter"])
        return np.array(last_state["G"])

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def bic(self, X, F=None, G=None):
        if F is None:
            F = self.components_.T
        n_components = F.shape[1]
        if G is None:
            G = self.transform(X, F)
        rss = jnp.square(rec_err(X.T, F, G))
        n_components = G.shape[1]
        n_docs, n_dims = X.shape
        # BIC1 from https://pmc.ncbi.nlm.nih.gov/articles/PMC9181460/
        bic1 = jnp.log(rss) + n_components * (
            (n_docs + n_dims) / (n_docs * n_dims)
        ) * jnp.log((n_docs * n_dims) / (n_docs + n_dims))
        return float(bic1)

    def _fit_new(self, X, n_new: int):
        G_old = self.transform(X)
        old_n_components = self.n_components
        G = add_G(G_old, n_add=n_new)
        F = update_F(X.T, G, self.components_.T, n_freeze=old_n_components)
        last_state = inference_loop(
            X=X,
            G=G,
            F=F,
            sparsity=self.sparsity,
            n_freeze=old_n_components,
            tol=self.tol,
            max_iter=self.max_iter,
            track_convergence=True,
            freeze_F=False,
        )
        return last_state

    def fit_new_components(self, X: np.ndarray, n_new_components: int):
        old_n_components = self.n_components
        last_state = self._fit_new(X, n_new_components)
        self.components_ = np.array(last_state["F"].T)
        self.n_iter_ = int(last_state["n_iter"])
        self.n_components = old_n_components + n_new_components
        self.reconstruction_err_ = float(last_state["error"])
        self.n_datapoints_ += X.shape[0]
        return self

    def rec_err(self, X):
        G = self.transform(X)
        F = self.components_.T
        return rec_err(X.T, F, G)

    def fit_timeslice(self, X_t: np.ndarray, G_t: np.ndarray):
        F = update_F(X_t.T, G_t, F=None)
        return F.T

    def transform(self, X: np.ndarray, F=None):
        G = init_G(
            X.T,
            n_components=self.n_components,
            random_state=self.random_state,
            init_method=self.init_method,
        )
        if F is None:
            F = self.components_.T
        last_state = infer_doc_topic(
            X=X,
            G=G,
            F=F,
            sparsity=self.sparsity,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        return np.array(last_state["G"])

    def inverse_transform(self, X):
        """Transform data back to its original space.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_components)
            Transformed data matrix.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            Returns a data matrix of the original shape.
        """
        return X @ self.components_

    def merge_with(
        self,
        other: "SNMF",
        match_threshold=0.7,
        merge_method: str | Callable = "symmetric_mean",
        weighted=True,
    ) -> tuple["SNMF", MergeHistory]:
        args = self.get_params()
        merge_fn = get_merge_fn(merge_method)
        weights = (
            [self.n_datapoints_, other.n_datapoints_] if weighted else None
        )
        new_components, merge_history = merge_fn(
            [self.components_, other.components_],
            weights=weights,
            match_threshold=match_threshold,
        )
        args["n_components"] = new_components.shape[0]
        new_model = type(self)(**args)
        new_model.components_ = new_components
        new_model.reconstruction_err_ = self.reconstruction_err_
        new_model.n_datapoints_ = self.n_datapoints_ + other.n_datapoints_
        new_model.n_iter_ = self.n_iter_
        return new_model, merge_history
