"""Regressions for LOT geometry, explicit references and supported input forms."""

import numpy as np
import pytest
import scipy.sparse

from vectorizers import SinkhornVectorizer, WassersteinVectorizer
from vectorizers.linear_optimal_transport import (
    WassersteinVectorizerOld,
    sinkhorn_vectors_sparse_internal,
)

POINTS = np.array([[0.25, 0.5], [1.5, 0.25], [0.25, 1.75], [2.0, 1.5]])
REFERENCE = np.array([[1.0, 0.0], [0.0, 1.0]])
REFERENCE_MASS = np.array([0.2, 0.8])


def _singleton_lists():
    return [np.ones(1) for _ in POINTS], [p.reshape(1, -1).copy() for p in POINTS]


def _singleton_displacements(reference):
    # Every reference atom must map to the only point in a singleton target.
    return (POINTS[:, None, :] - reference[None, :, :]).reshape(len(POINTS), -1)


@pytest.mark.parametrize(
    "metric,input_method",
    [("sqeuclidean", "spmatrix"), ("euclidean", "lil"), ("cosine", "spmatrix")],
)
def test_exact_lot_fit_and_transform_use_the_same_geometry(metric, input_method):
    if input_method == "spmatrix":
        weights, vectors = scipy.sparse.eye(len(POINTS), format="csr"), POINTS
    else:
        weights, vectors = _singleton_lists()
    model = WassersteinVectorizer(
        metric=metric,
        input_method=input_method,
        reference_size=2,
        n_components=2,
        random_state=42,
    )
    fitted = model.fit_transform(weights, vectors=vectors)
    transformed = model.transform(weights, vectors=vectors)
    np.testing.assert_allclose(transformed, fitted, rtol=2e-6, atol=2e-7)
    if metric != "cosine":
        expected = (
            _singleton_displacements(model.reference_vectors_) @ model.components_.T
        )
        np.testing.assert_allclose(transformed, expected, rtol=2e-6, atol=2e-7)


def test_sinkhorn_singleton_images_are_barycentres():
    reference_mass = np.array([0.2, 99.0, 0.8, 99.0])[::2]
    target = np.array([[2.0, -1.0]])
    cost = np.sum((REFERENCE[:, None, :] - target[None, :, :]) ** 2, axis=2)
    result = sinkhorn_vectors_sparse_internal(
        np.ones((1, 1)),
        target,
        reference_mass,
        REFERENCE,
        cost,
        spherical_vectors=False,
    )
    np.testing.assert_allclose(
        result.reshape(REFERENCE.shape),
        target[0] - REFERENCE,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "kind,metric,memory_size",
    [
        ("exact", "sqeuclidean", "2G"),
        ("exact", "cosine", "2G"),
        ("legacy_exact", "sqeuclidean", "2G"),
        ("sinkhorn", "sqeuclidean", "2G"),
        ("sinkhorn", "sqeuclidean", "64B"),
        ("sinkhorn_class", "sqeuclidean", "2G"),
        ("sinkhorn_class", "sqeuclidean", "64B"),
    ],
)
def test_explicit_reference_geometry_in_both_memory_paths(kind, metric, memory_size):
    kwargs = dict(
        metric=metric,
        n_components=2,
        reference_size=2,
        memory_size=memory_size,
        random_state=42,
    )
    if kind == "sinkhorn_class":
        model = SinkhornVectorizer(**kwargs)
    elif kind == "legacy_exact":
        model = WassersteinVectorizerOld(**kwargs)
    else:
        method = "LOT_exact" if kind == "exact" else "LOT_sinkhorn"
        model = WassersteinVectorizer(method=method, **kwargs)
    weights = scipy.sparse.eye(len(POINTS), format="csr")
    fitted = model.fit_transform(
        weights,
        vectors=POINTS,
        reference_vectors=REFERENCE.copy(),
        reference_distribution=REFERENCE_MASS.copy(),
    )
    transformed = model.transform(weights, vectors=POINTS)
    np.testing.assert_allclose(transformed, fitted, rtol=2e-6, atol=2e-7)
    if metric == "sqeuclidean":
        # This also detects a fit/transform pair that agrees but applies the
        # wrong spherical geometry or omits Sinkhorn barycentre normalization.
        expected = _singleton_displacements(REFERENCE) @ model.components_.T
        np.testing.assert_allclose(fitted, expected, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(transformed, expected, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("legacy", [False, True])
def test_noncosine_list_transform_accepts_ragged_supports(legacy):
    weights = [np.array([1.0]), np.array([0.4, 0.6]), np.array([0.2, 0.3, 0.5])]
    vectors = [POINTS[:1].copy(), POINTS[:2].copy(), POINTS[1:].copy()]
    kwargs = dict(
        metric="sqeuclidean", n_components=2, reference_size=2, random_state=42
    )
    if legacy:
        model = WassersteinVectorizerOld(**kwargs)
    else:
        model = WassersteinVectorizer(input_method="lil", **kwargs)
    fitted = model.fit_transform(weights, vectors=vectors)
    transformed = model.transform(weights, vectors=vectors)
    np.testing.assert_allclose(transformed, fitted, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("input_method", ["lil", "generator"])
@pytest.mark.parametrize("legacy", [False, True])
def test_list_and_generator_transform_allow_a_budget_smaller_than_one_row(
    input_method, legacy
):
    weights, vectors = _singleton_lists()
    kwargs = dict(
        metric="sqeuclidean", n_components=2, reference_size=2, random_state=42
    )
    fit_kwargs = {}
    transform_kwargs = {}
    if input_method == "generator":
        if legacy:
            fit_kwargs.update(n_distributions=len(POINTS), vector_dim=POINTS.shape[1])
            transform_kwargs.update(
                n_distributions=len(POINTS), vector_dim=POINTS.shape[1]
            )
        else:
            kwargs.update(
                generator_n_distributions=len(POINTS),
                generator_vector_dim=POINTS.shape[1],
            )
    if legacy:
        model = WassersteinVectorizerOld(**kwargs)
    else:
        model = WassersteinVectorizer(input_method=input_method, **kwargs)

    def inputs():
        if input_method == "generator":
            return (x for x in weights), (v for v in vectors)
        return weights, vectors

    fit_weights, fit_vectors = inputs()
    fitted = model.fit_transform(
        fit_weights,
        vectors=fit_vectors,
        reference_vectors=REFERENCE.copy(),
        reference_distribution=REFERENCE_MASS.copy(),
        **fit_kwargs,
    )
    # Fitting already guarantees at least one row per block. Transformation
    # must make the same choice when the requested budget is smaller than it.
    model.set_params(memory_size="1B")
    transform_weights, transform_vectors = inputs()
    transformed = model.transform(
        transform_weights, vectors=transform_vectors, **transform_kwargs
    )
    np.testing.assert_allclose(transformed, fitted, rtol=2e-6, atol=2e-7)


def test_legacy_generator_rejects_mismatched_reference_size():
    weights, vectors = _singleton_lists()
    model = WassersteinVectorizerOld(reference_size=3, n_components=2)
    with pytest.raises(ValueError, match="Specified reference size 3"):
        model.fit(
            (w for w in weights),
            vectors=(v for v in vectors),
            reference_vectors=REFERENCE.copy(),
            reference_distribution=REFERENCE_MASS.copy(),
            n_distributions=len(POINTS),
            vector_dim=POINTS.shape[1],
        )
