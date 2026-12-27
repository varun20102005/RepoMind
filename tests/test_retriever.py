import numpy as np
import pytest

from backend.retriever import (
    cosine_similarity,
    calculate_similarity,
    filter_results
)


def test_identical_vectors():

    a = np.array([1.0, 2.0, 3.0])

    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_opposite_vectors():

    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_perpendicular_vectors():

    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_zero_vector():

    a = np.array([0.0, 0.0])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        cosine_similarity(a, b)


def test_similarity_threshold():

    scores = np.array([0.8, 0.2, 0.6, 0.1])

    indices = filter_results(scores, threshold=0.35)

    assert indices.tolist() == [0, 2]


def test_irrelevant_results():

    scores = np.array([0.1, 0.2, 0.3])

    indices = filter_results(scores, threshold=0.35)

    assert len(indices) == 0


def test_top_k():

    scores = np.array([0.5, 0.9, 0.8, 0.6])

    indices = filter_results(
        scores,
        threshold=0.35,
        top_k=2
    )

    assert indices.tolist() == [1, 2]


def test_threshold_boundary():

    scores = np.array([0.35, 0.34])

    indices = filter_results(scores, threshold=0.35)

    assert indices.tolist() == [0]


def test_vectorized_similarity():

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    query = np.array([1.0, 0.0])

    scores = calculate_similarity(query, embeddings)

    assert np.allclose(scores, [1.0, 0.0])


def test_invalid_threshold():

    scores = np.array([0.5, 0.7])

    with pytest.raises(ValueError):
        filter_results(scores, threshold=1.5)