import numpy as np

from creator_graphsage_recommender.core.feature_engineering import score_to_api, stable_bucket, weighted_average


def test_score_to_api_bounds():
    assert score_to_api(-1.0) == 0
    assert score_to_api(0.5) == 5000
    assert score_to_api(5.0) == 10000


def test_stable_bucket_repeatable():
    assert stable_bucket("alpha") == stable_bucket("alpha")
    assert stable_bucket("") == 0.0


def test_weighted_average_shapes():
    output = weighted_average(
        [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)],
        [3.0, 1.0],
    )
    assert output.shape == (2,)
    assert output[0] > output[1]

