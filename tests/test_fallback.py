import pytest

pl = pytest.importorskip("polars")

from creator_graphsage_recommender.inference.fallback import FallbackRanker


def test_fallback_prefers_local_verified_and_respects_filters():
    frame = pl.DataFrame(
        {
            "CreatorID": ["a", "b", "c"],
            "AllowFollowing": [True, True, True],
            "AccountStatus": ["active", "active", "active"],
            "Location": ["ng", "ng", "us"],
            "IsPlusVerified": [False, True, False],
            "IsVerified": [False, False, True],
            "total_views": [10, 20, 100],
        }
    )
    ranker = FallbackRanker(frame)
    output = ranker.recommend({"Location": "ng"}, {"c"}, 2)
    assert [item["CreatorID"] for item in output] == ["b", "a"]
