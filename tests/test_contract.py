from creator_graphsage_recommender.core.types import RecommendationRecord


def test_recommendation_contract_keys():
    record = RecommendationRecord(
        user_id="",
        name="",
        allow_following=True,
        username="",
        profile_image_url="",
        plus_verified=False,
        verified=True,
        followers_count=42,
        score=8123,
        source="graphsage",
    ).to_api_dict()
    assert sorted(record.keys()) == sorted(
        [
            "UserID",
            "Name",
            "AllowFollowing",
            "UserName",
            "ProfileImageURL",
            "IsPlusVerified",
            "IsVerifiedV1",
            "FollowersCount",
            "score",
            "source",
        ]
    )
