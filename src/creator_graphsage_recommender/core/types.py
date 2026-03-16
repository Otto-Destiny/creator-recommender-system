"""Shared typed structures."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class ArtifactManifest:
    version: str
    model_path: str
    creator_embeddings_path: str
    viewer_embeddings_path: str
    normalization_path: str
    feature_schema_path: str
    exported_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class RecommendationRecord:
    user_id: str
    name: str
    allow_following: bool
    username: str
    profile_image_url: str
    plus_verified: bool
    verified: bool
    followers_count: int
    score: int
    source: str

    def to_api_dict(self) -> dict[str, object]:
        return {
            "UserID": self.user_id,
            "Name": self.name,
            "AllowFollowing": self.allow_following,
            "UserName": self.username,
            "ProfileImageURL": self.profile_image_url,
            "IsPlusVerified": self.plus_verified,
            "IsVerifiedV1": self.verified,
            "FollowersCount": self.followers_count,
            "score": self.score,
            "source": self.source,
        }
