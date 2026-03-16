"""Mongo-backed read helpers for jobs and online inference."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from creator_graphsage_recommender.core.logging_utils import get_logger
from creator_graphsage_recommender.core.mongo import get_database
from creator_graphsage_recommender.core.neo4j_graph import Neo4jGraphRepository
from creator_graphsage_recommender.core.settings import AppSettings, get_settings

LOGGER = get_logger(__name__)


class SourceRepository:
    """Read data from the source database using small, focused helpers."""

    def __init__(self, settings: AppSettings | None = None):
        self.settings = settings or get_settings()
        self.db = get_database(self.settings)
        self.graph = Neo4jGraphRepository(self.settings)

    def fetch_active_videos_since(
        self,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[dict[str, object]]:
        query: dict[str, object] = {"VideoStatus": "active"}
        if since is not None:
            query["createdAt"] = {"$gt": since}

        cursor = self.db.videos.find(
            query,
            {
                "_id": 1,
                "UserID": 1,
                "Description": 1,
                "LlmDescription": 1,
                "Category": 1,
                "Views": 1,
                "createdAt": 1,
            },
        ).sort("createdAt", 1)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def fetch_all_video_rows(self) -> list[dict[str, object]]:
        return list(
            self.db.videos.find(
                {"VideoStatus": "active"},
                {
                    "_id": 1,
                    "UserID": 1,
                    "Description": 1,
                    "LlmDescription": 1,
                    "Category": 1,
                    "Views": 1,
                    "createdAt": 1,
                },
            )
        )

    def fetch_profiles(self, user_ids: list[str] | None = None) -> list[dict[str, object]]:
        query: dict[str, object] = {}
        if user_ids:
            query["UserID"] = {"$in": user_ids}
        return list(
            self.db.userprofiles.find(
                query,
                {
                    "_id": 0,
                    "UserID": 1,
                    "Name": 1,
                    "UserName": 1,
                    "ProfileImage": 1,
                    "ProfileImageURL": 1,
                    "Location": 1,
                    "Region": 1,
                    "Continent": 1,
                    "FollowersCount": 1,
                    "IsVerified": 1,
                    "IsPlusVerified": 1,
                    "AccountStatus": 1,
                    "AllowFollowing": 1,
                    "createdAt": 1,
                    "LastActiveTime": 1,
                },
            )
        )

    def fetch_user_profile(self, user_id: str) -> dict[str, object] | None:
        return self.db.userprofiles.find_one(
            {"UserID": user_id},
            {
                "_id": 0,
                "UserID": 1,
                "Name": 1,
                "UserName": 1,
                "ProfileImage": 1,
                "ProfileImageURL": 1,
                "Location": 1,
                "Region": 1,
                "Continent": 1,
                "FollowersCount": 1,
                "IsVerified": 1,
                "IsPlusVerified": 1,
                "AccountStatus": 1,
                "AllowFollowing": 1,
                "createdAt": 1,
                "LastActiveTime": 1,
            },
        )

    def fetch_recent_high_value_creators(self, user_id: str, limit: int | None = None) -> list[dict[str, object]]:
        max_items = limit or self.settings.watch_history_limit
        pipeline = [
            {
                "$match": {
                    "UserID": user_id,
                    "eventValue": {"$gte": self.settings.high_value_event_floor},
                }
            },
            {"$sort": {"createdAt": -1}},
            {"$limit": max_items},
            {
                "$project": {
                    "_id": 0,
                    "creatorId": {"$ifNull": ["$creatorId", "$CreatorID"]},
                    "eventValue": {"$ifNull": ["$eventValue", 1.0]},
                    "createdAt": 1,
                }
            },
        ]
        return list(self.db.watchvideointeractions.aggregate(pipeline))

    def fetch_watch_events(self, days_back: int | None = None) -> list[dict[str, object]]:
        query: dict[str, object] = {}
        if days_back is not None:
            query["createdAt"] = {"$gte": datetime.now(timezone.utc) - timedelta(days=days_back)}
        return list(
            self.db.watchvideointeractions.find(
                query,
                {
                    "_id": 0,
                    "UserID": 1,
                    "creatorId": 1,
                    "CreatorID": 1,
                    "eventValue": 1,
                    "createdAt": 1,
                },
            )
        )

    def fetch_follow_edges(self) -> list[dict[str, object]]:
        return list(
            self.db.userfollowers.find(
                {"Status": "follow"},
                {
                    "_id": 0,
                    "FollowerID": 1,
                    "UserID": 1,
                    "createdAt": 1,
                },
            )
        )

    def fetch_user_followees(self, user_id: str) -> set[str]:
        follow_cursor = self.db.userfollowers.find(
            {"FollowerID": user_id, "Status": "follow"},
            {"_id": 0, "UserID": 1},
        )
        return {doc["UserID"] for doc in follow_cursor if doc.get("UserID")}

    def fetch_blocked_ids(self, user_id: str) -> set[str]:
        blocked = set()
        for doc in self.db.userblocks.find(
            {"$or": [{"UserID": user_id}, {"BlockedUserID": user_id}]},
            {"_id": 0, "UserID": 1, "BlockedUserID": 1},
        ):
            if doc.get("UserID") == user_id and doc.get("BlockedUserID"):
                blocked.add(doc["BlockedUserID"])
            if doc.get("BlockedUserID") == user_id and doc.get("UserID"):
                blocked.add(doc["UserID"])

        for doc in self.db.userprofiles.find(
            {"$or": [{"AllowFollowing": False}, {"AccountStatus": {"$ne": "active"}}]},
            {"_id": 0, "UserID": 1},
        ):
            if doc.get("UserID"):
                blocked.add(doc["UserID"])

        blocked.add(user_id)
        return blocked

    def fetch_neo4j_candidate_creators(
        self,
        user_id: str,
        blocked_ids: set[str],
        limit: int | None = None,
    ) -> list[dict[str, object]]:
        return self.graph.fetch_candidate_creators(user_id, blocked_ids, limit)
