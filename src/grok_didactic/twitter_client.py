"""twitterapi.io client and X conversation-tree reconstruction utilities."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from grok_didactic.config import SamplingPlan, SamplingStratum
from grok_didactic.db import StudyDatabase

MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def infer_image_mime(url: str) -> str:
    path = urlparse(url).path.lower()
    for ext, mime in MIME_BY_EXT.items():
        if path.endswith(ext):
            return mime
    if "format=png" in url.lower():
        return "image/png"
    if "format=webp" in url.lower():
        return "image/webp"
    return "image/jpeg"


def extract_media_items(raw_tweet: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized photo/video descriptors from twitterapi.io tweet JSON."""
    ext = raw_tweet.get("extendedEntities") or raw_tweet.get("extended_entities") or {}
    raw_media = ext.get("media") if isinstance(ext, dict) else None
    if not isinstance(raw_media, list):
        raw_media = raw_tweet.get("media") if isinstance(raw_tweet.get("media"), list) else []

    items: list[dict[str, Any]] = []
    for m in raw_media:
        if not isinstance(m, dict):
            continue
        mtype = str(m.get("type") or "photo").lower()
        url = m.get("media_url_https") or m.get("url")
        if mtype == "photo" and url:
            items.append(
                {
                    "type": "image",
                    "url": str(url),
                    "mime_type": infer_image_mime(str(url)),
                }
            )
        elif mtype in {"video", "animated_gif"}:
            # Prefer thumbnail photo URL for lightweight multimodal context, plus mp4 variant if available
            video_url = None
            vinfo = m.get("video_info") or {}
            variants = vinfo.get("variants") if isinstance(vinfo, dict) else []
            mp4s = [
                v
                for v in variants
                if isinstance(v, dict) and v.get("content_type") == "video/mp4" and v.get("url")
            ]
            if mp4s:
                mp4s.sort(key=lambda v: int(v.get("bitrate") or 0))
                video_url = str(mp4s[0]["url"])
            items.append(
                {
                    "type": "video",
                    "url": video_url or str(url or ""),
                    "thumbnail_url": str(url) if url else None,
                    "mime_type": "video/mp4" if video_url else infer_image_mime(str(url or "")),
                }
            )
    return items


def normalize_tweet(raw: dict[str, Any], fallback_conversation_id: str | None = None) -> dict[str, Any]:
    """Normalize a twitterapi.io tweet object into the harness's canonical schema."""
    tweet_id = str(raw.get("id") or raw.get("tweet_id") or "")
    author = raw.get("author") or {}
    username = str(
        author.get("userName")
        or author.get("username")
        or raw.get("author_username")
        or "unknown"
    )
    conv_id = str(
        raw.get("conversationId")
        or raw.get("conversation_id")
        or fallback_conversation_id
        or tweet_id
    )
    parent_id = raw.get("inReplyToId") or raw.get("in_reply_to_id") or raw.get("parent_tweet_id")
    if parent_id is not None:
        parent_id = str(parent_id)
        if parent_id == "" or parent_id == tweet_id:
            parent_id = None

    quoted = raw.get("quoted_tweet") or raw.get("quotedTweet")
    normalized_quoted = None
    if isinstance(quoted, dict) and quoted.get("id"):
        q_author = quoted.get("author") or {}
        normalized_quoted = {
            "tweet_id": str(quoted.get("id")),
            "author_username": str(
                q_author.get("userName") or q_author.get("username") or "unknown"
            ),
            "text": str(quoted.get("text") or ""),
            "created_at": quoted.get("createdAt") or quoted.get("created_at"),
            "media": extract_media_items(quoted),
        }

    return {
        "tweet_id": tweet_id,
        "conversation_id": conv_id,
        "parent_tweet_id": parent_id,
        "in_reply_to_username": str(
            raw.get("inReplyToUsername") or raw.get("in_reply_to_username") or ""
        ),
        "author_id": str(author.get("id") or raw.get("author_id") or ""),
        "author_username": username,
        "author_name": str(author.get("name") or raw.get("author_name") or ""),
        "is_grok": username.lower() == "grok",
        "created_at": raw.get("createdAt") or raw.get("created_at"),
        "text": str(raw.get("text") or ""),
        "like_count": int(raw.get("likeCount") or raw.get("like_count") or 0),
        "reply_count": int(raw.get("replyCount") or raw.get("reply_count") or 0),
        "retweet_count": int(raw.get("retweetCount") or raw.get("retweet_count") or 0),
        "view_count": int(raw.get("viewCount") or raw.get("view_count") or 0),
        "quoted_tweet": normalized_quoted,
        "media": extract_media_items(raw),
        "raw": raw,
    }


def _parse_created_at(value: str | None) -> datetime | None:
    if not value:
        return None
    s = str(value).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


@dataclass
class OrderedTurn:
    tweet: dict[str, Any]
    depth: int
    turn_index: int
    phase: str  # "pre_grok" | "grok_turn" | "post_grok"
    ancestor_ids: list[str]


def reconstruct_thread_tree(tweets: list[dict[str, Any]]) -> list[OrderedTurn]:
    """Order a conversation's tweets into a deterministic root-to-leaf tree traversal.

    Assigns each turn a tree `depth`, chronological/DFS `turn_index`, `ancestor_ids`,
    and didactic `phase` relative to `@grok` turns—including a chronological /
    `in_reply_to_username == 'grok'` fallback when X omits intermediate parent IDs.
    """
    if not tweets:
        return []

    by_id: dict[str, dict[str, Any]] = {str(t["tweet_id"]): t for t in tweets}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []

    def sort_key(tid: str) -> tuple[float, str]:
        t = by_id[tid]
        dt = _parse_created_at(t.get("created_at"))
        return (dt.timestamp() if dt else 0.0, tid)

    # Identify earliest @grok turn timestamp for disconnected-reply phase fallback
    grok_times = [
        dt.timestamp()
        for t in tweets
        if t.get("is_grok")
        for dt in [_parse_created_at(t.get("created_at"))]
        if dt is not None
    ]
    first_grok_ts = min(grok_times) if grok_times else None
    has_any_grok = any(bool(t.get("is_grok")) for t in tweets)

    for tid, t in by_id.items():
        pid = t.get("parent_tweet_id")
        if pid and str(pid) in by_id and str(pid) != tid:
            children[str(pid)].append(tid)
        else:
            roots.append(tid)

    roots.sort(key=sort_key)
    for pid in children:
        children[pid].sort(key=sort_key)

    ordered: list[OrderedTurn] = []
    visited: set[str] = set()

    def _is_disconnected_post_grok(tw: dict[str, Any], depth: int) -> bool:
        if not has_any_grok or depth > 0:
            return False
        # Only apply to disconnected replies (tweets that have a missing parent_tweet_id or reply to @grok)
        raw = tw.get("raw") if isinstance(tw.get("raw"), dict) else {}
        reply_user = str(
            tw.get("in_reply_to_username")
            or raw.get("inReplyToUsername")
            or ""
        ).lower()
        if reply_user == "grok":
            return True
        if tw.get("parent_tweet_id") and first_grok_ts is not None:
            dt = _parse_created_at(tw.get("created_at"))
            if dt is not None and dt.timestamp() > first_grok_ts:
                return True
        return False

    def dfs(tid: str, depth: int, ancestors: list[str], seen_grok_in_branch: bool) -> None:
        if tid in visited:
            return
        visited.add(tid)
        tw = by_id[tid]
        is_grok = bool(tw.get("is_grok"))
        disconnected_post = (not is_grok) and (not seen_grok_in_branch) and _is_disconnected_post_grok(tw, depth)
        if is_grok:
            phase = "grok_turn"
        elif seen_grok_in_branch or disconnected_post:
            phase = "post_grok"
        else:
            phase = "pre_grok"

        ordered.append(
            OrderedTurn(
                tweet=tw,
                depth=depth,
                turn_index=len(ordered),
                phase=phase,
                ancestor_ids=list(ancestors),
            )
        )
        next_seen = seen_grok_in_branch or is_grok or disconnected_post
        for cid in children.get(tid, []):
            dfs(cid, depth + 1, ancestors + [tid], next_seen)

    for root_id in roots:
        dfs(root_id, 0, [], False)

    # Fallback for any disconnected cycles
    for tid in sorted(by_id.keys(), key=sort_key):
        if tid not in visited:
            dfs(tid, 0, [], False)

    return ordered


def extract_focal_grok_subgraph(ordered_turns: list[OrderedTurn]) -> list[OrderedTurn]:
    """Prune unrelated sibling replies on viral root posts to keep the focal @grok interaction.

    Retains:
    - Any `@grok` turn and any turn explicitly mentioning `@grok`
    - Full ancestor chain back to the root post for every kept turn
    - All downstream descendants of any `@grok` turn or `@grok` invocation
    If no `@grok` turn or mention exists, returns the original ordered turns unchanged.
    """
    if not ordered_turns:
        return []

    by_id = {str(ot.tweet["tweet_id"]): ot for ot in ordered_turns}
    children: dict[str, list[str]] = defaultdict(list)
    for ot in ordered_turns:
        pid = ot.tweet.get("parent_tweet_id")
        if pid and str(pid) in by_id:
            children[str(pid)].append(str(ot.tweet["tweet_id"]))

    focal_seeds: set[str] = set()
    for ot in ordered_turns:
        tw = ot.tweet
        if tw.get("is_grok") or "@grok" in str(tw.get("text") or "").lower():
            focal_seeds.add(str(tw["tweet_id"]))

    if not focal_seeds:
        return ordered_turns

    keep: set[str] = set()
    # Keep ancestors back to root
    for sid in focal_seeds:
        keep.add(sid)
        for aid in by_id[sid].ancestor_ids:
            keep.add(aid)

    # Keep all descendants of focal seeds (post-grok replies, pushback, repair, mockery)
    stack = list(focal_seeds)
    while stack:
        cur = stack.pop()
        for cid in children.get(cur, []):
            if cid not in keep:
                keep.add(cid)
                stack.append(cid)

    pruned_tweets = [ot.tweet for ot in ordered_turns if str(ot.tweet["tweet_id"]) in keep]
    return reconstruct_thread_tree(pruned_tweets)


class TwitterCreditsExhaustedError(RuntimeError):
    """Raised when twitterapi.io returns HTTP 402 Payment Required."""


class TwitterApiIOClient:
    """Rate-limited, retry-resilient client for https://api.twitterapi.io."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.twitterapi.io",
        request_delay_seconds: float = 0.35,
        timeout_seconds: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        if not api_key:
            raise ValueError("TWITTERAPI_IO_KEY is required for live collection")
        self.base_url = base_url.rstrip("/")
        self.request_delay_seconds = request_delay_seconds
        self.max_retries = max_retries
        self._last_request_ts = 0.0
        self._rate_lock = threading.Lock()
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": api_key, "Accept": "application/json"},
            timeout=timeout_seconds,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TwitterApiIOClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        clean_params = {k: v for k, v in params.items() if v is not None and v != ""}
        for attempt in range(self.max_retries + 1):
            with self._rate_lock:
                elapsed = time.monotonic() - self._last_request_ts
                if elapsed < self.request_delay_seconds:
                    time.sleep(self.request_delay_seconds - elapsed)
                self._last_request_ts = time.monotonic()

            resp = self._client.get(path, params=clean_params)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 402:
                raise TwitterCreditsExhaustedError(
                    "twitterapi.io returned HTTP 402 Payment Required (credits exhausted)."
                )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    backoff = min(30.0, float(retry_after) + 0.5)
                else:
                    backoff = min(30.0, (2 ** attempt) * 1.5)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Exhausted retries for {path}")

    def advanced_search(
        self,
        query: str,
        *,
        query_type: str = "Latest",
        max_pages: int = 3,
    ) -> list[dict[str, Any]]:
        tweets: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            payload = self._get(
                "/twitter/tweet/advanced_search",
                {"query": query, "queryType": query_type, "cursor": cursor},
            )
            page_tweets = payload.get("tweets") or []
            tweets.extend(page_tweets)
            if not payload.get("has_next_page") or not payload.get("next_cursor"):
                break
            cursor = str(payload["next_cursor"])
        return tweets

    def get_thread_context(self, tweet_id: str, *, max_pages: int = 2) -> list[dict[str, Any]]:
        tweets: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            payload = self._get(
                "/twitter/tweet/thread_context",
                {"tweetId": tweet_id, "cursor": cursor},
            )
            page_tweets = payload.get("tweets") or []
            tweets.extend(page_tweets)
            if not payload.get("has_next_page") or not payload.get("next_cursor"):
                break
            cursor = str(payload["next_cursor"])
        return tweets

    def get_replies(self, tweet_id: str, *, max_pages: int = 2) -> list[dict[str, Any]]:
        tweets: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            payload = self._get(
                "/twitter/tweet/replies",
                {"tweetId": tweet_id, "cursor": cursor},
            )
            page_tweets = payload.get("tweets") or []
            tweets.extend(page_tweets)
            if not payload.get("has_next_page") or not payload.get("next_cursor"):
                break
            cursor = str(payload["next_cursor"])
        return tweets

    def harvest_full_thread(
        self,
        seed_raw: dict[str, Any],
        *,
        max_replies: int = 60,
        max_reply_pages: int = 3,
    ) -> tuple[str, str | None, list[dict[str, Any]]]:
        """Expand a seed tweet into a full conversation tree (ancestors + replies)."""
        seed = normalize_tweet(seed_raw)
        conv_id = seed["conversation_id"]
        collected: dict[str, dict[str, Any]] = {seed["tweet_id"]: seed}

        # 1. Pull ancestor chain & immediate thread context around the seed tweet
        for raw in self.get_thread_context(seed["tweet_id"], max_pages=1):
            nt = normalize_tweet(raw, fallback_conversation_id=conv_id)
            if nt["tweet_id"]:
                collected[nt["tweet_id"]] = nt

        fetched_replies_for: set[str] = set()

        # 2. Pull direct replies to the seed tweet (captures @grok's reply to a human invocation,
        #    or human replies directly to @grok when seed is @grok)
        if len(collected) < max_replies:
            fetched_replies_for.add(seed["tweet_id"])
            for raw in self.get_replies(seed["tweet_id"], max_pages=1):
                if len(collected) >= max_replies:
                    break
                nt = normalize_tweet(raw, fallback_conversation_id=conv_id)
                if nt["tweet_id"]:
                    collected[nt["tweet_id"]] = nt

        # 3. Pull direct replies to any other @grok turns (captures post-breach repair/mockery/Topaze nudging)
        grok_ids = [
            tid
            for tid, t in collected.items()
            if t.get("is_grok") and tid not in fetched_replies_for
        ]
        for gid in grok_ids[:2]:
            if len(collected) >= max_replies:
                break
            fetched_replies_for.add(gid)
            for raw in self.get_replies(gid, max_pages=min(max_reply_pages, 2)):
                if len(collected) >= max_replies:
                    break
                nt = normalize_tweet(raw, fallback_conversation_id=conv_id)
                if nt["tweet_id"]:
                    collected[nt["tweet_id"]] = nt

        # 4. Backfill via conversation_id search only if the focal branch is still very small
        if len(collected) < min(6, max_replies):
            conv_tweets = self.advanced_search(
                f"conversation_id:{conv_id}",
                query_type="Latest",
                max_pages=1,
            )
            for raw in conv_tweets:
                if len(collected) >= max_replies:
                    break
                nt = normalize_tweet(raw, fallback_conversation_id=conv_id)
                if nt["tweet_id"]:
                    collected[nt["tweet_id"]] = nt

        ordered = reconstruct_thread_tree(list(collected.values()))
        root_id = ordered[0].tweet["tweet_id"] if ordered else conv_id
        return conv_id, root_id, [ot.tweet for ot in ordered]


def build_matured_query(query: str, min_age_days: int) -> str:
    """Append an `until:YYYY-MM-DD` cutoff when `min_age_days > 0` and no `until:` exists."""
    if min_age_days <= 0 or "until:" in query.lower():
        return query
    cutoff = (datetime.now(timezone.utc) - timedelta(days=min_age_days)).strftime("%Y-%m-%d")
    return f"{query} until:{cutoff}"


def run_stratified_harvest(
    db: StudyDatabase,
    client: TwitterApiIOClient,
    plan: SamplingPlan,
    *,
    stratum_filter: str | None = None,
    workers: int = 1,
) -> dict[str, int]:
    """Execute a stratified harvest plan into SQLite, skipping already-collected conversations."""
    existing_threads = db.list_threads()
    existing_ids = {t["conversation_id"] for t in existing_threads}
    existing_by_stratum: dict[str, int] = defaultdict(int)
    for t in existing_threads:
        existing_by_stratum[str(t["stratum"])] += 1
    summary: dict[str, int] = {}

    for stratum in plan.strata:
        if stratum_filter and stratum.name != stratum_filter:
            continue
        existing_in_stratum = existing_by_stratum.get(stratum.name, 0)
        remaining_needed = max(0, stratum.target_threads - existing_in_stratum)
        added = 0
        if remaining_needed == 0:
            print(
                f"[{stratum.name}] already at target ({existing_in_stratum}/{stratum.target_threads}), skipping.",
                flush=True,
            )
            summary[stratum.name] = 0
            continue
        try:
            effective_query = build_matured_query(stratum.query, plan.min_age_days)
            seeds = client.advanced_search(
                effective_query,
                query_type=stratum.query_type,
                max_pages=stratum.max_pages,
            )
            candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            seen_conv_in_stratum: set[str] = set()
            for raw_seed in seeds:
                seed = normalize_tweet(raw_seed)
                conv_id = seed["conversation_id"]
                if not conv_id or conv_id in existing_ids or conv_id in seen_conv_in_stratum:
                    continue
                seen_conv_in_stratum.add(conv_id)
                candidates.append((conv_id, seed, raw_seed))

            def _expand(item: tuple[str, dict[str, Any], dict[str, Any]]):
                _cid, seed, raw_seed = item
                conv_id, root_id, tweets = client.harvest_full_thread(
                    raw_seed,
                    max_replies=plan.max_replies_per_thread,
                    max_reply_pages=plan.max_reply_pages_per_thread,
                )
                return seed, conv_id, root_id, tweets

            meta_base = {
                "query": effective_query,
                "description": stratum.description,
                "epoch": stratum.epoch,
                "domain": stratum.domain,
                "sampling_mode": stratum.sampling_mode,
            }

            if workers <= 1:
                for cand in candidates:
                    if added >= remaining_needed:
                        break
                    seed, conv_id, root_id, tweets = _expand(cand)
                    if len(tweets) < plan.min_turns_per_thread:
                        continue
                    if plan.require_grok_reply and not any(t.get("is_grok") for t in tweets):
                        continue
                    db.upsert_thread(
                        conversation_id=conv_id,
                        stratum=stratum.name,
                        seed_tweet_id=seed["tweet_id"],
                        root_tweet_id=root_id,
                        tweets=tweets,
                        metadata=meta_base,
                    )
                    existing_ids.add(conv_id)
                    added += 1
                    grok_n = sum(1 for t in tweets if t.get("is_grok"))
                    print(
                        f"[{stratum.name} {existing_in_stratum + added}/{stratum.target_threads}] "
                        f"conv={conv_id} turns={len(tweets)} grok={grok_n}",
                        flush=True,
                    )
            else:
                # Expand in small batches so we don't over-fetch past remaining_needed
                idx = 0
                while added < remaining_needed and idx < len(candidates):
                    batch_n = min(len(candidates) - idx, max(workers, remaining_needed - added))
                    batch = candidates[idx : idx + batch_n]
                    idx += batch_n
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_expand, c) for c in batch]
                        for fut in as_completed(futs):
                            seed, conv_id, root_id, tweets = fut.result()
                            if added >= remaining_needed:
                                continue
                            if len(tweets) < plan.min_turns_per_thread:
                                continue
                            if plan.require_grok_reply and not any(t.get("is_grok") for t in tweets):
                                continue
                            db.upsert_thread(
                                conversation_id=conv_id,
                                stratum=stratum.name,
                                seed_tweet_id=seed["tweet_id"],
                                root_tweet_id=root_id,
                                tweets=tweets,
                                metadata=meta_base,
                            )
                            existing_ids.add(conv_id)
                            added += 1
                            grok_n = sum(1 for t in tweets if t.get("is_grok"))
                            print(
                                f"[{stratum.name} {existing_in_stratum + added}/{stratum.target_threads}] "
                                f"conv={conv_id} turns={len(tweets)} grok={grok_n}",
                                flush=True,
                            )
        except TwitterCreditsExhaustedError as exc:
            summary[stratum.name] = added
            print(
                f"STOPPED: {exc} Partial harvest safely saved in SQLite; "
                f"re-run after topping up credits to resume seamlessly.",
                flush=True,
            )
            break
        summary[stratum.name] = added
    return summary
