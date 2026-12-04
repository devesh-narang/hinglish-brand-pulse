"""Collect comments (with timestamps) from brand videos via YouTube Data API v3.

Usage:
    python -m brandpulse.data.youtube --per-brand 8 --max-comments 600

Cost: free. The API gives 10,000 quota units per day. Searching costs 100
units per call and each page of up to 100 comments costs 1 unit, so 5 brands
x 8 videos x 6 pages = about 240 + 500 = 740 units per run.

Terms of service (YouTube API Services Terms + Developer Policies):
* only use an API key that you created yourself, keep it in .env;
* do not publish the raw comments; we keep them in data/ (gitignored) and only
  publish aggregates and model outputs;
* stored API data should be refreshed or deleted within 30 days, so re-run this
  script before a demo instead of keeping old dumps around.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from brandpulse.config import RAW

# Official channel search queries. Channels are resolved at run time so the
# script keeps working if a brand renames its channel.
BRAND_QUERIES = {
    "boAt": "boAt Lifestyle official ad",
    "Mamaearth": "Mamaearth official ad",
    "Zomato": "Zomato ad",
    "Swiggy": "Swiggy ad",
    "Nykaa": "Nykaa official ad",
}


def _client():
    from googleapiclient.discovery import build

    load_dotenv()
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise SystemExit("YOUTUBE_API_KEY is missing. Copy .env.example to .env and add your key.")
    return build("youtube", "v3", developerKey=key, cache_discovery=False)


def find_videos(yt, query: str, n: int) -> list[dict]:
    res = yt.search().list(q=query, part="snippet", type="video", maxResults=n,
                           regionCode="IN", relevanceLanguage="hi", order="relevance").execute()
    return [{"video_id": it["id"]["videoId"], "video_title": it["snippet"]["title"],
             "channel": it["snippet"]["channelTitle"]} for it in res.get("items", [])]


def video_comments(yt, video_id: str, max_comments: int) -> list[dict]:
    out, token = [], None
    while len(out) < max_comments:
        try:
            res = yt.commentThreads().list(part="snippet", videoId=video_id, maxResults=100,
                                           pageToken=token, textFormat="plainText", order="time").execute()
        except Exception as exc:  # comments disabled, private video, quota
            print(f"  skip {video_id}: {exc.__class__.__name__}")
            break
        for it in res.get("items", []):
            s = it["snippet"]["topLevelComment"]["snippet"]
            out.append({"comment_id": it["id"], "video_id": video_id, "text": s["textDisplay"],
                        "published_at": s["publishedAt"], "likes": s.get("likeCount", 0)})
        token = res.get("nextPageToken")
        if not token:
            break
        time.sleep(0.2)
    return out[:max_comments]


def collect(per_brand: int, max_comments: int) -> pd.DataFrame:
    yt = _client()
    rows = []
    for brand, query in BRAND_QUERIES.items():
        videos = find_videos(yt, query, per_brand)
        print(f"{brand}: {len(videos)} videos")
        for v in videos:
            for c in video_comments(yt, v["video_id"], max_comments):
                rows.append({"brand": brand, **v, **c})
    df = pd.DataFrame(rows).drop_duplicates("comment_id")
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["collected_at"] = datetime.now(timezone.utc)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-brand", type=int, default=8)
    ap.add_argument("--max-comments", type=int, default=600)
    args = ap.parse_args()
    df = collect(args.per_brand, args.max_comments)
    out = RAW / "youtube"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"comments_{datetime.now():%Y%m%d}.parquet"
    df.to_parquet(path, index=False)
    print(f"saved {len(df)} comments to {path}")
    print(df.groupby("brand").size())


if __name__ == "__main__":
    main()
