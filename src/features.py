import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder


DAY_MS = 24 * 60 * 60 * 1000

# Define your other constants

WINDOW_DAYS = (7, 14)

EVENT_PAGES = {
    "songs": "NextSong",
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "downgrade_requests": "Submit Downgrade",
    "upgrade_requests": "Submit Upgrade"
}
FEATURE_COLUMNS = [
    "userId",
    "ts",
    "page",
    "sessionId",
    "level",
    "gender",
    "registration",
    "userAgent",
    "length",
    "song"
]


def to_ms(cutoff):
    return int(pd.Timestamp(cutoff).tz_localize("UTC").timestamp() * 1000)


def build_user_features(events, cutoff, user_ids, window_days=(7, 14)):
    """Compute past-only features for users at a given cutoff."""

    t = to_ms(cutoff)
    user_index = pd.Index(user_ids, name="userId")

    if not user_index.is_unique:
        raise ValueError("user_ids must contain unique users.")

    if any(w <= 0 for w in window_days):
        raise ValueError("Lookback windows must be positive.")

    features = pd.DataFrame(index=user_index)

    # Keep only events occurring before the cutoff
    past = events.loc[
        events["ts"].lt(t) & events["userId"].isin(user_index),
        FEATURE_COLUMNS
    ].copy()

    # 1. User history and inactivity

    times = past.groupby("userId")["ts"]

    first_event = times.min()
    last_event = times.max()

    features["days_since_first_event"] = (
        (t - first_event.reindex(user_index)) / DAY_MS
    )

    features["days_since_last_event"] = (
        (t - last_event.reindex(user_index)) / DAY_MS
    )

    # 2. Latest known user information

    latest_rows = (
        past.sort_values("ts")
        .drop_duplicates("userId", keep="last")
        .set_index("userId")
        .reindex(user_index)
    )

    # Subscription and gender
    features["is_paid"] = (
        latest_rows["level"].map({"paid": 1, "free": 0})
    )

    features["is_male"] = (
        latest_rows["gender"].map({"M": 1, "F": 0})
    )

    # Account age
    registered_at = pd.to_datetime(
        latest_rows["registration"],
        unit="ms",
        errors="coerce",
        utc=True
    )

    cutoff_date = pd.to_datetime(cutoff, utc=True)

    features["account_age_days"] = (
        (cutoff_date - registered_at).dt.total_seconds()
        / (24 * 60 * 60)
    )

    # OS and browser extraction
    user_agent = latest_rows["userAgent"]

    features["os"] = (
        user_agent.str.extract(r"\(([^;)]+)")[0]
        .str.replace(r"Windows.*", "Windows", regex=True)
    )

    features["browser"] = (
        user_agent.str.extract(r"(Chrome|Firefox|Safari|Edge|Opera)")[0]
    )

    # One-Hot Encoding of OS and browser
    for col in ["os", "browser"]:
        dummies = pd.get_dummies(
            features[col],
            prefix=col,
            dtype=int
        )

        features = pd.concat([features, dummies], axis=1)

    # Remove original categorical columns
    features.drop(columns=["os", "browser"], inplace=True)

    # Device rank
    features["deviceRank"] = 4

    features.loc[
        user_agent.str.contains("Windows", case=False, na=False),
        "deviceRank"
    ] = 1

    features.loc[
        user_agent.str.contains("Macintosh", case=False, na=False),
        "deviceRank"
    ] = 2

    features.loc[
        user_agent.str.contains("iPhone|iPad", case=False, na=False),
        "deviceRank"
    ] = 3

    # 3. Historical activity features

    # Song events
    songs_history = past[past["page"] == "NextSong"]

    song_times = songs_history.groupby("userId")["ts"]

    first_song = song_times.min().reindex(user_index)
    last_song = song_times.max().reindex(user_index)

    first_song_date = pd.to_datetime(
        first_song, unit="ms", errors="coerce", utc=True
    )

    last_song_date = pd.to_datetime(
        last_song, unit="ms", errors="coerce", utc=True
    )

    # Time between registration and first song
    features["firstUseDay"] = (
        (first_song_date - registered_at).dt.total_seconds()
        / (24 * 60 * 60)
    )

    # Time between first and last song
    features["spanUseDay"] = (
        (last_song - first_song) / DAY_MS
    )

    # Time between registration and last song
    features["totDay"] = (
        (last_song_date - registered_at).dt.total_seconds()
        / (24 * 60 * 60)
    )

    # Historical sessions and events
    features["totUseSession"] = (
        past.groupby("userId")["sessionId"]
        .nunique().reindex(user_index, fill_value=0)
    )

    features["totLogs"] = (
        past.groupby("userId")
        .size().reindex(user_index, fill_value=0)
    )

    features["totNextSong"] = (
        songs_history.groupby("userId")
        .size().reindex(user_index, fill_value=0)
    )

    # Historical interactions
    for name, page in {
        "totThumbsUp": "Thumbs Up",
        "totThumbsDown": "Thumbs Down",
        "totAddPlaylist": "Add to Playlist",
        "totAddFriend": "Add Friend"
    }.items():

        features[name] = (
            past[past["page"] == page]
            .groupby("userId")
            .size()
            .reindex(user_index, fill_value=0)
        )

    features["actsAll"] = (
        features["totThumbsUp"]
        + features["totThumbsDown"]
        + features["totAddPlaylist"]
        + features["totAddFriend"]
    )

    features["actsPartition"] = (
        features["totThumbsUp"]
        + features["totAddPlaylist"]
        + features["totAddFriend"]
    )

    # Historical proportion of paid events
    features["paidScale"] = (
        (past["level"] == "paid")
        .groupby(past["userId"])
        .mean()
        .reindex(user_index)
    )

    # 4. Listening duration and session statistics

    total_length = (
        songs_history.groupby("userId")["length"]
        .sum().reindex(user_index, fill_value=0)
    )

    features["totUseLength"] = total_length

    features["avgUseMinute"] = (
        total_length / 60
        / features["totUseSession"].replace(0, np.nan)
    )

    features["avgLogsDay"] = (
        features["totLogs"]
        / features["totDay"].replace(0, np.nan)
    )

    # Calculate session statistics
    session_stats = (
        past.groupby(["userId", "sessionId"])
        .agg(
            session_length=("length", "sum"),
            errors=("page", lambda x: (x == "Error").sum()),
            adverts=("page", lambda x: (x == "Roll Advert").sum())
        )
    )

    session_length = session_stats["session_length"].groupby(
        level=0
    ).std().reindex(user_index)

    features["stdUseMinute"] = session_length / 60

    features["maxError"] = (
        session_stats["errors"].groupby(level=0)
        .max().reindex(user_index, fill_value=0)
    )

    features["maxAdvert"] = (
        session_stats["adverts"].groupby(level=0)
        .max().reindex(user_index, fill_value=0)
    )

    features["sessFluctuation"] = (
        session_length
        / total_length.replace(0, np.nan)
        * features["totUseSession"]
    )

    # 5. Recent behavioral features

    EVENT_PAGES = {
        "songs": "NextSong",
        "thumbs_up": "Thumbs Up",
        "thumbs_down": "Thumbs Down",
        "downgrade_requests": "Submit Downgrade",
        "upgrade_requests": "Submit Upgrade"
    }

    for days in window_days:

        recent = past.loc[
            past["ts"].ge(t - days * DAY_MS),
            ["userId", "page", "sessionId"]
        ]

        page_counts = (
            recent.groupby(["userId", "page"])
            .size()
            .unstack(fill_value=0)
            .reindex(
                index=user_index,
                columns=list(EVENT_PAGES.values()),
                fill_value=0
            )
        )

        features[f"events_{days}d"] = (
            recent.groupby("userId")
            .size().reindex(user_index, fill_value=0)
        )

        features[f"sessions_{days}d"] = (
            recent.groupby("userId")["sessionId"]
            .nunique().reindex(user_index, fill_value=0)
        )

        for name, page in EVENT_PAGES.items():
            features[f"{name}_{days}d"] = page_counts[page]

        songs = features[f"songs_{days}d"]
        likes = features[f"thumbs_up_{days}d"]
        dislikes = features[f"thumbs_down_{days}d"]

        features[f"has_thumbs_down_{days}d"] = (
            (dislikes > 0).astype("int8")
        )

        features[f"thumbs_down_per_100_songs_{days}d"] = (
            100 * dislikes.div(songs.replace(0, np.nan))
        )

        features[f"thumbs_up_per_100_songs_{days}d"] = (
            100 * likes.div(songs.replace(0, np.nan))
        )

    # 6. Restore userId and cutoff

    result = features.reset_index()
    result.insert(1, "cutoff", str(pd.Timestamp(cutoff).date()))

    return result


# Kaggle prediction cutoff
TEST_CUTOFF = "2018-11-20"

# Last date covered by the observed event history
OBSERVATION_END = "2018-11-20"


def build_user_status(events):
    """Identify first observation and first cancellation per user."""

    first_seen = events.groupby("userId")["ts"].min()

    cancellations = events.loc[
        events["page"] == "Cancellation Confirmation"
    ]

    first_cancellation = (
        cancellations.groupby("userId")["ts"].min()
    )

    user_status = pd.DataFrame({
        "first_seen_ts": first_seen,
        "first_cancel_ts": first_cancellation
    })

    return user_status


def build_cutoff_targets(user_status, cutoff, horizon_days=10):
    """Build the churn target for eligible users at one cutoff."""

    t = to_ms(cutoff)
    horizon_end = t + horizon_days * DAY_MS

    # Ensure the full prediction horizon is observable
    if horizon_end > to_ms(OBSERVATION_END):
        raise ValueError(
            f"Cannot determine the full churn horizon for {cutoff}."
        )

    # Users already observed and not yet cancelled
    eligible = user_status.loc[
        (user_status["first_seen_ts"] < t)
        & (
            user_status["first_cancel_ts"].isna()
            | (user_status["first_cancel_ts"] >= t)
        )
    ].copy()

    # Did the user cancel within the next horizon_days?
    eligible["churn_10d"] = (
        (eligible["first_cancel_ts"] >= t)
        & (eligible["first_cancel_ts"] < horizon_end)
    ).astype(int)

    result = eligible[["churn_10d"]].reset_index()
    result.insert(1, "cutoff", cutoff)

    return result

