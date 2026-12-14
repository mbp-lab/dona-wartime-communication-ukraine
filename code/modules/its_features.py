"""Build the ten measures reported in the paper."""

from pathlib import Path

import pandas as pd

from .sample_config import SENT_ACTIVITY_TYPES, keep_sent_messages

# One shared list controls analysis, the window sweep, plots, and corrected tests.
# Names describe the underlying records, not the later standardization or ITS fit.
FEATURE_GROUPS = {
    "Intensity": ["sent_messages", "sent_word_count", "reactions",
        "sent_words_per_message", "private_activity_share"],
    "Temporal": ["own_weekly_active_hours", "own_nighttime_activity_share"],
    "Network": ["weekly_active_chats", "own_top5_word_share", "group_chat_word_share"]}
FINAL_ITS_FEATURES = [feature for group in FEATURE_GROUPS.values() for feature in group]
# These measures need Instagram public/group activity absent from the German export.
UA_ONLY_ITS_FEATURES = {"reactions", "group_chat_word_share", "private_activity_share"}
# Exclude German features with undefined participant-level inference in the saved analysis.
# Keep these measures for Ukraine; this is a sample-specific reporting decision.
DE_EXCLUDED_FEATURES = UA_ONLY_ITS_FEATURES | {
    "own_top5_word_share", "own_nighttime_activity_share", "weekly_active_chats"}


def features_for_sample(sample, features=None):
    """Return the final measures available for this sample."""
    # Supplying a subset is useful for a single plot; the default is the full paper list.
    features = FINAL_ITS_FEATURES if features is None else features
    # Fail on an obsolete name rather than silently reporting a different measure.
    unknown = set(features) - set(FINAL_ITS_FEATURES)
    if unknown:
        raise ValueError(f"Not a final-analysis feature: {sorted(unknown)}")
    return [f for f in features if sample == "ua" or f not in DE_EXCLUDED_FEATURES]


def _read(path, usecols):
    """Read the needed columns and discard records with unusable dates."""
    # Loading only IDs, timestamps, and required values avoids loading message text.
    try:
        data = pd.read_csv(path, usecols=usecols)
    except ValueError as exc:
        raise ValueError(f"Cannot read {path}; required columns: {', '.join(usecols)}") from exc
    # The preprocessing notebook has already converted timestamps to local time.
    data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce")
    return data.dropna(subset=["datetime"])


def _public_activity(data_dir, sample):
    """Combine the donor's reactions, posts, and comments."""
    frames = []
    # These exports contain actions by the donor, so no sender filter is needed.
    for kind in ["reactions", "posts", "comments"]:
        path = data_dir / sample / f"{kind}_{sample}_clean.csv"
        if path.exists():
            frames.append(_read(path, ["donation_id", "datetime"]))
    # German data have no public activity; retain the expected columns in that case.
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["donation_id", "datetime"])


def _sent_messages(data, donor_map):
    """Keep messages whose known sender is the donor."""
    # String IDs let numeric-looking IDs match their values in the overview workbook.
    sender = data["sender_id"].astype("string")
    donor = data["donation_id"].astype(str).map(donor_map).astype("string")
    if donor.isna().any():
        raise ValueError("Message donation_id has no final_donor_id mapping in the overview")
    # A missing sender cannot be classified as a sent message.
    return data.loc[(sender.notna() & sender.eq(donor)).fillna(False)].copy()


def _message_activity(data_dir, sample, donor_map):
    """Combine sent text and audio messages."""
    frames = []
    for kind in SENT_ACTIVITY_TYPES:
        path = data_dir / sample / f"{kind}_{sample}_clean.csv"
        # WhatsApp exports in this project contain only text messages.
        if path.exists():
            data = _read(path, ["donation_id", "sender_id", "datetime"])
            frames.append(_sent_messages(data, donor_map))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({
        "donation_id": pd.Series(dtype=str), "sender_id": pd.Series(dtype=str),
        "datetime": pd.Series(dtype="datetime64[ns]")})


def _own_activity(data_dir, sample, donor_map):
    """Combine sent messages with the donor's public actions."""
    frames = []
    for kind in SENT_ACTIVITY_TYPES:
        path = data_dir / sample / f"{kind}_{sample}_clean.csv"
        if path.exists():
            activity = _read(path, ["donation_id", "sender_id", "datetime"])
            frames.append(keep_sent_messages(activity, donor_map)[["donation_id", "datetime"]])
    public = _public_activity(data_dir, sample)
    if not public.empty:
        frames.append(public)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["donation_id", "datetime"])


def build_its_feature(feature, sample, data_dir, donor_map, all_sent_activity,
    time_unit="W-WED"):
    """Return feature records, the value column, weekly aggregation, and eligibility records."""
    # Reject removed variants such as overall or received word counts.
    if feature not in features_for_sample(sample):
        raise ValueError(f"{feature} is not a final-analysis feature for {sample}")
    data_dir = Path(data_dir)
    # None means count rows; sum/mean selects how numeric values become weekly values.
    value_col, value_agg, feature_activity = None, "sum", None

    if feature == "sent_messages":
        # One row is one sent text/audio message; the sampling helper counts the rows.
        data = _message_activity(data_dir, sample, donor_map)

    elif feature in {"sent_word_count", "sent_words_per_message"}:
        data = _read(data_dir / sample / f"text_messages_{sample}_clean.csv",
            ["donation_id", "sender_id", "datetime", "word_count"])
        data = _sent_messages(data, donor_map)
        # Preserve the analysis convention: invalid or negative word counts become zero.
        data["word_count"] = pd.to_numeric(data["word_count"], errors="coerce").clip(lower=0).fillna(0)
        value_col = "word_count"
        # Totals add words; message length averages words across sent text messages.
        value_agg = "sum" if feature == "sent_word_count" else "mean"

    elif feature == "reactions":
        # Each exported reaction is one action, counted in its local-time week.
        data = _read(data_dir / sample / f"reactions_{sample}_clean.csv", ["donation_id", "datetime"])

    elif feature == "own_weekly_active_hours":
        # Includes sent messages AND public actions, not received messages.
        data = _own_activity(data_dir, sample, donor_map)
        data["hour_bin"] = data["datetime"].dt.floor("h")
        # Multiple actions in the same dated hour count once for this donor.
        data = data.drop_duplicates(["donation_id", "hour_bin"]).drop(columns="hour_bin")

    elif feature == "weekly_active_chats":
        frames = []
        sources = SENT_ACTIVITY_TYPES if sample == "ua" else ("text_messages",)
        for kind in sources:
            path = data_dir / sample / f"{kind}_{sample}_clean.csv"
            if path.exists():
                frames.append(_read(path, ["donation_id", "conversation_id", "datetime"]))
        # Either sent or received activity makes a chat active, as in the final analysis.
        data = pd.concat(frames, ignore_index=True)
        data["week"] = data["datetime"].dt.to_period(time_unit)
        # Text and audio in the same donor/chat/week are counted only once.
        data = data.drop_duplicates(["donation_id", "conversation_id", "week"]).drop(columns="week")

    elif feature in {"own_top5_word_share", "group_chat_word_share"}:
        data = _read(data_dir / sample / f"text_messages_{sample}_clean.csv",
            ["donation_id", "conversation_id", "sender_id", "datetime", "word_count"])
        data = data.dropna(subset=["conversation_id"])
        if feature == "own_top5_word_share":
            data = _sent_messages(data, donor_map)
        # Group-chat share deliberately uses exchanged words, including received words.
        data["word_count"] = pd.to_numeric(data["word_count"], errors="coerce").clip(lower=0).fillna(0)
        data["week"] = data["datetime"].dt.to_period(time_unit)
        # Eligibility is based on the underlying messages, before reducing them to shares.
        feature_activity = data[["donation_id", "datetime"]].copy()
        if feature == "own_top5_word_share":
            chat = data.groupby(["donation_id", "week", "conversation_id"])["word_count"].sum().reset_index()
            total = chat.groupby(["donation_id", "week"])["word_count"].sum()
            # Rank chats separately for every donor-week and retain its five largest.
            top = (chat.sort_values("word_count", ascending=False)
                .groupby(["donation_id", "week"]).head(5)
                .groupby(["donation_id", "week"])["word_count"].sum())
            out = top / total
        else:
            # A group chat has more than two observed senders over the cleaned donation.
            sender_n = data.groupby(["donation_id", "conversation_id"])["sender_id"].nunique()
            groups = sender_n.loc[sender_n > 2].index
            idx = pd.MultiIndex.from_frame(data[["donation_id", "conversation_id"]])
            total = data.groupby(["donation_id", "week"])["word_count"].sum()
            group_words = data.loc[idx.isin(groups)].groupby(["donation_id", "week"])["word_count"].sum()
            out = group_words.reindex(total.index, fill_value=0) / total
        # Zero total words produce a missing share, not a zero share.
        data = out.rename(feature).reset_index()
        data["datetime"] = data["week"].dt.start_time
        data = data.drop(columns="week")
        value_col, value_agg = feature, "mean"

    elif feature == "private_activity_share":
        private = all_sent_activity.copy()
        public = _public_activity(data_dir, sample)
        # Both kinds of own activity contribute to this feature's coverage check.
        feature_activity = pd.concat([private, public], ignore_index=True)
        private["week"] = private["datetime"].dt.to_period(time_unit)
        public["week"] = public["datetime"].dt.to_period(time_unit)
        a = private.groupby(["donation_id", "week"]).size().rename("private")
        b = public.groupby(["donation_id", "week"]).size().rename("public")
        counts = pd.concat([a, b], axis=1).fillna(0)
        # Numerator: sent text/audio. Denominator: those messages plus public actions.
        data = (counts["private"] / (counts["private"] + counts["public"])).rename(feature).reset_index()
        data["datetime"] = data["week"].dt.start_time
        data = data.drop(columns="week")
        value_col, value_agg = feature, "mean"

    elif feature == "own_nighttime_activity_share":
        # This share includes all own actions, not only messages.
        data = _own_activity(data_dir, sample, donor_map)
        feature_activity = data[["donation_id", "datetime"]].copy()
        hour = data["datetime"].dt.hour
        data[feature] = ((hour >= 0) & (hour < 5)).astype(float)
        # Move the week boundary to Thursday 05:00 to keep the preceding night together.
        data["social_week"] = (data["datetime"] - pd.Timedelta(hours=5)).dt.to_period(time_unit)
        # Averaging a 0/1 flag gives the fraction of actions between midnight and 05:00.
        data = data.groupby(["donation_id", "social_week"])[feature].mean().reset_index()
        data["datetime"] = data["social_week"].dt.start_time + pd.Timedelta(hours=5)
        data = data.drop(columns="social_week")
        value_col, value_agg = feature, "mean"

    # Where no separate eligibility table was needed, use the feature records themselves.
    # For active hours/chats these are activity units; they are not raw message counts.
    if feature_activity is None:
        feature_activity = data[["donation_id", "datetime"]].copy()
    return data, value_col, value_agg, feature_activity
