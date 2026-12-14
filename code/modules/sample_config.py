"""Dates and participant-inclusion rules shared by the notebooks."""

from __future__ import annotations

import pandas as pd

# Normalize to midnight so every time-window boundary is a whole local date.
EVENT_DATE = pd.Timestamp("2022-02-24").normalize()
# Alternative intervention dates end here; their post-windows may extend beyond it.
END_DATE = pd.Timestamp("2025-06-01").normalize()
# The main ITS uses six months of daily coverage on either side of the event.
PRE_WINDOW = 180
POST_WINDOW = 180

# Inclusion depends only on the pre-event period, never on post-event activity.
MIN_ACTIVITIES_PER_PERIOD = 10  # Required records in each qualifying 30-day block.
MIN_ACTIVE_PERIODS = 6         # Number of blocks that must reach the threshold.
ACTIVITY_PERIODS_PER_SIDE = 6  # Six PRE-event blocks; the old name is kept for imports.
ACTIVITY_PERIOD_DAYS = 30      # Fixed-length blocks, not calendar months.
SENT_ACTIVITY_TYPES = ("text_messages", "audio_messages")


def qualifies_activity_coverage(datetimes, event_date=EVENT_DATE, *,
    min_activities=MIN_ACTIVITIES_PER_PERIOD, min_active_periods=MIN_ACTIVE_PERIODS,
    periods_per_side=ACTIVITY_PERIODS_PER_SIDE, period_days=ACTIVITY_PERIOD_DAYS):
    """Does this participant have enough records in every required pre-event block?"""
    event_date = pd.Timestamp(event_date).normalize()
    # Invalid timestamps cannot contribute to any block.
    dt = pd.to_datetime(datetimes, errors="coerce").dropna()
    if dt.empty:
        return False
    period = pd.Timedelta(days=period_days)
    pre_counts = []
    # Work backward: [-30, 0), [-60, -30), ... relative to event midnight.
    for i in range(periods_per_side):
        pre_end = event_date - i * period
        pre_start = pre_end - period
        # Include the left boundary and exclude the right, avoiding double counting.
        pre_counts.append(((dt >= pre_start) & (dt < pre_end)).sum())
    # Usually all six blocks must qualify, but the arguments permit other thresholds.
    return sum(count >= min_activities for count in pre_counts) >= min_active_periods


def donor_id_map(overview):
    """Look up the donor's sender ID from each donation ID."""
    mapped = overview[["donation_id", "final_donor_id"]].copy()
    # Match the string representation used when filtering messages below.
    mapped["donation_id"] = mapped["donation_id"].astype(str)
    mapped["final_donor_id"] = mapped["final_donor_id"].astype(str)
    # One lookup value per donation; repeated overview rows use the first mapping.
    return mapped.drop_duplicates("donation_id").set_index("donation_id")["final_donor_id"]


def keep_sent_messages(df, donor_map):
    """Keep rows sent by the person who donated the conversation."""
    donation_id = df["donation_id"].astype(str)
    sender_id = df["sender_id"].astype(str)
    # Map every row to its donor, then compare that donor with the row's sender.
    return df.loc[sender_id == donation_id.map(donor_map)].copy()


def qualifying_activity_ids(activity_data, event_date=EVENT_DATE):
    """Return the IDs of participants who pass the pre-event coverage check."""
    qualifying = []
    # The caller decides what a record represents: sent messages or feature activity.
    for donation_id, group in activity_data.groupby("donation_id", sort=False):
        if qualifies_activity_coverage(group["datetime"], event_date=event_date):
            qualifying.append(donation_id)
    # An Index supports the intersections used to combine the two eligibility rules.
    return pd.Index(qualifying)
