from datetime import datetime, timezone, tzinfo
from zoneinfo import ZoneInfo

import streamlit as st

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def user_tz() -> tzinfo:
    name = None
    try:
        name = st.context.timezone
    except Exception:
        name = None
    if name:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return timezone.utc


def parse_utc(ts) -> datetime:
    dt = datetime.fromisoformat(str(ts))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def to_local(ts, tz: tzinfo | None = None) -> datetime:
    return parse_utc(ts).astimezone(tz or user_tz())


def fmt_local(ts, tz: tzinfo | None = None, fmt: str = TIME_FORMAT) -> str:
    return to_local(ts, tz).strftime(fmt)


def fmt_epoch(epoch: float, tz: tzinfo | None = None, fmt: str = "%H:%M:%S") -> str:
    return datetime.fromtimestamp(epoch, tz or user_tz()).strftime(fmt)
