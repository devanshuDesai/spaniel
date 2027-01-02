"""Spaniel runs editable video questions locally. See docs/python.md for examples."""
from spaniel.async_client import AsyncClient, AsyncFrameStream, AsyncWatch
from spaniel.client import Client, FrameStream, Watch, connect, watch
from spaniel.remote import Remote, RemoteError, RemoteStream
from vqcore.api import Counts, Event, Filter, Kind, Question, Result, Value
from vqcore.intervals import IntervalRevision
from vqcore.settings import Settings
from vqengine.recall import ask, history

__all__ = [
    "AsyncClient", "AsyncFrameStream", "AsyncWatch", "Client", "Counts", "Event", "Filter", "FrameStream", "IntervalRevision", "Kind", "Question", "Remote", "RemoteError", "RemoteStream", "Result", "Settings",
    "Value", "Watch", "ask", "connect", "history", "watch",
]
