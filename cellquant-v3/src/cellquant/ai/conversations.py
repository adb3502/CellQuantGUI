"""Conversations, in engine memory only, keyed by (login, conversation id).

Dropped on sign-out, when another login uses the assistant in this engine,
after two hours idle, and on engine exit. Nothing is written to disk.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field

from cellquant.ai.config import LIMITS
from cellquant.ai.providers.base import Transcript
from cellquant.api.schemas.ai import Proposal

IDLE_DROP_S = 7200


@dataclass
class Conversation:
    id: str
    user_id: int
    transcript: Transcript = field(default_factory=list)
    user_turns: int = 0
    last_used: float = field(default_factory=time.monotonic)
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    proposals: dict[str, Proposal] = field(default_factory=dict)
    busy: bool = False  # a turn is running


class ConversationBusy(Exception):
    """This conversation (``same=True``) or another of this login is answering."""

    def __init__(self, same: bool):
        super().__init__("busy")
        self.same = same


class ConversationStore:
    def __init__(self):
        self._items: dict[tuple[int, str], Conversation] = {}
        self._lock = threading.Lock()

    def claim(self, user_id: int, conv_id: str | None) -> tuple[Conversation, bool] | None:
        """Mark a conversation as answering, atomically: the existing one, or a
        new one when ``conv_id`` is None. ``(conversation, created)``; None if
        ``conv_id`` is unknown. Raises ``ConversationBusy`` when a turn of this
        login is already running in this engine."""
        with self._lock:
            mine = [c for (uid, _), c in self._items.items() if uid == user_id]
            running = [c for c in mine if c.busy]
            if running:
                raise ConversationBusy(same=conv_id is not None and running[0].id == conv_id)
            created = conv_id is None
            if created:
                idle = sorted(mine, key=lambda c: c.last_used)
                while len(idle) >= LIMITS.max_conversations_per_login:
                    old = idle.pop(0)
                    self._drop([(user_id, old.id)])
                conv = Conversation(id=uuid.uuid4().hex, user_id=user_id)
                self._items[(user_id, conv.id)] = conv
            else:
                conv = self._items.get((user_id, conv_id))
                if conv is None:
                    return None
            conv.busy = True
            conv.cancel = asyncio.Event()
            conv.last_used = time.monotonic()
            return conv, created

    def release(self, conv: Conversation, forget: bool = False) -> None:
        with self._lock:
            conv.busy = False
            conv.last_used = time.monotonic()
            if forget:
                self._items.pop((conv.user_id, conv.id), None)

    def get(self, user_id: int, conv_id: str) -> Conversation | None:
        with self._lock:
            return self._items.get((user_id, conv_id))

    def create(self, user_id: int) -> Conversation:
        conv = Conversation(id=uuid.uuid4().hex, user_id=user_id)
        with self._lock:
            self._items[(user_id, conv.id)] = conv
        return conv

    def _drop(self, keys) -> None:
        for key in keys:
            conv = self._items.pop(key, None)
            if conv is not None:
                conv.cancel.set()  # a running turn stops

    def drop(self, user_id: int, conv_id: str) -> bool:
        with self._lock:
            found = (user_id, conv_id) in self._items
            self._drop([(user_id, conv_id)])
        return found

    def drop_user(self, user_id: int) -> None:
        with self._lock:
            self._drop([k for k in self._items if k[0] == user_id])

    def drop_all_except(self, user_id: int) -> None:
        with self._lock:
            self._drop([k for k in self._items if k[0] != user_id])

    def prune_idle(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._drop([k for k, c in self._items.items() if not c.busy and now - c.last_used > IDLE_DROP_S])

    def find_proposal(self, user_id: int, proposal_id: str) -> tuple[Conversation, Proposal] | None:
        with self._lock:
            for (uid, _), conv in self._items.items():
                if uid == user_id and proposal_id in conv.proposals:
                    return conv, conv.proposals[proposal_id]
        return None

    def clear(self) -> None:
        with self._lock:
            self._drop(list(self._items))


STORE = ConversationStore()
