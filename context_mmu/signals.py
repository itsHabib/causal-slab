"""Bounded latest changes for one host-defined signal and audience."""
from collections import OrderedDict
from dataclasses import dataclass
import json
from threading import Lock


@dataclass(frozen=True, slots=True)
class Delivery:
    prompt: str
    cursor: int
    pending: bool


class ResyncRequired(Exception):
    """Discard the old projection and take a fresh authorized baseline."""


class Signal:
    """A single topic, projection and fixed audience, owned by the trusted app.

    Supply only independently visible, current projected strings. The app
    owns the source of truth, reader authentication and durable cursors.
    """

    def __init__(self, readers, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("positive capacity required")
        if type(readers) is not frozenset or not readers or any(
                type(r) is not str or not r for r in readers):
            raise ValueError("expected a nonempty frozen set of readers")
        self._readers = readers
        self._capacity = capacity
        self._latest = OrderedDict()
        self._tail = self._lost = 0
        self._lock = Lock()

    def _authorize(self, reader):
        if type(reader) is not str or reader not in self._readers:
            raise PermissionError("not authorized")

    def cursor(self, reader):
        """Start following future changes. Does not load initial state."""
        self._authorize(reader)
        with self._lock:
            return self._tail

    def change(self, key, before, after):
        """Called in commit order with the host's old and new projections.

        None represents absence. A deletion invalidates outstanding cursors.
        """
        if type(key) is not str or not key or any(
                x is not None and type(x) is not str for x in (before, after)):
            raise ValueError("expected a key and string projections or None")
        if before == after:
            return
        if after is None:
            self.invalidate()
            return
        line = json.dumps([key, after], ensure_ascii=False) + "\n"
        size = len(line.encode("utf-8"))
        with self._lock:
            self._tail += 1
            self._latest[key] = self._tail, line, size
            self._latest.move_to_end(key)
            if len(self._latest) > self._capacity:
                _, (seq, _, _) = self._latest.popitem(last=False)
                self._lost = seq

    def invalidate(self):
        """Force a fresh baseline after a deletion or evidence change."""
        with self._lock:
            self._tail += 1
            self._lost = self._tail
            self._latest.clear()

    def read(self, reader, cursor, budget):
        """Advance the caller's private cursor only after successful use."""
        self._authorize(reader)
        if type(cursor) is not int or type(budget) is not int or budget < 0:
            raise ValueError("expected integer cursor and nonnegative byte budget")
        with self._lock:
            if not self._lost <= cursor <= self._tail:
                raise ResyncRequired
            if cursor == self._tail:
                return Delivery("", cursor, False)
            delta = []
            for row in reversed(self._latest.values()):
                if row[0] <= cursor:
                    break
                delta.append(row)
            tail = self._tail
        parts = []
        for seq, line, size in reversed(delta):
            if size > budget:
                break
            parts.append(line)
            cursor = seq
            budget -= size
        return Delivery("".join(parts), cursor, cursor < tail)
