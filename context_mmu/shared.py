"""One live fact index for many application agents. Trusted host API only."""
from dataclasses import dataclass
import json
from threading import RLock

from .tokenizer import ByteTokenizer
from ._topic import Topic


@dataclass(frozen=True, slots=True)
class Fact:
    key: str
    topic: str
    text: str
    readers: frozenset[str]
    priority: int = 0
    # Key and exact write revision observed when deriving this fact.
    requires: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        if type(self.readers) is not frozenset or not self.readers:
            raise ValueError("provide a nonempty frozenset of authorized readers")
        if type(self.requires) is not tuple or type(self.priority) is not int:
            raise ValueError("invalid dependencies or priority")
        for pair in self.requires:
            if (type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                    or not pair[0] or type(pair[1]) is not int or pair[1] < 1):
                raise ValueError("expected (key, revision)")
        for value in (self.key, self.topic, self.text, *self.readers):
            if type(value) is not str or not value:
                raise ValueError("expected nonempty strings")
            value.encode("utf-8")


@dataclass(frozen=True, slots=True)
class Packet:
    prompt: str
    cost: int
    # Host-only metadata. Never pass the revision counter to the model.
    snapshot: int
    sources: tuple[tuple[str, int], ...]


class SharedContext:
    """One lock protects updates, topic pages and consistent reader batches."""

    def __init__(self):
        self._rows = {}
        self._topics = {}
        self._pages = {}
        self._revision = 0
        self._lock = RLock()

    def publish(self, facts, *, remove=(), expected=None):
        """Publish one atomic batch. References must point to older revisions."""
        batch = tuple(facts)
        removed = tuple(remove)
        if any(type(f) is not Fact for f in batch) or any(type(k) is not str for k in removed):
            raise ValueError("expected facts and string keys")
        changed = {f.key for f in batch} | set(removed)
        if len(changed) != len(batch) + len(removed) or not changed:
            raise ValueError("supply each changed key once")
        with self._lock:
            if expected is not None and (type(expected) is not int or expected != self._revision):
                raise ValueError("stale writer")
            for fact in batch:
                for key, rev in fact.requires:
                    if key in changed or key not in self._rows or self._rows[key][0] != rev:
                        raise ValueError("stale or missing dependency")
            self._revision += 1
            for key in changed:
                old = self._rows.pop(key, None)
                if old:
                    bucket = self._topics[old[1].topic]
                    if old[1].topic in self._pages:
                        self._pages[old[1].topic].remove(old)
                    bucket.remove(key)
                    if not bucket:
                        del self._topics[old[1].topic]
                        self._pages.pop(old[1].topic, None)
            for fact in batch:
                if fact.topic in self._pages:
                    self._pages[fact.topic].insert((self._revision, fact))
                self._rows[fact.key] = self._revision, fact
                self._topics.setdefault(fact.topic, set()).add(fact.key)
            return self._revision

    def current(self, packet):
        """Conservative check before dispatch. Bind packets to this index in the host."""
        with self._lock:
            return packet.snapshot == self._revision

    def broadcast(self, needs, budget):
        """One common prompt. Each request is (reader, required keys, weight).

        The trusted host supplies all participants. Every included row must be
        visible to everyone, including readers whose own requests do not fit.
        Use exact search for small sets and greedy weight per byte otherwise.
        """
        from ._broadcast import pack
        requests = []
        for reader, keys, weight in needs:
            if type(reader) is not str or not reader or type(weight) is not int or weight <= 0:
                raise ValueError("expected a reader and positive integer weight")
            if isinstance(keys, str):
                raise ValueError("expected a collection of keys")
            keys = frozenset(keys)
            if not keys or any(type(k) is not str or not k for k in keys):
                raise ValueError("expected a nonempty collection of string keys")
            requests.append((reader, keys, weight))
        if not requests or type(budget) is not int or budget < 0:
            raise ValueError("supply requests and a nonnegative byte limit")
        audience = {r for r, _, _ in requests}
        pending = [k for _, keys, _ in requests for k in keys]
        rows = {}
        with self._lock:
            snapshot = self._revision
            while pending:
                key = pending.pop()
                row = self._rows.get(key)
                if key not in rows and row and audience <= row[1].readers:
                    rows[key] = row
                    pending.extend(k for k, _ in row[1].requires)
        return pack(requests, rows, budget, snapshot)

    def fanout(self, requests):
        """Return one consistent byte-limited packet per (reader, topics, budget).

        Materialize host iterables before locking. No custom callbacks inside a batch.
        """
        batch = []
        for reader, topics, budget in requests:
            if isinstance(topics, str):
                raise ValueError("supply an iterable of topics")
            batch.append((reader, tuple(topics), budget))
        with self._lock:
            return tuple(self.read(*req) for req in batch)

    def read(self, reader, topics, budget, *, tokenizer=None):
        """Return complete dependency bundles in descending priority order."""
        if type(budget) is not int or budget < 0 or type(reader) is not str:
            raise ValueError("invalid budget or reader")
        if isinstance(topics, str):
            raise ValueError("supply an iterable of topics")
        topics = tuple(topics)
        if any(type(t) is not str for t in topics):
            raise ValueError("expected topic strings")
        codec = ByteTokenizer() if tokenizer is None else tokenizer
        with self._lock:
            snapshot = self._revision
            if not budget:
                return Packet("", 0, snapshot, ())
            if len(topics) == 1 and type(codec) is ByteTokenizer:
                topic = topics[0]
                if topic not in self._topics:
                    return Packet("", 0, snapshot, ())
                if topic not in self._pages:
                    self._pages[topic] = Topic(self._rows[k] for k in self._topics[topic])
                page = self._pages[topic]
                if not page.derived:
                    prompt, cost, refs = page.pack(reader, budget)
                    return Packet(prompt, cost, snapshot, refs)
            roots = set()
            for topic in topics:
                roots.update(self._topics.get(topic, ()))
            rows = {}
            pending = list(roots)
            while pending:
                key = pending.pop()
                if key in rows:
                    continue
                row = self._rows.get(key)
                if row and reader in row[1].readers:
                    rows[key] = row
                    pending.extend(k for k, _ in row[1].requires)
        # Use a local copy of only the reachable rows, never the mutable index.
        encoded = {}

        def line(key):
            if key not in encoded:
                value = json.dumps([key, rows[key][1].text], ensure_ascii=False) + "\n"
                encoded[key] = (value, len(value.encode("utf-8")))
            return encoded[key]

        def bundle(root):
            remaining = budget - cost
            seen = set()
            stack = [root]
            while stack:
                key = stack.pop()
                if key in seen or key in chosen:
                    continue
                if type(codec) is ByteTokenizer:
                    remaining -= line(key)[1]
                    if remaining < 0:
                        return []
                seen.add(key)
                for parent, rev in rows[key][1].requires:
                    if parent not in rows or rows[parent][0] != rev:
                        return []
                    stack.append(parent)
            return sorted(seen, key=lambda k: (rows[k][0], k))

        prompt, cost, chosen = "", 0, {}
        for key in sorted(roots & rows.keys(), key=lambda k: (-rows[k][1].priority, k)):
            extra = bundle(key)
            if not extra:
                continue
            suffix = "".join(line(k)[0] for k in extra)
            size = (cost + len(suffix.encode("utf-8")) if type(codec) is ByteTokenizer
                    else len(codec.encode(prompt + suffix)))
            if size <= budget:
                prompt, cost = prompt + suffix, size
                chosen.update((k, rows[k][0]) for k in extra)
        return Packet(prompt, cost, snapshot, tuple(chosen.items()))
