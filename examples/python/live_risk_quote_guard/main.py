"""Fence slow calculations before they reach a simulated order book.

Run with Python 3.10+ and Go 1.22+. The script builds a temporary slabd and
feeds it synthetic ticks. It never connects to an exchange.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from causal_slab.client import Client, Observation, StaleObservation


@dataclass(frozen=True)
class Quote:
    tick: int
    bid: int
    ask: int
    guard: Observation


class Book:
    """One process owns the feed and the simulated publication boundary."""

    def __init__(self, client: Client):
        self.client = client
        self.lock = threading.Lock()
        self.live = None
        self.events = []
        client.register("sensor")
        client.register("fair", "sensor")
        client.register("quote", "fair")

    def update(self, tick: int, bid: int, ask: int, bid_size: int, ask_size: int):
        with self.lock:
            self.live = None
            raw = json.dumps([tick, bid, ask, bid_size, ask_size])
            self.client.commit_if_fresh(self.client.observe("sensor"), raw)
            self.events.append(("tick", tick))

    def model(self, started=None, resume=None) -> Quote | None:
        # Read the measurement and its eventual publication guard together.
        sensor, fair = self.client.batch_observe("sensor", "fair")
        if not sensor.fresh:
            raise RuntimeError("no current measurement")
        tick, bid, ask, bid_size, ask_size = json.loads(sensor.value)
        if started is not None:
            started.set()
            if not resume.wait(timeout=10):
                raise TimeoutError("model stalled")
        midpoint = (bid * ask_size + ask * bid_size) // (bid_size + ask_size)
        with self.lock:
            try:
                self.client.commit_if_fresh(fair, json.dumps([tick, midpoint]))
            except StaleObservation:
                self.events.append(("model rejected", tick))
                return None
            return Quote(tick, midpoint - 2, midpoint + 2, self.client.observe("quote"))

    def publish(self, quote: Quote) -> bool:
        # Keep the final check and insertion under the same lock as update().
        # A separate external sink would need to enforce its own version fence.
        with self.lock:
            try:
                self.client.commit_if_fresh(quote.guard, json.dumps([quote.tick, quote.bid, quote.ask]))
            except StaleObservation:
                self.events.append(("quote rejected", quote.tick))
                return False
            self.live = quote
            self.events.append(("published", quote.tick))
            return True


def stream(client: Client, bursts: int = 12) -> Book:
    book = Book(client)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for first in range(1, 3 * bursts, 3):
            mid = 10000 + first
            book.update(first, mid - 2, mid + 2, 3, 1)
            started, resume = threading.Event(), threading.Event()
            slow = pool.submit(book.model, started, resume)
            try:
                if not started.wait(timeout=10):
                    raise TimeoutError("model did not read the tick")
                book.update(first + 1, mid - 4, mid, 1, 1)
                delayed_quote = book.model()
                book.update(first + 2, mid, mid + 4, 1, 3)
            finally:
                resume.set()
            if slow.result() is not None or delayed_quote is None or book.publish(delayed_quote):
                raise AssertionError("a late result escaped")
            current = book.model()
            if current is None or not book.publish(current):
                raise AssertionError("current quote blocked")
    return book


def build_daemon(directory: Path) -> Path:
    binary = directory / "slabd"
    subprocess.run(["go", "build", "-p", "2", "-o", binary, "./cmd/slabd"],
                   cwd=ROOT / "sdk/go", check=True,
                   env=dict(os.environ, CGO_ENABLED="0", GOPROXY="off", GOTOOLCHAIN="local"))
    return binary


def main():
    with tempfile.TemporaryDirectory(prefix="quote-guard-") as tmp:
        binary = build_daemon(Path(tmp))
        with Client.start(str(binary)) as client:
            book = stream(client)
            actions = [event for event, _ in book.events]
            print(f"{actions.count('tick')} ticks. Blocked {actions.count('model rejected')} late models "
                  f"and {actions.count('quote rejected')} delayed quotes.")
            print(f"Published {actions.count('published')} current quotes. "
                  f"Last book at tick {book.live.tick}: {book.live.bid} / {book.live.ask}.")


if __name__ == "__main__":
    main()
