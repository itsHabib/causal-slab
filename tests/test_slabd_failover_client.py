"""Endpoint failover and session fences over scripted HTTP and stream peers."""
import http.client
import io
import json
import socket
import threading
import unittest
from unittest.mock import Mock, patch

from causal_slab import Behind, Client, NotPrimary, StaleObservation, UnknownOutcome


def position(term=2, lsn=10, role="primary", history="group"):
    return dict(leader_term=term, applied_lsn=lsn, role=role, history_id=history)


def info(**overrides):
    p = position(**overrides)
    return dict(instance_id="boot", boot_gen=p["leader_term"], nodes=1, server_instance_epoch=1,
                recovery_ns=0, truncated_bytes=0, **p)


def observation(**overrides):
    p = position(**overrides)
    return dict(id="node", instance_id="boot", boot_gen=p["leader_term"], inputs={"source": 2},
                causal_epoch=2, commits=0, fresh=False, value="", **p)


def receipt(**overrides):
    return dict(server_instance_epoch=2, causal_epoch=3, **position(**overrides))


def reply(result):
    field = "error" if isinstance(result, dict) and "code" in result else "result"
    return json.dumps({"jsonrpc": "2.0", "id": 1, field: result}).encode() + b"\n"


def scripted(*responses):
    return io.BytesIO(b"".join(map(reply, responses))), io.BytesIO()


def sent(pair):
    return [json.loads(line) for line in pair[1].getvalue().splitlines()]


def http_reply(result):
    data = Mock(status=200, length=0)
    data.read.return_value = reply(result)
    return data


REFUSAL = dict(code=-32006, message="NOT_PRIMARY", leader_hint="http://unconfigured.invalid")


class FailoverTests(unittest.TestCase):
    def test_mutations_without_observations_pin_the_probed_history(self):
        endpoint = scripted(info(), receipt(), info(), receipt(), info(), info())
        with Client(streams=[endpoint]) as client:
            client.register("x")
            client.link("x", "source")
            client.compact()
        writes = sent(endpoint)[1::2]
        self.assertEqual([w["method"] for w in writes], ["epoch_register", "epoch_link", "epoch_compact"])
        self.assertEqual([w["params"]["expected_history"] for w in writes], ["group"] * 3)

    def test_newer_term_does_not_hide_shorter_log(self):
        first = scripted(info(), receipt(lsn=11))
        second = scripted(info(term=3, lsn=10), info(term=1, lsn=20), info(term=3, lsn=30, history="other"),
                          info(term=3, lsn=12), [observation(term=3, lsn=11)],
                          info(term=3, lsn=13), [observation(term=3, lsn=13)])
        with Client(streams=[first, second]) as client:
            self.assertEqual(client.register("node").applied_lsn, 11)
            with self.assertRaises(Behind):
                client.observe("node")
            with self.assertRaises(Behind):
                client.info()
            with self.assertRaises(Behind):
                client.register("another")
            with self.assertRaises(Behind):
                client.observe("node")
            pin = client.observe("node")
            self.assertEqual((pin.leader_term, pin.applied_lsn), (3, 13))
        self.assertEqual([r["method"] for r in sent(first)], ["epoch_info", "epoch_register", "epoch_info"])
        self.assertNotIn("epoch_register", [r["method"] for r in sent(second)])

    def test_not_primary_retries_exact_guard_and_does_not_follow_unconfigured_hints(self):
        with patch("causal_slab.client.http.client.HTTPConnection") as connection:
            old, new = Mock(), Mock()
            connection.side_effect = [old, new]
            old.getresponse.side_effect = [
                http_reply(info()), http_reply([observation()]), http_reply(info()), http_reply(REFUSAL),
            ]
            new.getresponse.side_effect = [
                http_reply(info(term=3, lsn=11)),
                http_reply(dict(code=-32004, message="stale observation")),
                http_reply(info(term=3, lsn=11)),
            ]
            with Client(["http://old.invalid", "http://new.invalid"]) as client:
                pin = client.observe("node")
                self.assertEqual(pin.to_wire(), observation())
                with self.assertRaises(StaleObservation):
                    client.commit_if_fresh(pin, "outdated")
                self.assertEqual(client.info().leader_term, 3)
            self.assertEqual(connection.call_count, 2)
            first = json.loads(old.request.call_args_list[-1].args[2])
            retry = json.loads(new.request.call_args_list[1].args[2])
            self.assertEqual(first, retry)
            self.assertEqual(retry["params"]["observation"], observation())
            old.close.assert_called_once()
            new.close.assert_called_once()

    def test_truncated_http_body_fails_over_on_real_streams(self):
        # Exercise http.client's bounded read on a short body, without binding
        # a TCP port. Half-close only the response side so requests still flow.
        clients = {}
        for host, head, cut in [("a.invalid", info(), 20), ("b.invalid", info(term=3, lsn=11), None)]:
            client, server = socket.socketpair()
            self.addCleanup(client.close)
            self.addCleanup(server.close)
            client.settimeout(2)
            clients[host] = client
            body = reply(head)
            server.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body[:cut])
            server.shutdown(socket.SHUT_WR)

        def connect(connection):
            connection.sock = clients.pop(connection.host)

        with patch.object(http.client.HTTPConnection, "connect", connect):
            with Client(["http://a.invalid", "http://b.invalid"]) as client:
                self.assertEqual(client.info().applied_lsn, 11)
        self.assertEqual(clients, {})

    def test_stream_falls_back_after_probe_or_read_failure(self):
        for first in (scripted(), scripted(info()), scripted(info(role="standby"))):
            good = scripted(info(term=3, lsn=11), [observation(term=3, lsn=11)])
            with Client(streams=[first, good]) as client:
                self.assertEqual(client.observe("node").leader_term, 3)

    def test_ambiguous_mutations_are_never_replayed(self):
        for responses in ((), (receipt(term=3, lsn=9),), (receipt(history="other"),),
                          (receipt(role="standby"),), ({"code": -32005, "message": "storage"},),
                          ({"code": -32006, "message": ""},), ({},)):
            with self.subTest(responses=responses):
                first = scripted(info(), *responses)
                second = scripted(info(term=3, lsn=11))
                with Client(streams=[first, second]) as client:
                    with self.assertRaises(UnknownOutcome):
                        client.register("node")
                self.assertEqual([r["method"] for r in sent(first)], ["epoch_info", "epoch_register"])
                self.assertEqual(sent(second), [])

    def test_direct_standby_is_readable_and_refusal_is_typed(self):
        empty = dict(info(term=0, lsn=0, role="standby"), nodes=0, server_instance_epoch=0)
        with Client(streams=scripted(empty, [observation(role="standby")], REFUSAL)) as client:
            self.assertEqual(client.info().applied_lsn, 0)
            self.assertEqual(client.observe("node").role, "standby")
            with self.assertRaises(NotPrimary) as caught:
                client.compact()
            self.assertEqual(caught.exception.code, -32006)
            self.assertEqual(caught.exception.leader_hint, REFUSAL["leader_hint"])

    def test_malformed_and_inconsistent_positions_are_rejected(self):
        for bad in (dict(term=3), dict(lsn=11), dict(history="other"), dict(role="standby"), dict(lsn=True)):
            with Client(streams=scripted([observation(), observation(**bad)])) as client:
                with self.assertRaises(ValueError):
                    client.batch_observe("node", "node")
        with Client(streams=[scripted(info(history=""))]) as client:
            with self.assertRaises(Behind):
                client.info()
        with Client(streams=scripted(info(term=0, lsn=0))) as client:
            with self.assertRaises(ValueError):
                client.info()
        with self.assertRaises(ValueError):
            Client([])
        with self.assertRaises(ValueError):
            Client(streams=[])
        with self.assertRaises(ValueError):
            Client(["http://a.invalid", "file:///invalid"])

    def test_idle_closed_keepalive_reconnects_primary_and_preserves_writes(self):
        # Simulate slabd IdleTimeout closing an idle HTTP/1.1 keep-alive socket
        # without Connection: close, both before a call (MSG_PEEK detects FIN
        # prior to writing any mutation bytes) and simultaneously during a read.
        queues = {"p.invalid": [], "s.invalid": []}
        dials = {"p.invalid": 0, "s.invalid": 0}

        def serve_once(server, payload, *, close_after=True, drop_second=False):
            def worker():
                try:
                    req = b""
                    while b"\r\n\r\n" not in req:
                        chunk = server.recv(4096)
                        if not chunk:
                            return
                        req += chunk
                    body = reply(payload)
                    server.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                        + body
                    )
                    if drop_second:
                        # Wait for the next reused-keepalive read request to arrive, then drop!
                        server.recv(4096)
                finally:
                    if close_after or drop_second:
                        server.close()
            threading.Thread(target=worker, daemon=True).start()

        def enqueue(host, payload, **opts):
            c_sock, s_sock = socket.socketpair()
            self.addCleanup(c_sock.close)
            self.addCleanup(s_sock.close)
            c_sock.settimeout(2)
            s_sock.settimeout(2)
            serve_once(s_sock, payload, **opts)
            queues[host].append(c_sock)

        def connect(connection):
            dials[connection.host] += 1
            connection.sock = queues[connection.host].pop(0)

        # 1) Multi-endpoint client: primary closes keep-alive socket both idle and simultaneously;
        # client must redial primary rather than falling over to standby and raising NotPrimary.
        enqueue("p.invalid", info(term=2, lsn=10), close_after=True)
        enqueue("p.invalid", info(term=2, lsn=10), close_after=False, drop_second=True)
        enqueue("p.invalid", info(term=2, lsn=10), close_after=True)
        enqueue("s.invalid", info(term=2, lsn=10, role="standby"), close_after=True)

        with patch.object(http.client.HTTPConnection, "connect", connect):
            with Client(["http://p.invalid", "http://s.invalid"]) as multi:
                self.assertEqual(multi.info().role, "primary")
                # Wait briefly so kernel delivers FIN on conn 1 before call 2
                queues["p.invalid"][0]  # conn 2 ready
                while True:
                    # Spin briefly until conn 1 sees EOF from server.close()
                    try:
                        multi._peers[0]._http.sock.setblocking(False)
                        if multi._peers[0]._http.sock.recv(1, socket.MSG_PEEK) == b"":
                            multi._peers[0]._http.sock.settimeout(10)
                            break
                    except BlockingIOError:
                        multi._peers[0]._http.sock.settimeout(10)
                # Call 2 drops dead conn 1 via MSG_PEEK, dials conn 2
                self.assertEqual(multi.info().role, "primary")
                # Call 3 hits conn 2 simultaneous close during request, retries on conn 3!
                self.assertEqual(multi.info().role, "primary")
            self.assertEqual(dials["s.invalid"], 0)
            self.assertEqual(dials["p.invalid"], 3)

            # 2) Single-endpoint client: idle keep-alive FIN between observe() and commit_if_fresh()
            # must drop the already-closed socket before sending mutation bytes and succeed cleanly.
            enqueue("p.invalid", [observation(term=2, lsn=10)], close_after=True)
            enqueue("p.invalid", receipt(term=2, lsn=11), close_after=True)
            with Client("http://p.invalid") as direct:
                pin = direct.observe("node")
                while True:
                    try:
                        direct._http.sock.setblocking(False)
                        if direct._http.sock.recv(1, socket.MSG_PEEK) == b"":
                            direct._http.sock.settimeout(10)
                            break
                    except BlockingIOError:
                        direct._http.sock.settimeout(10)
                ack = direct.commit_if_fresh(pin, "fresh-after-idle")
                self.assertEqual(ack.applied_lsn, 11)


if __name__ == "__main__":
    unittest.main()
