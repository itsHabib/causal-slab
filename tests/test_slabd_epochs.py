"""Exercise the Python client and quote guard against the real stdio daemon."""
from contextlib import ExitStack
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock

from benchmarks.crash_torture_swarm import Oracle, Process, transactions
from causal_slab import Client, RPCError, StaleObservation, UnknownOutcome
from examples.python.live_risk_quote_guard.main import build_daemon, stream


@unittest.skipUnless(shutil.which("go"), "slabd requires Go")
class DaemonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = str(build_daemon(Path(tmp.name)))

    def test_snapshot_and_boot_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = (self.binary, "--wal", str(Path(tmp) / "data.wal"),
                    "--snapshot", str(Path(tmp) / "data.snap"), "--sync", "batch")
            with Client.start(*args) as client:
                client.register("source")
                client.register("target")
                client.link("target", "source")
                source, target = client.batch_observe("source", "target")
                with self.assertRaises(TypeError):
                    target.inputs["source"] = 2
                client.invalidate("source")
                with self.assertRaises(StaleObservation):
                    client.commit_if_fresh(target, "old")
                with self.assertRaises(StaleObservation):
                    client.invalidate_if_fresh(source)
                client.commit_if_fresh(client.observe("target"), "new ✓")
                pinned = client.observe("target")
                checkpoint = client.compact()
                client.register("leaf", "target")
                with self.assertRaises(RPCError):
                    client.link("source", "leaf")
            with Client.start(*args) as client:
                info = client.info()
                self.assertEqual(info.boot_gen, checkpoint.boot_gen + 1)
                self.assertNotEqual(info.instance_id, checkpoint.instance_id)
                self.assertEqual(info.server_instance_epoch, checkpoint.server_instance_epoch + 1)
                with self.assertRaises(StaleObservation):
                    client.commit_if_fresh(pinned, "from old process")
                latest, child = client.batch_observe("target", "leaf")
                self.assertEqual((latest.value, latest.commits, latest.fresh), ("new ✓", 1, True))
                self.assertEqual(latest.causal_epoch, pinned.causal_epoch)
                self.assertEqual(child.inputs, {"target": pinned.causal_epoch})
                client.invalidate("source")
                self.assertEqual(client.observe("leaf").causal_epoch, child.causal_epoch + 1)
                self.assertFalse(client.observe("target").fresh)

    def test_crash_witness_detects_lost_ack_and_damaged_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            wal = Path(tmp) / "test.wal"
            server = Process(stack, self.binary, "--stdio", "--wal", wal)
            oracle = Oracle([{"id": "sensor", "requires": []}])
            oracle.start(server.call("epoch_info"))
            before = wal.read_bytes()
            oracle.register(server)
            oracle.verify(server, wal)
            # A complete, valid shorter prefix still loses the registration.
            copy = Path(tmp) / "copy.wal"
            copy.write_bytes(before)
            with self.assertRaisesRegex(AssertionError, "missing, repeated"):
                oracle.verify(server, copy)
            damaged = bytearray(wal.read_bytes())
            damaged[-1] ^= 1
            copy.write_bytes(damaged)
            with self.assertRaisesRegex(AssertionError, "CRC32C mismatch"):
                transactions(copy)
            server.finish()

    def test_live_risk_quote_guard(self):
        with Client.start(self.binary) as client:
            book = stream(client)
            latest = 0
            published = []
            rejected = []
            for action, tick in book.events:
                if action == "tick":
                    self.assertEqual(tick, latest + 1)
                    latest = tick
                elif action == "published":
                    self.assertEqual(tick, latest, "a late quote reached the book")
                    published.append(tick)
                else:
                    self.assertLess(tick, latest)
                    rejected.append((action, tick))
            self.assertEqual(published, list(range(3, 37, 3)))
            self.assertEqual(rejected, [(kind, i + offset) for i in range(1, 37, 3)
                                        for kind, offset in (("model rejected", 0), ("quote rejected", 1))])
            quote = client.observe("quote")
            self.assertEqual(quote.commits, len(published))
            self.assertEqual(json.loads(quote.value), [36, 10033, 10037])
            self.assertEqual(book.live.tick, latest)
            with self.assertRaises(StaleObservation):
                client.commit_if_fresh(book.live.guard, "duplicate")
            book.update(37, 10033, 10037, 1, 1)
            self.assertIsNone(book.live)
            self.assertFalse(client.observe("quote").fresh)


class TransportTests(unittest.TestCase):
    def test_read_reconnects_but_lost_writes_are_not_retried(self):
        with Client() as client:
            conn = client._http = Mock()
            pin = dict(id="a", instance_id="generation", boot_gen=1, causal_epoch=1, inputs={},
                       commits=0, fresh=False, value="")
            ok = Mock(status=200)
            ok.read.return_value = json.dumps(dict(id=1, jsonrpc="2.0", result=[pin])).encode()
            conn.getresponse.side_effect = [ConnectionResetError(), ok, ConnectionResetError()]
            observed = client.observe("a")
            self.assertEqual(observed.to_wire(), pin)
            self.assertEqual(conn.request.call_count, 2)
            with self.assertRaises(UnknownOutcome):
                client.commit_if_fresh(observed, "item")
            self.assertEqual(conn.request.call_count, 3)

    def test_late_ack_cannot_satisfy_a_different_request(self):
        output = io.BytesIO()
        reader = Mock()
        delayed = b'{"jsonrpc":"2.0","id":1,"result":{"server_instance_epoch":1,"causal_epoch":1}}\n'
        reader.readline.side_effect = [TimeoutError(), delayed]
        with Client(streams=(reader, output)) as client:
            with self.assertRaises(UnknownOutcome):
                client.register("first")
            with self.assertRaisesRegex(RuntimeError, "unusable"):
                client.register("second")
        self.assertEqual(reader.readline.call_count, 1)
        self.assertEqual(len(output.getvalue().splitlines()), 1)

    def test_short_write_and_malformed_fault_leave_outcome_unknown(self):
        reader, writer = Mock(), Mock()
        writer.write.return_value = 1
        with Client(streams=(reader, writer)) as client:
            with self.assertRaises(UnknownOutcome):
                client.register("first")
            reader.readline.assert_not_called()
        with Client(streams=(io.BytesIO(b'{"jsonrpc":"2.0","id":1,"error":null}\n'), io.BytesIO())) as client:
            with self.assertRaises(UnknownOutcome):
                client.register("first")

    def test_process_cleanup_preserves_unknown_outcome_and_reaps_child(self):
        client = Client(streams=(io.BytesIO(), io.BytesIO()))
        child = client._child = Mock()
        child.stdin.close.side_effect = BrokenPipeError()
        child.wait.return_value = -9
        with self.assertRaises(UnknownOutcome):
            with client:
                client.register("lost")
        child.stdout.close.assert_called_once()
        child.wait.assert_called_once()

    def test_stream_errors_fail_closed(self):
        for line in (b"", b"{}\n", b'{"id":1,"jsonrpc":"2.0","result":[]}\n'):
            output = io.BytesIO()
            with Client(streams=(io.BytesIO(line), output)) as client:
                with self.assertRaises((ValueError, EOFError)):
                    client.observe("source")
            self.assertEqual(len(output.getvalue().splitlines()), 1)
        with self.assertRaises(ValueError):
            Client("file:///invalid")

    def test_http_read_reconnects_after_mid_body_tcp_disconnect(self):
        import os
        import socket
        import threading

        valid_body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": [{
            "id": "test", "instance_id": "inst2", "boot_gen": 2, "causal_epoch": 1,
            "inputs": {}, "commits": 0, "fresh": False, "value": "",
        }]}).encode()
        header = (
            f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(valid_body)}\r\n\r\n"
        ).encode()

        # Preserve the full HTTP exchange and mid-body disconnect even when
        # a runner forbids listening sockets. Only the dial/accept step changes.
        offline = os.environ.get("ECS_TEST_OFFLINE") == "1"
        if offline:
            clients, servers = zip(socket.socketpair(), socket.socketpair())
            for endpoint in clients + servers:
                endpoint.settimeout(2)
                self.addCleanup(endpoint.close)
            incoming, outgoing = iter(servers), iter(clients)
            port = 80
        else:
            srv = socket.socket()
            self.addCleanup(srv.close)
            srv.bind(("127.0.0.1", 0))
            srv.listen(2)
            port = srv.getsockname()[1]

        def serve():
            for payload in (valid_body[:15], valid_body):
                with (next(incoming) if offline else srv.accept()[0]) as connection:
                    # Consume the request body to avoid resetting the connection
                    # while the client is still writing it.
                    with connection.makefile("rb") as request:
                        size = 0
                        for line in request:
                            if line == b"\r\n":
                                break
                            if line.lower().startswith(b"content-length:"):
                                size = int(line.split(b":")[1])
                        request.read(size)
                        connection.sendall(header + payload)

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        with Client(f"http://127.0.0.1:{port}", timeout=2) as client:
            if offline:
                def connect():
                    client._http.sock = next(outgoing)
                client._http.connect = connect
            obs = client.observe("test")
            self.assertEqual((obs.id, obs.instance_id, obs.boot_gen), ("test", "inst2", 2))
        t.join(timeout=2)
        self.assertFalse(t.is_alive())

        # Also simulate Python 3.10-3.12 HTTPResponse.read(amt) returning partial bytes with length > 0.
        with Client() as client:
            conn = client._http = Mock()
            partial = Mock(status=200, length=42)
            partial.read.return_value = valid_body[:15]
            full = Mock(status=200, length=0)
            full.read.return_value = valid_body
            conn.getresponse.side_effect = [partial, full]
            obs = client.observe("test")
            self.assertEqual((obs.id, obs.boot_gen), ("test", 2))
            self.assertEqual(conn.request.call_count, 2)

    def test_compact_invalid_reply_and_interrupted_stream_poisoning(self):
        with Client(streams=(io.BytesIO(b'{"jsonrpc":"2.0","id":1,"result":{}}\n'), io.BytesIO())) as client:
            with self.assertRaises(UnknownOutcome):
                client.compact()
        with Client(streams=(io.BytesIO(b'{"jsonrpc":"2.0","id":1,"result":{}}\n'), io.BytesIO())) as client:
            with self.assertRaises(ValueError):
                client.info()

        class InterruptAfterWrite:
            def readline(self, _limit=-1):
                raise KeyboardInterrupt("simulated caller interrupt")

        output = io.BytesIO()
        with Client(streams=(InterruptAfterWrite(), output)) as client:
            with self.assertRaises(KeyboardInterrupt):
                client.observe("source")
            with self.assertRaisesRegex(RuntimeError, "unusable"):
                client.observe("source")
        self.assertEqual(len(output.getvalue().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
