"""End-to-end failover checks. Each test owns every process and state file."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
import unittest

from benchmarks.failover_chaos_swarm import run as chaos
from benchmarks.replica_group import ReplicaGroup
from causal_slab import NotPrimary, RPCError, UnknownOutcome
from examples.python.distributed_experiment_dag.main import run as experiment


@unittest.skipUnless(shutil.which("go") and os.name == "posix", "requires Go and POSIX pipes")
class ReplicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_eight_workers_keep_their_sessions_across_four_promotions(self):
        result = chaos(self.directory, 5, tcp=False, race=False)
        self.assertEqual(result["terms"], [1, 2, 3, 4, 5])
        self.assertEqual(result["commits"], 40)
        self.assertEqual(result["verified_on_both"], 40)
        self.assertEqual(result["worker_pins_fenced"], 32)
        self.assertEqual(result["disk_checks"], 10)
        self.assertEqual(result["zombie_rejected"], 12)
        for key in ("stale_accepted", "zombie_accepted", "lost_sync_commits", "watermark_regressions"):
            self.assertEqual(result[key], 0, key)

    def test_cache_edit_and_promotion_have_distinct_fences(self):
        with ReplicaGroup(self.directory) as pair:
            result = experiment(pair)
            self.assertEqual(result["workers"], 6)
            self.assertEqual(result["retained_commits"],
                             {"group_seal": 1, "feature_matrix_A": 1, "feature_matrix_C": 1})
            self.assertEqual(result["blocked_by_edit"], ["model_tier_gbdt", "utility_ratchet_verdict"])
            self.assertEqual(result["blocked_by_promotion"], "model_tier_gbdt")
            self.assertEqual((result["warm_units"], result["rejected_units"],
                              result["incident_units"], result["cold_units"]), (3, 3, 6, 9))
            self.assertEqual(result["incident_saved_ms"], result["cold_ms"] - result["incident_ms"])
            with pair.direct(1 - pair.primary) as standby:
                warm, cold = standby.batch_observe("utility_ratchet_verdict", "cold:utility_ratchet_verdict")
                self.assertTrue(warm.fresh and cold.fresh)
                self.assertEqual(warm.value, cold.value)

    def test_quorum_elects_only_a_member_with_the_confirmed_barrier(self):
        with ReplicaGroup(self.directory, members=3, replication="quorum", replica_timeout="1s") as group, \
                group.client() as writer, group.direct(1) as current, group.direct(2) as lagging:
            writer.register("answer")
            pin = writer.observe("answer")
            other = group.processes[2]
            other.send_signal(signal.SIGSTOP)
            try:
                pid, status = os.waitpid(other.pid, os.WUNTRACED)
                self.assertTrue(pid == other.pid and os.WIFSTOPPED(status))
                receipt = writer.commit_if_fresh(pin, "majority")
                self.assertEqual(current.observe("answer").applied_lsn, receipt.applied_lsn)
            finally:
                other.send_signal(signal.SIGCONT)
            self.assertLess(lagging.info().applied_lsn, receipt.applied_lsn)
            with self.assertRaises(RPCError) as behind:
                lagging.promote(pin.leader_term + 1)
            self.assertEqual(behind.exception.code, -32001)
            group.failover()  # kill member 0, promote member 1, recover 0 and 2
            self.assertEqual(writer.observe("answer").value, "majority")
            self.assertEqual(lagging.observe("answer").value, "majority")
            writer.commit_if_fresh(writer.observe("answer"), "resumed")
            group.sync()
            for i in group.members:
                with group.direct(i) as client:
                    self.assertEqual(client.observe("answer").value, "resumed")

    def test_async_background_stream_survives_compaction(self):
        with ReplicaGroup(self.directory, replication="async", interval="200ms") as pair, \
                pair.direct(0) as writer, pair.direct(1) as reader:
            writer.register("feature")
            writer.commit_if_fresh(writer.observe("feature"), "before")
            writer.compact()
            latest = writer.commit_if_fresh(writer.observe("feature"), "after")
            # No explicit sync here. Only the live daemon's poller can
            # transfer this value, whether via checkpoint or incremental WAL.
            deadline = time.monotonic() + 8
            while reader.info().applied_lsn < latest.applied_lsn and time.monotonic() < deadline:
                time.sleep(.02)
            pin = reader.observe("feature")
            self.assertEqual((pin.role, pin.value, pin.applied_lsn),
                             ("standby", "after", latest.applied_lsn))

    def test_inherited_pipes_interrupt_a_stalled_sync(self):
        # The harness hands the Go daemon ordinary blocking os.pipe() FDs.
        with ReplicaGroup(self.directory, replica_timeout="1s") as pair, pair.direct(0) as writer:
            standby = pair.processes[1]
            standby.send_signal(signal.SIGSTOP)
            try:
                pid, status = os.waitpid(standby.pid, os.WUNTRACED)
                self.assertTrue(pid == standby.pid and os.WIFSTOPPED(status))
                start = time.monotonic()
                with self.assertRaises(RPCError) as fault:
                    writer.sync_replicas()
                self.assertIn("0 distinct standby", str(fault.exception))
                self.assertLess(time.monotonic() - start, 8)
                self.assertEqual(writer.info().role, "primary")
            finally:
                standby.send_signal(signal.SIGCONT)

    def test_kill_after_local_append_before_replica_ack(self):
        # Pause the actual receiver, not a simulated RPC. Kill the writer
        # once its local WAL grows. The old and new logs then have different
        # contents at the same LSN. Rejoin must not splice the two histories.
        with ReplicaGroup(self.directory) as pair, pair.direct(0) as writer, pair.direct(1) as reader:
            writer.register("answer")
            writer.commit_if_fresh(writer.observe("answer"), "confirmed")
            pin = writer.observe("answer")
            size = pair.wal(0).stat().st_size
            primary, standby = pair.processes
            with ThreadPoolExecutor(max_workers=1) as pool:
                standby.send_signal(signal.SIGSTOP)
                try:
                    pid, status = os.waitpid(standby.pid, os.WUNTRACED)
                    self.assertTrue(pid == standby.pid and os.WIFSTOPPED(status))
                    result = pool.submit(writer.commit_if_fresh, pin, "unconfirmed")
                    deadline = time.monotonic() + 10
                    while pair.wal(0).stat().st_size == size and time.monotonic() < deadline:
                        time.sleep(.005)
                    self.assertGreater(pair.wal(0).stat().st_size, size)
                    self.assertFalse(result.done(), "client got a reply without a standby")
                    primary.kill()
                    self.assertEqual(primary.wait(timeout=10), -signal.SIGKILL)
                    with self.assertRaises(UnknownOutcome):
                        result.result(timeout=10)
                finally:
                    standby.send_signal(signal.SIGCONT)
            primary.stdin.close()
            primary.stdout.close()
            pair.processes[0] = None
            self.assertEqual(reader.observe("answer").value, "confirmed")
            promoted = reader.promote(pin.leader_term + 1)
            pair.primary = 1
            zombie = pair.launch(0, "primary")
            self.assertEqual(zombie.applied_lsn, promoted.applied_lsn)
            with pair.direct(0) as old:
                with self.assertRaises(NotPrimary):
                    old.commit_if_fresh(pin, "late")
                pair.sync()
                self.assertEqual(old.observe("answer").value, "confirmed")
                reader.commit_if_fresh(reader.observe("answer"), "repaired")
                self.assertEqual(old.observe("answer").value, "repaired")
            # The first process died with a replication probe in flight.
            # Its old reply must not acknowledge the next leader's stream.
            next_leader = pair.failover()
            self.assertEqual(next_leader.leader_term, 3)
            with pair.direct(0) as recovered:
                self.assertEqual(recovered.observe("answer").value, "repaired")
