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
from benchmarks.replica_pair import ReplicaPair
from causal_slab import NotPrimary, UnknownOutcome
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
        with ReplicaPair(self.directory) as pair:
            result = experiment(pair)
            self.assertEqual(result["workers"], 6)
            self.assertEqual(result["retained_commits"],
                             {"group_seal": 1, "feature_matrix_A": 1, "feature_matrix_C": 1})
            self.assertEqual(result["blocked_by_edit"], ["model_tier_gbdt", "utility_ratchet_verdict"])
            self.assertEqual(result["blocked_by_promotion"], "model_tier_gbdt")
            self.assertEqual((result["warm_units"], result["cold_units"]), (3, 9))
            with pair.direct(1 - pair.primary) as standby:
                warm, cold = standby.batch_observe("utility_ratchet_verdict", "cold:utility_ratchet_verdict")
                self.assertTrue(warm.fresh and cold.fresh)
                self.assertEqual(warm.value, cold.value)

    def test_kill_after_local_append_before_replica_ack(self):
        # Pause the actual receiver, not a simulated RPC. Kill the writer
        # once its local WAL grows. The old and new logs then have different
        # contents at the same LSN. Rejoin must not splice the two histories.
        with ReplicaPair(self.directory) as pair, pair.direct(0) as writer, pair.direct(1) as reader:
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
