"""The load of the machine, and the slot-seconds the dashboard draws."""
import shutil
import tempfile
import unittest
from pathlib import Path

import router
from router.testing import make_pool


class SlotTimeHistory(unittest.TestCase):
    """Slot-seconds by phase, a bucket a minute, from the poll."""

    @staticmethod
    def polled(phase, tg_rate=0.0, up=True):
        return [{"name": "cpu", "up": up,
                 "slots_detail": [{"phase": phase, "tg_rate": tg_rate}]}]

    def test_the_gap_between_polls_belongs_to_the_earlier_phase(self):
        h = router.History(keep=10, step=60.0)
        h.push(self.polled("reading"), 100.0)
        h.push(self.polled("generating", 4.0), 110.0)
        h.push(self.polled("generating", 4.0), 115.0)
        cur = h.snapshot()["backends"]["cpu"]["cur"]
        self.assertEqual(cur, {"read": 10.0, "gen": 5.0, "secs": 15.0})

    def test_a_slow_generating_slot_is_generating(self):
        """One slot a backend: no other read runs beside a reply, so a slow
        step is generation all the same."""
        h = router.History(keep=10, step=60.0)
        h.push(self.polled("generating", 0.05), 100.0)
        h.push(self.polled("generating", None), 102.0)
        h.push(self.polled("generating", None), 108.0)
        cur = h.snapshot()["backends"]["cpu"]["cur"]
        self.assertEqual(cur, {"read": 0.0, "gen": 8.0, "secs": 8.0})

    def test_a_minute_edge_splits_the_gap(self):
        h = router.History(keep=10, step=60.0)
        h.push(self.polled("reading"), 50.0)
        h.push(self.polled("reading"), 70.0)
        row = h.snapshot()["backends"]["cpu"]
        self.assertEqual(row["done"], [{"read": 10.0, "gen": 0.0, "secs": 10.0}])
        self.assertEqual(row["cur"]["read"], 10.0)

    def test_keeps_only_the_last_buckets(self):
        h = router.History(keep=3, step=60.0)
        h.push(self.polled("idle"), 0.0)
        h.push(self.polled("idle"), 60.0 * 7 + 1)
        self.assertEqual(len(h.snapshot()["backends"]["cpu"]["done"]), 3)

    def test_a_backend_that_is_down_is_not_charged(self):
        h = router.History(keep=10, step=60.0)
        h.push(self.polled("reading", up=False), 0.0)
        h.push(self.polled("reading", up=False), 10.0)
        self.assertEqual(h.snapshot()["backends"], {})


class MachineLoad(unittest.TestCase):
    """CPU by NUMA node, memory by node, and the gpu, read from the files and
    the one command that report them."""

    STAT = ("cpu  100 0 100 800 0 0 0 0 0 0\n"
            "cpu0 10 0 10 80 0 0 0 0 0 0\n"
            "cpu1 50 0 0 50 0 0 0 0 0 0\n"
            "cpu2 0 0 0 100 0 0 0 0 0 0\n")
    STAT_LATER = ("cpu  200 0 200 900 0 0 0 0 0 0\n"
                  "cpu0 60 0 10 130 0 0 0 0 0 0\n"      # 50 busy of 100
                  "cpu1 150 0 0 50 0 0 0 0 0 0\n"       # 100 busy of 100
                  "cpu2 0 0 0 200 0 0 0 0 0 0\n")       # idle
    MEMINFO = ("Node 0 MemTotal:       196670684 kB\n"
               "Node 0 MemFree:        22765556 kB\n"
               "Node 0 SwapCached:            0 kB\n"
               "Node 0 FilePages:      141527128 kB\n")

    def test_a_cpulist_expands_its_ranges(self):
        self.assertEqual(router.parse_cpulist("0-2,7,36-37\n"), {0, 1, 2, 7, 36, 37})

    def test_busy_share_between_two_samples_per_node(self):
        before, after = router.cpu_times(self.STAT), router.cpu_times(self.STAT_LATER)
        self.assertEqual(router.node_busy(before, after, {0, 1}), 75.0)
        self.assertEqual(router.node_busy(before, after, {2}), 0.0)
        self.assertIsNone(router.node_busy(before, before, {0}), "no time passed")

    def test_the_node_meminfo_in_bytes(self):
        self.assertEqual(router.node_meminfo(self.MEMINFO),
                         {"total": 196670684 * 1024, "free": 22765556 * 1024,
                          "cache": 141527128 * 1024})

    def test_the_nvidia_smi_line(self):
        self.assertEqual(router.gpu_query("0, 15909, 16376\n"),
                         {"util": 0.0, "vram_used": 15909 * 1024 ** 2,
                          "vram_total": 16376 * 1024 ** 2})
        self.assertIsNone(router.gpu_query("No devices were found"))

    def test_a_sample_reads_the_files_and_a_missing_command_turns_the_gpu_off(self):
        d = tempfile.mkdtemp()
        try:
            stat = Path(d) / "stat"
            node = Path(d) / "node0"
            node.mkdir()
            (node / "meminfo").write_text(self.MEMINFO)
            stat.write_text(self.STAT)
            machine = router.Machine(nodes=[{"id": 0, "cpus": {0, 1}, "path": node}],
                                     stat=stat, gpu_cmd=("/nonexistent/nvidia-smi",))
            machine.sample(0.0)
            stat.write_text(self.STAT_LATER)
            machine.sample(2.0)
            gauges = machine.gauges()
            self.assertEqual(gauges["node0.cpu"], 75.0)
            self.assertEqual(gauges["node0.cache"], 141527128 * 1024)
            self.assertIsNone(gauges["gpu.util"])
            self.assertFalse(machine.gpu_ok)
            cpu0 = {"name": "cpu0", "nodes": [0], "cache": {"mapped_mib": 182142.0, "lazy_mib": 51880.0}}
            report = machine.report([cpu0])
            self.assertEqual(report["nodes"][0]["resident_bytes"], 130262 * 1024 ** 2)
            self.assertEqual(report["nodes"][0]["backends"], ["cpu0"])
            self.assertIsNone(report["gpu"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_the_page_cache_a_node_is_short_of_its_model(self):
        """`nodeN.short` is the page cache the node still needs for its
        backends: what they map less lazy, less what FilePages already
        holds. A node the pager has not filled for its model is minutes of
        disk on its first read."""
        machine = router.Machine(nodes=[{"id": 0, "cpus": {0},
                                         "path": Path("/nonexistent")}],
                                 gpu_cmd=("/nonexistent/nvidia-smi",))
        machine.mem = {0: {"cache": 3 * 1024 * 1024}}
        be = {"name": "cpu0", "nodes": [0],
              "cache": {"mapped_mib": 10.0, "lazy_mib": 2.0}}   # 8 MiB
        self.assertEqual(machine.gauges([be])["node0.short"], 5 * 1024 * 1024)
        machine.mem = {0: {}}
        self.assertIsNone(machine.gauges([be])["node0.short"],
                          "nothing known about the node's file pages")
        self.assertIsNone(machine.gauges([])["node0.short"],
                          "no backend on the node means no shortfall to show")

    def test_a_backend_on_two_nodes_needs_its_weights_on_the_first(self):
        """prime puts the weights on the first node of NODE. The backend
        runs on both."""
        nodes = [{"id": i, "cpus": {i}, "path": Path("/nonexistent")} for i in (0, 1)]
        machine = router.Machine(nodes=nodes, gpu_cmd=("/nonexistent/nvidia-smi",))
        machine.mem = {0: {"cache": 0}, 1: {"cache": 0}}
        be = {"name": "both", "nodes": [0, 1],
              "cache": {"mapped_mib": 10.0, "lazy_mib": 2.0}}
        gauges = machine.gauges([be])
        self.assertEqual(gauges["node0.short"], 8 * 1024 * 1024)
        self.assertIsNone(gauges["node1.short"])
        report = machine.report([be])
        self.assertEqual([n["backends"] for n in report["nodes"]], [["both"], ["both"]])

    def test_load_shares_the_history_buckets(self):
        h = router.History(keep=5, step=10.0)
        h.push([], 0.0)
        h.push_load({"node0.cpu": 20.0, "gpu.util": None})
        h.push([], 5.0)
        h.push_load({"node0.cpu": 40.0, "gpu.util": None})
        self.assertEqual(h.snapshot()["load"]["node0.cpu"]["cur"], 30.0)
        h.push([], 12.0)                       # crosses the edge at 10: the mean is banked
        h.push_load({"node0.cpu": 90.0, "gpu.util": 3.0})
        load = h.snapshot()["load"]
        self.assertEqual(load["node0.cpu"], {"done": [30.0], "cur": 90.0})
        self.assertNotIn("gpu.util", {k for k, v in load.items() if v["done"]})

    def test_status_reports_the_machine(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                           watch=False)
        machine = pool.status()["machine"]
        self.assertIn("nodes", machine)
        self.assertIn("gpu", machine)
