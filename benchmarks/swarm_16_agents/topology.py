"""Seeded incident graph and phased workload shared by both worker languages."""
import random

import ecs

SERVICES = ("auth", "billing", "checkout", "search", "cache", "queue", "deploy", "telemetry")
SEED = 20261229
MODES = ("naive", "full_reverify", "causal_slab")


def packed_cones(nodes, edges, kernel=None):
    """Return low-word-first masks and node numbers, excluding each input root."""
    dag = ecs.PackedBitsetDAG(len(nodes), edges, claim_indices=range(64, len(nodes)),
                              node_ids=[node["id"] for node in nodes])
    masks, cones = {}, {}
    for i, name in enumerate(dag.node_ids[:64]):
        result = ecs.ecs_stale_cone_bitset(dag, mutated_indices=[i], kernel=kernel)
        masks[name] = list(result.stale_mask_words)
        cones[name] = sorted(result.topo_cone)
    return masks, cones


def build_topology(seed=SEED):
    rng = random.Random(seed)
    nodes = []

    def add(group, i, label, deps):
        nodes.append({"id": f"{group}:{i:03}", "service": SERVICES[i % 64 // 8],
                      "label": label, "requires": sorted(deps)})

    # One shared health probe per service. The other probes form a shuffled
    # ring so adjacent readiness checks overlap without excessive fan-in.
    rings = []
    for start in range(0, 64, 8):
        ring = list(range(start, start + 8))
        rng.shuffle(ring)
        rings.append(ring)
    for i in range(64):
        add("fact", i, "health" if i % 8 == 0 else "probe", [])
    for i in range(64):
        add("claim", i, "diagnosis", {i, i - i % 8})
    for i in range(64):
        ring = rings[i // 8]
        deps = [64 + ring[i % 8], 64 + ring[(i + 1) % 8]]
        if i % 8 == 0:
            deps.append((i + 8) % 64)
        add("claim", i + 64, "readiness", deps)
    for i in range(64):
        neighbor = i - i % 8 + (i + 1) % 8
        label = ("deploy", "rollout", "restart", "config switch")[i % 4]
        add("action", i, label, [128 + i, 128 + neighbor])

    edges = [[p, i] for i, node in enumerate(nodes) for p in node["requires"]]
    reverse = {node["id"]: [] for node in nodes}
    for p, i in edges:
        reverse[nodes[p]["id"]].append(i)
    masks, cones = packed_cones(nodes, edges)
    return {"seed": seed, "nodes": nodes, "edges": edges, "reverse": reverse,
            "masks": masks, "cones": cones}


def generate_workload(seed=SEED, total_ops=10000, num_workers=16):
    """Stripe one global order across workers. Each epoch has a write and a read phase."""
    if total_ops < 1 or num_workers < 2:
        raise ValueError("need a positive operation count and at least two workers")
    rng = random.Random(seed)
    jobs = [[] for _ in range(num_workers)]
    epochs = min(32, max(1, total_ops // (num_workers * 8)))
    seq = 0

    def emit(op, kind, target):
        nonlocal seq
        jobs[seq % num_workers].append(dict(seq=seq, epoch=epoch, op=op, kind=kind, target=target))
        seq += 1

    # Integer cumulative quotas avoid rounding away operations across epochs.
    def quota(n):
        return n * (epoch + 1) // epochs - n * epoch // epochs

    mixed = "competing_or_rule_out"
    for epoch in range(epochs):
        end = total_ops * (epoch + 1) // epochs
        pairs = quota(total_ops // 40)
        # Each incident affects two services. Queued work still spans all eight.
        affected = rng.sample(range(8), 2)
        first_fix = (total_ops // 40) * epoch // epochs
        fixes = [f"fix:{first_fix + i:03}" for i in range(pairs)]
        for _ in range(pairs):
            # Two different workers write unique values to the same shared probe.
            target = f"fact:{8 * rng.choice(affected):03}"
            emit(mixed, "observe", target)
            emit(mixed, "observe", target)
        for _ in range(quota(total_ops * 15 // 100)):
            emit("probe_update", "observe", f"fact:{8 * rng.choice(affected) + rng.randrange(8):03}")
        for fix in fixes:
            emit(mixed, "rule_out", fix)

        reads = [("derive_claim", "derive", f"claim:{rng.randrange(128):03}")
                 for _ in range(quota(total_ops * 35 // 100))]
        reads += [("execute_action", "execute", f"action:{rng.randrange(64):03}")
                  for _ in range(end - seq - len(reads) - pairs)]
        rng.shuffle(reads)
        # Shift retries if the stripe would assign them to their original author.
        if pairs and pairs % num_workers == 0:
            emit(*reads.pop())
        for fix in fixes:
            emit(mixed, "retry", fix)
        for read in reads:
            emit(*read)
    return jobs
