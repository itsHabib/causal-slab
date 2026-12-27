"""A common prompt for 32 agents. python3 -B -m bench.decisions"""
from itertools import combinations
from context_mmu.shared import SharedContext, Fact


def trial(special=3):
    store = SharedContext()
    people = [f"user{i}" for i in range(32)]
    facts = list("abcdefghijklmnop")
    store.publish([Fact(k, "bits", str(i % 2), frozenset(people), 3 if i < 8 else 2)
                   for i, k in enumerate(facts)])
    needs = [(people[i], {k}, 3) for i, k in enumerate(facts[:8])]
    needs[0] = (people[0], {"a"}, special)
    for i in range(24):
        start = 8 + 2 * (i//6)
        needs.append((people[8+i], set(facts[start:start+2]), 2))

    def tally(keys):
        available = [w for _, required, w in needs if required <= keys]
        return sum(available), len(available)

    budget = 88
    priority = store.read(people[0], ["bits"], budget)
    grouped = store.broadcast(needs, budget)
    assert grouped.cost == priority.cost == budget
    return (tally(set(dict(priority.sources))), tally(set(dict(grouped.sources))),
            max(tally(set(keys)) for keys in combinations(facts, 8)))


if __name__ == "__main__":
    print("Priority, grouped, exhaustive (weight, decisions enabled):", trial())
