"""Ordered blocks for shared topics that change between reads."""
from bisect import bisect_left
from itertools import chain
import json


def order(row):
    fact = row[1]
    return -fact.priority, fact.key


class Block:
    def __init__(self, rows):
        self.rows = rows
        self.lines = None

    def compile(self):
        lines = []
        minimum = {}
        for rev, fact in self.rows:
            line = json.dumps([fact.key, fact.text], ensure_ascii=False) + "\n"
            size = len(line.encode())
            lines.append((rev, fact, line, size))
            for reader in fact.readers:
                if size < minimum.get(reader, size + 1):
                    minimum[reader] = size
        self.minimum = minimum
        self.lines = lines


class Topic:
    """Ordered by (-priority, key). Mutated only under SharedContext's lock."""
    WIDTH = 128

    def __init__(self, rows):
        ordered = sorted(rows, key=order)
        # Lower bound for any serialized row. Deletion may leave a loose
        # bound but never an unsafe one. Unicode and escapes only add bytes.
        self.lower = min(len(f.key)+len(f.text)+9 for _, f in ordered)
        self.blocks = [Block(ordered[i:i+self.WIDTH])
                       for i in range(0, len(ordered), self.WIDTH)]
        self.derived = sum(bool(f.requires) for _, f in ordered)

    def _locate(self, row):
        i = bisect_left(self.blocks, order(row), key=lambda b: order(b.rows[-1]))
        i = min(i, len(self.blocks)-1)
        block = self.blocks[i]
        j = bisect_left(block.rows, order(row), key=order)
        return i, block, j

    def insert(self, row):
        self.lower = min(self.lower, len(row[1].key)+len(row[1].text)+9)
        self.derived += bool(row[1].requires)
        if not self.blocks:
            self.blocks.append(Block([row]))
            return
        i, block, j = self._locate(row)
        block.rows.insert(j, row)
        block.lines = None
        if len(block.rows) > 2*self.WIDTH:
            self.blocks[i:i+1] = [Block(block.rows[:self.WIDTH]), Block(block.rows[self.WIDTH:])]

    def remove(self, row):
        i, block, j = self._locate(row)
        assert block.rows[j] == row
        self.derived -= bool(row[1].requires)
        block.rows.pop(j)
        block.lines = None
        if not block.rows:
            self.blocks.pop(i)
        elif len(block.rows) < self.WIDTH//2 and len(self.blocks) > 1:
            start = min(i, len(self.blocks)-2)
            pair = self.blocks[start:start+2]
            if sum(len(b.rows) for b in pair) <= 2*self.WIDTH:
                self.blocks[start:start+2] = [Block(list(chain.from_iterable(b.rows for b in pair)))]

    def pack(self, reader, budget):
        parts, refs, used = [], [], 0
        for block in self.blocks:
            if budget - used < self.lower:
                break
            if block.lines is None:
                block.compile()
            minimum = block.minimum.get(reader)
            if minimum is None or used + minimum > budget:
                continue
            for rev, fact, line, size in block.lines:
                if reader in fact.readers and used + size <= budget:
                    parts.append(line)
                    refs.append((fact.key, rev))
                    used += size
                    if budget - used < minimum:
                        break
        return "".join(parts), used, tuple(refs)
