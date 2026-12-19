"""32 Road Networks: fastest Python shortest paths.

Reads /input/<id>.in: T maps, each 'N M S', a line of S hub indices,
then M directed roads 'u v w' (w >= 0). For each map writes one line
to /output/<id>.out: '<reachable count> <sum of shortest distances
from the nearest hub>'.

Speed design:
- The whole input is parsed in one C-level pass: data.split() plus
  map(int, ...) over the tokens, no per-line Python work.
- Adjacency is built as flat arrays (counting sort by source node):
  head offsets plus parallel to/weight lists, so Dijkstra's inner
  loop walks contiguous list slices instead of chasing tuples.
- Multi-source Dijkstra (all hubs seeded at distance 0 in one run,
  never one run per hub) with packed heap entries: a single int
  (dist << 13) | node, since N <= 5000 < 8192. Packing avoids tuple
  allocation and tuple comparison in the heap.
- Zero-weight roads need no special case: Dijkstra with a binary
  heap stays correct for w = 0, and stale-entry skipping keeps the
  many equal-distance relaxations cheap.
- Distances live in a plain list with a large sentinel; the answer
  is accumulated when a node is settled, not in a second pass.
"""
import os
from heapq import heappop, heappush

_INF = 1 << 62


def solve_maps(nums):
    """nums: flat list of ints. Returns list of answer lines."""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        s = nums[pos + 2]
        pos += 3
        hubs = nums[pos:pos + s]
        pos += s
        # Counting sort of the M roads by source node into flat arrays.
        deg = [0] * (n + 1)
        edges_at = pos
        for i in range(edges_at, edges_at + 3 * m, 3):
            deg[nums[i] + 1] += 1
        head = [0] * (n + 1)
        running = 0
        for i in range(n):
            head[i] = running
            running += deg[i + 1]
        head[n] = running
        to = [0] * m
        weight = [0] * m
        cursor = head[:]
        for i in range(edges_at, edges_at + 3 * m, 3):
            u = nums[i]
            slot = cursor[u]
            cursor[u] = slot + 1
            to[slot] = nums[i + 1]
            weight[slot] = nums[i + 2]
        pos = edges_at + 3 * m

        dist = [_INF] * n
        heap = []
        for h in hubs:
            if dist[h] != 0:
                dist[h] = 0
                heappush(heap, h)  # packed: (0 << 13) | h
        reachable = 0
        total = 0
        pop = heappop
        push = heappush
        while heap:
            packed = pop(heap)
            u = packed & 8191
            d = packed >> 13
            if d != dist[u]:
                continue
            reachable += 1
            total += d
            for slot in range(head[u], head[u + 1]):
                v = to[slot]
                nd = d + weight[slot]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd << 13) | v)
        out_lines.append(f"{reachable} {total}")
    return out_lines


def main():
    in_dir = "/input"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    lines = solve_maps(nums) if nums else []
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else "entry.out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")


if __name__ == "__main__":
    main()
