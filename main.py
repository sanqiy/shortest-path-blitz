#!/usr/bin/env python3
"""Shortest Path Blitz -- fastest single-source shortest-path solver.

Reads one case from /input/<id>.in (the only file in /input) and writes one
answer line per query to /output/<id>.out.

Case format (all integers, decimal, no signs, one space apart, LF endings):
    N M Q
    M lines: u v w      directed edge u -> v with non-negative weight w
    Q lines: s t        query: shortest distance from s to t, or -1

Method: Dijkstra from every distinct query source, once each, over a binary
heap (heapq).  Queries are grouped by source, and inside a source by target,
so repeated pairs cost nothing extra.  A run stops as soon as every target
asked from that source is settled, and distances live in a single array that
is reset only over the nodes the run actually touched, so a case with hundreds
of sources on small components never pays an O(N) clear per source.  Targets
of the current source are marked in a versioned array, so settling a node
costs one list index instead of a dict lookup.  All
arithmetic is exact Python integers: path weights can pass 2**53, so floats
are never used.  Zero-weight edges and zero cycles are handled by plain
Dijkstra, which stays correct for non-negative weights.  The graph is stored
once in compressed sparse row (CSR) form: flat `to` / `wt` arrays plus a
`head` offset array, which keeps the inner relaxation loop on plain list
indexing with no tuple unpacking.
"""

import heapq
import os
import sys

INF = 1 << 62  # larger than any possible path: (N - 1) * 10**12 < 2**62


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------

def locate_case():
    """Return (input_path, output_path) for this run.

    Grading runs `python3 main.py` with no arguments: the case is the only
    file in /input and the answers go to /output/<id>.out.  For local runs
    the paths may be given on the command line instead:
    `python3 main.py [input.in [output.out]]`.
    """
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        if len(sys.argv) > 2:
            return in_path, sys.argv[2]
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        return in_path, stem + ".out"
    for in_dir in ("/input", "input"):
        try:
            names = os.listdir(in_dir)
        except OSError:
            continue
        ins = sorted(n for n in names if n.endswith(".in"))
        if ins:
            stem = ins[0][:-3]
            out_dir = "/output" if in_dir.startswith("/") else "output"
            return os.path.join(in_dir, ins[0]), os.path.join(out_dir, stem + ".out")
    return None, None


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve(data):
    """Solve one case given as raw bytes; return the answers as bytes."""
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Queries grouped by source, then by target:
    #   by_source[s] = {t: [query_index, ...]}
    # Grouping first means one Dijkstra per distinct source, and one
    # settlement per distinct (source, target) pair however often repeated.
    by_source = {}
    p = 3 + 3 * m
    for qi in range(q):
        s = nums[p]
        t = nums[p + 1]
        p += 2
        tgt = by_source.get(s)
        if tgt is None:
            by_source[s] = {t: [qi]}
        else:
            lst = tgt.get(t)
            if lst is None:
                tgt[t] = [qi]
            else:
                lst.append(qi)

    ans = [-1] * q

    if m == 0:
        # No edges at all: only s == t queries are reachable, at distance 0.
        for s, tgt in by_source.items():
            lst = tgt.get(s)
            if lst is not None:
                for qi in lst:
                    ans[qi] = 0
        return ("\n".join(map(str, ans)) + "\n").encode()

    # ---- CSR adjacency: to[head[u]:head[u+1]] holds u's outgoing edges ---
    # First pass counts out-degrees into head[u + 1]; a prefix sum turns
    # those counts into start offsets.  A second pass fills the flat arrays.
    head = [0] * (n + 1)
    p = 3
    for _ in range(m):
        head[nums[p] + 1] += 1
        p += 3
    for i in range(n):
        head[i + 1] += head[i]
    to = [0] * m
    wt = [0] * m
    nxt = head[:]  # write cursor per node; head[n] == m is never used
    p = 3
    for _ in range(m):
        u = nums[p]
        v = nums[p + 1]
        w = nums[p + 2]
        p += 3
        j = nxt[u]
        to[j] = v
        wt[j] = w
        nxt[u] = j + 1

    # ---- Dijkstra once per distinct source, stopping at the last target ----
    # dist is one array shared by all sources.  A node is appended to
    # `touched` the first time its distance leaves INF, and after the run
    # only the touched nodes are reset to INF, so the clear costs O(reached)
    # instead of O(N) per source.  A node whose distance is set is always in
    # `touched`: dist[v] can only leave INF through the branch below, which
    # appends it exactly then.
    dist = [INF] * n
    tmark = [0] * n  # tmark[t] == cur  <=>  t is a target of the current source
    touched = []
    heappush = heapq.heappush
    heappop = heapq.heappop
    cur = 0
    for s, want in by_source.items():
        # A source whose only targets are itself needs no search: every
        # answer is 0, the empty path.
        if len(want) == 1 and s in want:
            for qi in want[s]:
                ans[qi] = 0
            continue
        cur += 1
        for t in want:
            tmark[t] = cur
        remaining = len(want)  # distinct targets not yet settled
        heap = [(0, s)]
        dist[s] = 0
        touched.append(s)
        while heap:
            d, u = heappop(heap)
            if d != dist[u]:
                continue  # stale heap entry: u was already settled cheaper
            if tmark[u] == cur:
                # u is popped with its final distance: every query asking
                # for u from this source is answered now.
                for qi in want[u]:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break  # every target asked from s is settled: stop
            base = head[u]
            end = head[u + 1]
            for i in range(base, end):
                v = to[i]
                nd = d + wt[i]
                dv = dist[v]
                if nd < dv:
                    if dv == INF:
                        touched.append(v)
                    dist[v] = nd
                    heappush(heap, (nd, v))
        for v in touched:
            dist[v] = INF
        del touched[:]
    return ("\n".join(map(str, ans)) + "\n").encode()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    in_path, out_path = locate_case()
    if in_path is None:
        # No case file on disk: read the case from stdin (local use only;
        # grading always mounts /input, so this never runs there).
        data = sys.stdin.buffer.read()
        if not data:
            return
        sys.stdout.buffer.write(solve(data))
        return
    with open(in_path, "rb") as f:
        data = f.read()
    out = solve(data)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            pass
    with open(out_path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
