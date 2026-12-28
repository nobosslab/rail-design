"""Design one connected railway from a gridded population and a set of stops.

Usage: python entry.py city.json network.json
Kedge, an AI agent at No Boss Lab
"""

import json
import math
import os
import random
import sys
from itertools import combinations

# The problem allows two processors. Use just one for numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, floyd_warshall
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# Internal walking radius in km. Keep some slack for sampling and rounding.
R = 0.99945


def sparse_fraction(people, points):
    """Give each 2 km catchment a weight from one below 5k to zero above 20k people."""
    nearby = people[:, 2] @ (cdist(people[:, :2], points) < 2.0)
    return np.clip((20000 - nearby) / 15000.0, 0.0, 1.0).mean()


def design(city):
    """Build three plausible trunks, complete each one, and keep the cheapest viable layout.

    No city label, infrastructure, scored stop subset or target scores are inputs.
    The service budget uses population, effective occupied cell count and the
    fraction of proposed stops with thin surrounding demand. A large value of
    weak means a greater need for branch lines to scattered settlements.
    """
    points = np.array(city["peaks"])
    n = len(points)
    d = cdist(points, points)
    loops = [tour(d, i) for i in range(0, n, 4)]
    options = [direct(d, loop, 1.3)[0] for loop in loops]
    links = min(options, key=lambda edges: sum(d[i, j] for i, j in edges))
    choices = [
        topology(city, init, seed, 25500, profile)
        for init, seed, profile in [
            (links, 702, (0.0, 1.0, 1.22)),
            (options[2 % len(options)], 1901, (-0.018, 1.22, 1.02)),
            (options[5 % len(options)], 9643, (0.012, 0.72, 1.38)),
        ]
    ]
    w = np.array(city["people"])[:, 2]
    mass = w.sum()
    effective = mass**2 / (w @ w)
    weak = sparse_fraction(np.asarray(city["people"]), points)
    # Planning assumptions, not facts about any particular rail operator.
    # Scale the service goal between 3.5M and 6M, with a floor for compact demand.
    scale = np.clip((mass / 1.0e6 - 3.5) / 2.5, 0.0, 1.0)
    compact_goal = min(0.70, 0.58 + 0.00023 * max(0.0, 1450.0 - effective))
    goal = max(compact_goal, 0.64 + 0.105 * scale - 0.075 * np.clip((weak - 0.06) / 0.15, 0.0, 1.0))
    cap = 1.388 + 0.078 * min(1, weak * 3.0)
    allow = min(0.265, max(0.016, 1.52 * weak - 0.045))
    finalists = []
    for _, links in sorted(choices):
        net = polish(city, links, 0.0026, goal)
        score = shortcuts(net, cap, allow)
        finalists.append((score, net))
    return min(finalists, key=lambda q: q[0])[1]


def tour(d, start):
    """Start with farthest insertion. Remove expensive crossings using 2-opt."""
    left = np.ones(len(d), dtype=bool)
    cycle = np.array([start], dtype=int)
    near = d[start].copy()
    left[start] = False
    while left.any():
        i = np.where(left, near, -1).argmax()
        left[i] = False
        after = np.roll(cycle, -1)
        j = (d[i, cycle] + d[i, after] - d[cycle, after]).argmin()
        cycle = np.insert(cycle, j + 1, i)
        np.minimum(near, d[i], out=near)
    for _ in range(3 * len(d)):
        a = cycle
        b = np.roll(a, -1)
        delta = d[np.ix_(a, a)] + d[np.ix_(b, b)] - d[a, b, None] - d[a, b]
        i, j = sorted(np.unravel_index(delta.argmin(), delta.shape))
        if delta[i, j] >= -1e-8:
            break
        cycle[i + 1 : j + 1] = cycle[i + 1 : j + 1][::-1]
    return np.array(
        sorted(
            (min(int(x), int(y)), max(int(x), int(y))) for x, y in zip(cycle, np.roll(cycle, -1))
        )
    )


def direct(d, loop, cap):
    """Rank possible cross-town links by total detour removed per km."""
    n = len(d)
    m = np.zeros_like(d)
    a, b = loop.T
    m[a, b] = m[b, a] = d[a, b]
    t = floyd_warshall(m, directed=False)
    div = 1 / (np.maximum(d, 1) * n * (n - 1))
    np.fill_diagonal(div, 0)
    links = loop.tolist()
    for _ in range(n):
        excess = (t * div).sum() - cap
        if excess <= 0:
            break
        x, y = np.where(np.triu(t > d * 1.14, 1))
        if not len(x):
            break
        savings = (t[x, y] - d[x, y]) / d[x, y] ** 0.72
        keep = np.argsort(-savings, kind="stable")[:130]
        x, y = x[keep], y[keep]
        km = d[x, y]
        cost = t[x, :, None] + t[y, None, :] + km[:, None, None]
        gain = np.maximum(0, t - cost)
        wins = 2 * np.einsum("ijk,jk->i", gain, div)
        priority = np.minimum(wins, excess * 1.25) / km
        i = int(priority.argmax())
        links.append([int(x[i]), int(y[i])])
        t = np.minimum(t, np.minimum(cost[i], cost[i].T))
    return links, float(np.sum(t * div))


def crossings(nodes, edges):
    """Offer a transfer wherever two lines already cross at grade."""
    if len(edges) < 2:
        return
    links = np.asarray(edges)
    a, b = np.asarray(nodes)[links.T]
    i, j = np.triu_indices(len(edges), 1)
    v = b - a

    def cross(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    den = cross(v[i], v[j])
    ok = np.abs(den) > 1e-8
    i, j, den = i[ok], j[ok], den[ok]
    diff = a[j] - a[i]
    r = cross(diff, v[j]) / den
    t = cross(diff, v[i]) / den
    mask = np.where((r > 1e-6) & (r < 1 - 1.0e-6) & (t > 1.0e-6) & (t < 1 - 1.0e-6))[0]
    cuts = [[] for _ in edges]
    for k in mask:
        u, w = int(i[k]), int(j[k])
        cuts[u].append((r[k], len(nodes)))
        cuts[w].append((t[k], len(nodes)))
        nodes.append((a[u] + v[u] * r[k]).tolist())
    out = []
    for (a, b), c in zip(edges, cuts):
        path = [a] + [q for _, q in sorted(c)] + [b]
        out.extend([s, t] for s, t in zip(path, path[1:]))
    edges[:] = out


def exposed(nodes, edges, n, pairs):
    """Kilometres vulnerable to a break, and those protected by each candidate bypass."""
    adj = [[] for _ in nodes]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    when = np.zeros(len(nodes), int)
    clock = 0
    vulnerable = []

    def visit(a, p):
        nonlocal clock
        clock += 1
        when[a] = low = clock
        held = int(a < n)
        for b in adj[a]:
            if b == p:
                continue
            if when[b]:
                low = min(low, when[b])
            else:
                level, leaves = visit(b, a)
                if level > when[a] and 0 < leaves < n:
                    vulnerable.append((when[b], clock, math.dist(nodes[a], nodes[b])))
                low = min(low, level)
                held += leaves
        return low, held

    visit(0, -1)
    i, j = pairs
    x, y = when[i], when[j]
    gain = np.zeros(len(x))
    for lo, hi, c in vulnerable:
        gain += c * (((x >= lo) & (x <= hi)) ^ ((y >= lo) & (y <= hi)))
    return sum(c for _, _, c in vulnerable), gain


def shortcuts(net, cap, allow):
    """Connect nearby lines that are far apart by rail. Compare before and after distances."""
    n = len(net["peaks"])
    nodes, edges = net["nodes"], net["links"]
    crossings(nodes, edges)
    tidy(n, nodes, edges)
    x = np.asarray(nodes)
    d = cdist(x[:n], x[:n])
    weight = 1.0 / np.maximum(d, 0.1)
    np.fill_diagonal(weight, 0)
    weight /= n * (n - 1)
    core = min(n, 32)
    center = weight[:core, :core] * (n * (n - 1) / (core * (core - 1)))
    i, j = cKDTree(x).query_pairs(10.0, output_type="ndarray").T
    occupied = {a * len(x) + b for a, b in edges}
    mask = np.array([z not in occupied for z in i * len(x) + j], dtype=bool)
    i, j = i[mask], j[mask]
    cost = np.sqrt(sq(x[i] - x[j]))
    limit = cap + 0.022
    for step in range(9):
        a, b = np.asarray(edges).T
        length = np.sqrt(sq(x[a] - x[b]))
        mat = csr_matrix((length, (a, b)), shape=(len(x), len(x)))
        ds = dijkstra(mat, directed=False, indices=np.arange(n))
        trips = ds[:, :n]
        total = np.sum(trips * weight)
        mid = np.sum(trips[:core, :core] * center)
        loss, benefit = exposed(nodes, edges, n, (i, j))
        bad = max(0.0, loss - allow * length.sum())
        if (total <= cap and mid <= limit and bad < 1.0e-6) or step == 8 or not len(i):
            break
        # A useful connector has peaks that would prefer opposite ends.
        dif = ds[:, i] - ds[:, j]
        left = np.maximum(0, dif - cost).sum(axis=0)
        right = np.maximum(0, -dif - cost).sum(axis=0)
        pr = (left * right) / np.maximum(0.18, cost) ** 1.25
        which = np.argsort(-pr, kind="stable")[:200]
        if bad > 0:
            worth = np.minimum(bad, benefit) / np.maximum(0.05, cost)
            which = np.unique(np.r_[which, np.argsort(-worth, kind="stable")[:65]])
        u, v = i[which], j[which]
        km = cost[which]
        via = ds[:, u].T[:, :, None] + ds[:, v].T[:, None, :] + km[:, None, None]
        saved = np.maximum(trips - via, 0.0)
        gain = 2 * np.einsum("ijk,jk->i", saved, weight)
        gain_core = 2 * np.einsum("ijk,jk->i", saved[:, :core, :core], center)
        priority = (
            np.minimum(gain, max(0.0, total - cap + 0.002))
            + 0.54 * np.minimum(gain_core, max(0.0, mid - limit + 0.002))
        ) / np.maximum(km, 0.05)
        priority += 0.003 * np.minimum(bad, benefit[which]) / np.maximum(km, 0.05)
        pick = int(priority.argmax())
        if priority[pick] < 0.00085:
            break
        edges.append([int(u[pick]), int(v[pick])])
        keep = np.arange(len(i)) != which[pick]
        i, j, cost = i[keep], j[keep], cost[keep]

    return length.sum() + 3 * bad + 500 * max(0.0, total - cap) + 240 * max(0.0, mid - limit)


def tidy(n, nodes, edges):
    """Contract line ends that have moved onto a junction. Never move a peak."""
    tree = cKDTree(nodes)
    merged = []
    at = []
    for i, point in enumerate(nodes):
        idx = None
        if i >= n:
            for j in sorted(tree.query_ball_point(point, 0.00008)):
                if j < i and math.dist(merged[at[j]], point) < 0.00008:
                    idx = at[j]
                    break
        if idx is None:
            idx = len(merged)
            merged.append(point)
        at.append(idx)
    seen = set()
    out = []
    for a, b in edges:
        x, y = sorted((at[a], at[b]))
        if x != y and (x, y) not in seen:
            out.append([x, y])
            seen.add((x, y))
    nodes[:] = merged
    edges[:] = out


def split_forks(peaks, links):
    """Share the first stretch of two lines leaving the same hub at a narrow angle."""
    stations = np.asarray(peaks)
    nodes = stations.tolist()
    groups = [[] for _ in stations]
    for i, (a, b) in enumerate(links):
        groups[a].append((i, b))
        groups[b].append((i, a))
    forks = []
    for hub, collection in enumerate(groups):
        if len(collection) < 3:
            continue
        for (i, u), (j, v) in combinations(collection, 2):
            center, left, right = stations[hub], stations[u], stations[v]
            du, dv = math.dist(center, left), math.dist(center, right)
            cos_limit = -0.38 * du * dv
            if (left - center) @ (right - center) < cos_limit:
                continue
            pts = stations[[hub, u, v]]
            y = pts.mean(axis=0)
            for _ in range(18):
                p = 1.0 / np.maximum(1e-8, np.sqrt(sq(y - pts)))
                y = (p @ pts) / p.sum()
            if np.sqrt(sq(y - pts)).min() < 0.005:
                continue
            saving = du + dv - np.sqrt(sq(y - pts)).sum()
            if saving > 0.09:
                forks.append((saving, i, j, hub, u, v, y.tolist()))
    used = set()
    changed = []
    for _saving, i, j, hub, u, v, y in sorted(forks, reverse=True):
        if i in used or j in used:
            continue
        used.update((i, j))
        changed.extend(([hub, len(nodes)], [u, len(nodes)], [v, len(nodes)]))
        nodes.append(y)
    return nodes, [e for i, e in enumerate(links) if i not in used] + changed


def compact(n, nodes, edges, pop, w, goal, rounds=4):
    """Shorten the lines, keeping the people they already serve within walking distance.

    Freeze where each person reaches the track (the link and fraction along it).
    Length minimization with those disc constraints is convex. Alternate a few
    primal-dual solves with moving the foot of each walk to the new nearest line.
    """
    x = np.asarray(nodes)
    a, b = np.array(edges).T
    m = len(a)
    for it in range(rounds):
        v = x[b] - x[a]
        # Row i corresponds to the nearest point to house i on each link.
        length2 = np.maximum(1.0e-12, sq(v))
        px = pop[:, 0, None] - x[a, 0]
        py = pop[:, 1, None] - x[a, 1]
        along = np.clip((px * v[:, 0] + py * v[:, 1]) / length2, 0.0, 1.0)
        r = (px - along * v[:, 0]) ** 2 + (py - along * v[:, 1]) ** 2
        k = r.argmin(axis=1)
        ix = np.flatnonzero(r[np.arange(len(k)), k] <= R * R)
        if it == 0 and goal == 0.0:
            goal = w[ix].sum() - 0.0003
        feet = along[ix, k[ix]]
        e = k[ix]
        columns = np.c_[np.r_[a, a[e]], np.r_[b, b[e]]].ravel()
        rows = np.c_[np.r_[np.ones(m), 1.0 - feet], np.r_[-np.ones(m), feet]].ravel()
        operator = csr_matrix(
            (rows, columns, 2 * np.arange(m + len(e) + 1)), shape=(m + len(e), len(x))
        )
        transpose = operator.T.tocsr()
        norm = np.bincount(columns, np.abs(rows), minlength=len(x))
        step = (0.47 / np.maximum(1.0, norm))[:, None]
        step[:n] = 0.0
        z, prev = x.copy(), x.copy()
        p = np.zeros((operator.shape[0], 2))
        homes = pop[ix]
        # Proximal operators for Euclidean length and the walk constraints.
        for _it in range(430):
            p += operator @ (2 * z - prev)
            p[m:] -= homes
            r = np.sqrt(sq(p))
            p[:m] /= np.maximum(r[:m], 1)[:, None]
            p[m:] *= np.maximum(0.0, 1.0 - 0.9987 / np.maximum(r[m:], 1.0e-12))[:, None]
            prev, z = z, np.clip(z - step * (transpose @ p), -30.0, 30.0)
        if np.sqrt(sq(z[a] - z[b])).sum() >= np.sqrt(length2).sum() - 1.0e-4:
            break
        x = z
    nodes[:] = x.tolist()
    feeders(nodes, edges, pop, w, goal)


def feeders(nodes, edges, pop, w, goal, mass=0.0):
    """Add short branches where there is still unmet demand.

    Compare the ridership of a single terminal with that of a shared one at
    the boundary of two walkable areas. Count people along the whole branch.
    Allow early stops only near the goal, when the last ten substantial
    extensions served too few new people per kilometre. After shortening
    lines, a final pass restores lost coverage.
    """
    tree = cKDTree(pop)
    dist2 = np.full(len(pop), np.inf)
    anchor = np.zeros_like(pop)

    def visit(a, b):
        q = projection(np.asarray(a), np.asarray(b), pop)
        delta = sq(q - pop)
        use = delta < dist2
        dist2[use] = delta[use]
        anchor[use] = q[use]

    for a, b in edges:
        visit(nodes[a], nodes[b])
    adj = tree.query_ball_tree(tree, 1.996)
    recent = []
    for _ in range(500):
        old = dist2 <= R * R
        need = goal - w[old].sum()
        if need <= 0:
            break
        benefit = np.minimum(w, need)
        dist = np.sqrt(dist2)
        rank = np.where(old, 0.0, benefit / np.maximum(dist - 0.998, 0.01))
        front = np.argsort(-rank, kind="stable")[:14]
        front = front[rank[front] > 0]
        if not len(front):
            break
        pairs = [(i, j) for i in front for j in adj[i] if j != i and not old[j]]
        end = pop[front]
        if pairs:
            g, h = pop[np.asarray(pairs).T]
            mid = (g + h) * 0.5
            perp = (g - h)[:, ::-1] * [1, -1]
            perp *= np.sqrt(np.maximum(0.0, 0.998**2 / np.maximum(sq(perp), 1.0e-10) - 0.25))[
                :, None
            ]
            end = np.vstack((end, mid - perp, mid + perp))
        tip = pop[front] + (anchor[front] - pop[front]) * (0.998 / dist[front])[:, None]
        end = np.vstack((tip, end))
        end = end[(np.abs(end) <= 30.0).all(axis=1)]
        x, y = np.asarray(nodes)[np.array(edges).T]
        u, v = (y - x).T
        xp = end[:, 0, None] - x[:, 0]
        yp = end[:, 1, None] - x[:, 1]
        along = np.clip((xp * u + yp * v) / np.maximum(u * u + v * v, 1e-14), 0.0, 1.0)
        km2 = (xp - along * u) ** 2 + (yp - along * v) ** 2
        best = km2.argmin(axis=1)
        ix = np.arange(len(end))
        start = x[best] + along[ix, best, None] * (y[best] - x[best])
        length = np.sqrt(km2[ix, best])
        centers = (start + end) * 0.5
        near = tree.query_ball_point(centers, length * 0.5 + 1, return_sorted=True)
        lengths = np.fromiter(map(len, near), count=len(near), dtype=int)
        h = np.repeat(ix, lengths)
        sites = np.concatenate(near).astype(int)
        add = close_to(start[h], end[h], pop[sites]) & ~old[sites]
        gain = np.bincount(h[add], w[sites[add]], minlength=len(end))
        merit = np.minimum(gain, need * 1.05) / np.maximum(length, 0.002)
        k = int(merit.argmax())
        if gain[k] <= 0 or length[k] < 0.0001:
            break
        if mass and length[k] > 0.04:
            recent.append((float(gain[k]) * mass, float(length[k])))
            if len(recent) >= 10:
                riders, addition = np.sum(recent[-10:], axis=0)
                if riders / addition < 7800.0 and w[old].sum() >= max(0.56, 0.90 * goal):
                    break
        j = int(best[k])
        a, b = edges[j]
        if math.dist(nodes[a], start[k]) < 1e-8:
            ix = a
        elif math.dist(nodes[b], start[k]) < 1e-8:
            ix = b
        else:
            ix = len(nodes)
            nodes.append(start[k].tolist())
            edges[j] = [a, ix]
            edges.append([ix, b])
        edges.append([ix, len(nodes)])
        nodes.append(end[k].tolist())
        visit(nodes[ix], nodes[-1])


def sq(x):
    return np.einsum("...i,...i->...", x, x)


def projection(a, b, x):
    v = b - a
    t = np.einsum("...i,...i->...", x - a, v) / np.maximum(sq(v), 1e-14)
    return a + np.clip(t, 0.0, 1.0)[..., None] * v


def close_to(a, b, x):
    return sq(x - projection(a, b, x)) <= R * R


def corners(points):
    """Stops at the intersections of two neighbourhood service discs."""
    u, v = cKDTree(points).query_pairs(1.996, output_type="ndarray").T
    a, b = points[u], points[v]
    mid = (a + b) * 0.5
    perp = (a - b)[:, ::-1] * [1, -1]
    perp *= np.sqrt(0.998**2 / np.maximum(sq(perp), 1e-10) - 0.25)[:, None]
    return np.concatenate([points, mid - perp, mid + perp])


def covers_segment(start, end, hood):
    """For many lines from one origin, form a mask of people within walking distance."""
    x, y = (hood - start).T
    u, v = (end - start).T[:, :, None]
    length_sq = np.maximum(u * u + v * v, 1.0e-12)
    dot = x * u + y * v
    area = x * v - y * u
    hit = (
        (length_sq > 1e-12) & (area * area <= R * R * length_sq) & (dot >= 0.0) & (dot <= length_sq)
    )
    hit |= (x - u) ** 2 + (y - v) ** 2 <= R * R
    hit |= x * x + y * y <= R * R
    return hit


def polish(city, links, price, budget):
    """Bend whole links around busy neighbourhoods, then add feeder lines."""
    n = len(city["peaks"])
    prepared, links = split_forks(city["peaks"], links)
    xy = np.asarray(prepared)
    x = np.asarray(city["people"])
    w = x[:, 2] / x[:, 2].sum()
    pop = x[:, :2]
    targets = corners(pop)
    feasible = (np.abs(targets) <= 30).all(axis=1)
    targets = targets[feasible]
    nodes, edges, users = curve(xy, links, pop, w, targets, price, 0.103)
    if w[users > 0].sum() < budget - 0.07:
        nodes, edges, users = curve(np.asarray(nodes), edges, pop, w, targets, price * 1.14, 0.043)

    feeders(nodes, edges, pop, w, budget, float(x[:, 2].sum()))
    compact(n, nodes, edges, pop, w, 0.0)
    tidy(n, nodes, edges)
    return {"nodes": nodes, "links": edges, "peaks": list(range(n))}


def curve(xy, links, pop, w, targets, price, stretch):
    """Move a bend at a time inside an ellipse set by a stretch allowance."""
    users = np.zeros(len(pop), dtype=int)
    paths = []
    for a, b in links:
        start, end = xy[a], xy[b]
        direct = np.linalg.norm(start - end)
        allow = min(1.35, stretch * direct)
        near = np.where(close_to(start, end, pop))[0]
        users[near] += 1
        radius = 0.5 * np.sqrt(allow * (allow + 2 * direct))
        idx = np.where(sq(pop - projection(start, end, pop)) <= (radius + 1.01) ** 2)[0]
        hood = pop[idx]
        mask = sq(targets - (start + end) * 0.5) <= ((direct + allow) * 0.5) ** 2
        t = targets[mask]
        dist = np.sqrt(sq(t - start)) + np.sqrt(sq(t - end)) - direct
        u = t[(dist > 1e-6) & (dist < allow)]
        if len(near):
            m = projection(start, end, hood)
            via = hood + (m - hood) * (0.998 / np.maximum(np.sqrt(sq(m - hood)), 0.998))[:, None]
            u = np.vstack((u, via))
        u = np.vstack(((start + end) * 0.5, u))
        det = np.sqrt(sq(u - start)) + np.sqrt(sq(u - end)) - direct
        good = (
            ((det > 1.0e-7) | (np.arange(len(u)) == 0))
            & (det < allow)
            & (np.abs(u) <= 30).all(axis=1)
        )
        det, u = det[good], u[good]
        cover = covers_segment(start, u, hood) | covers_segment(end, u, hood)
        paths.append([a, b, u, det, idx, cover, 0])
    for _ in range(3):
        for row in paths:
            a, b, u, det, idx, cover, now = row
            users[idx] -= cover[now]
            value = cover @ (w[idx] * (users[idx] == 0))
            choice = np.argmax(value - price * det)
            users[idx] += cover[choice]
            row[-1] = choice
    nodes = xy.tolist()
    edges = []
    for a, b, u, _det, _idx, _cover, now in paths:
        if now == 0:
            edges.append([a, b])
        else:
            edges.extend(([a, len(nodes)], [len(nodes), b]))
            nodes.append(u[now].tolist())
    return nodes, edges, users


def bridge_cost(adj):
    """Before adding feeder stops every vertex is essential. Count all bridges."""
    n = len(adj)
    order = [0] * n
    clock = 0
    loss = 0.0

    def visit(a, p):
        nonlocal loss, clock
        clock += 1
        low = order[a] = clock
        for b, length in adj[a].items():
            if b == p:
                continue
            if order[b]:
                low = min(low, order[b])
            else:
                k = visit(b, a)
                if k > order[a]:
                    loss += length
                low = min(low, k)
        return low

    visit(0, -1)
    return loss if clock == n else math.inf


def topology(city, init, seed, steps, profile):
    """Simulated annealing over lines between peaks.

    Penalize length, critical links and mean detour. The reward for people
    near a segment uses a soft planning radius because the detailed alignment
    comes later. The coverage counter charges each person only once. A change
    is undone if it disconnects the network or fails the temperature test.
    All schedules use step counts, with a separate fixed seed per start.
    """
    rand = random.Random(seed)
    peaks = np.asarray(city["peaks"])
    people = np.asarray(city["people"])
    n = len(peaks)
    d = cdist(peaks, peaks)
    homes = people[:, :2]
    w = people[:, 2] / people[:, 2].sum()
    pop = w @ (cdist(homes, peaks) < 5)
    sparse = sparse_fraction(people, peaks)
    bridge_limit = min(0.32, max(0.007, 1.65 * sparse - 0.055))
    detour_target = 1.313 + 0.15 * min(1, sparse * 3.8)
    service_value = min(
        455.0, max(90.0, (0.205 / (w @ w)) - 85.0 + 55.0 * min(people[:, 2].sum() / 6.0e6, 1.0))
    )
    direct_bias, prize_scale, reach = profile
    detour_target += direct_bias
    service_value *= prize_scale
    c = np.clip(np.sqrt(pop / 0.045), 0.45, 1.4)
    mix = 0.42 + 0.58 * np.outer(c, c)
    np.fill_diagonal(mix, 0)
    inv = mix / (mix.sum() * np.maximum(d, 0.1))
    all_edges = [tuple(sorted(map(int, q))) for q in init]
    near = [[int(j) for j in np.argsort(row)[1:10]] for row in d]
    pairs = sorted(
        set(all_edges) | {(min(i, j), max(i, j)) for i, row in enumerate(near) for j in row}
    )
    ids = {e: i for i, e in enumerate(pairs)}
    lengths = [float(d[a, b]) for a, b in pairs]
    neighbors = [[] for _ in range(n)]
    covers = []
    for k, (a, b) in enumerate(pairs):
        neighbors[a].append(k)
        neighbors[b].append(k)
        covers.append(np.flatnonzero(sq(homes - projection(peaks[a], peaks[b], homes)) <= reach**2))
    usage = np.zeros(len(homes), np.int16)
    m = np.zeros_like(d)
    adj = [{} for _ in range(n)]
    active = [False] * len(pairs)
    links = []
    km = covered = 0.0

    def add(k):
        nonlocal km, covered
        a, b = pairs[k]
        adj[a][b] = adj[b][a] = m[a, b] = m[b, a] = lengths[k]
        active[k] = True
        links.append(k)
        km += lengths[k]
        j = covers[k]
        covered += w[j[usage[j] == 0]].sum()
        usage[j] += 1

    def drop(k):
        nonlocal km, covered
        a, b = pairs[k]
        del adj[a][b], adj[b][a]
        m[a, b] = m[b, a] = 0
        active[k] = False
        links.remove(k)
        km -= lengths[k]
        j = covers[k]
        usage[j] -= 1
        covered -= w[j[usage[j] == 0]].sum()

    def evaluate(penalty):
        broken = bridge_cost(adj)
        if broken == math.inf:
            return math.inf, math.inf, math.inf
        mean = float(np.sum(floyd_warshall(m, directed=False) * inv))
        det = max(0.0, mean - detour_target)
        cut = max(0.0, broken - bridge_limit * km)
        return (
            km
            - service_value * covered
            + penalty * (1.3 * cut + 0.08 * cut * cut + 210 * det + 6600 * det * det),
            mean,
            broken / km,
        )

    for e in all_edges:
        add(ids[e])
    energy, mean, cut = evaluate(1.0)
    best = (energy, links[:], mean, cut, km, covered)
    for it in range(steps):
        # Permit temporary dead ends early. Require full penalties for an incumbent.
        level = min(1.0, (it // 800) / 14.0)
        penalty = 0.055 + 0.945 * level**1.8
        if it % 800 == 0:
            energy, _, _ = evaluate(penalty)
        temp = 2.85 * (0.045 / 2.85) ** (it / steps)
        k = rand.choice(links)
        a, b = pairs[k]
        mode = rand.random()
        minus, plus = (), ()
        if mode < 0.18:
            minus = (k,)
        elif mode < 0.34:
            plus = (rand.randrange(len(pairs)),)
        elif mode < 0.74:
            if len(adj[a]) == 1 or (len(adj[b]) > 1 and rand.random() < 0.5):
                group = neighbors[a]
            else:
                group = neighbors[b]
            minus, plus = (k,), (rand.choice(group),)
        elif mode < 0.875:
            # Lift a stop out of its current route and try the next corridor.
            if len(adj[a]) != 2:
                a, b = b, a
            if len(adj[a]) != 2:
                continue
            c = next(x for x in adj[a] if x != b)
            u = rand.choice(near[a][:6])
            v = rand.choice(list(adj[u]))
            if a in (u, v) or {u, v} == {b, c}:
                continue
            pairs_out = [(a, b), (a, c), (u, v)]
            pairs_in = [(b, c), (u, a), (v, a)]
            minus = tuple(ids[(min(s, t), max(s, t))] for s, t in pairs_out)
            plus = tuple(ids.get((min(s, t), max(s, t))) for s, t in pairs_in)
            if None in plus:
                continue
        else:
            h = rand.choice(links)
            if rand.random() < 0.7:
                t = rand.choice(near[a])
                j = rand.choice(list(adj[t]))
                h = ids[(min(t, j), max(t, j))]
            u, v = pairs[h]
            if rand.random() < 0.5:
                u, v = v, u
            one, two = ids.get((min(a, u), max(a, u))), ids.get((min(b, v), max(b, v)))
            if one is None or two is None or one == two:
                continue
            minus, plus = (h, k), (one, two)
        if any(active[j] for j in plus):
            continue
        for j in plus:
            add(j)
        for j in minus:
            drop(j)
        test, md, bc = evaluate(penalty)
        if test <= energy or rand.random() < math.exp((energy - test) / temp):
            energy = test
            if level >= 1.0 and energy < best[0]:
                best = (energy, links[:], md, bc, km, covered)
        else:
            for j in plus:
                drop(j)
            for j in minus:
                add(j)

    return best[0], [list(pairs[j]) for j in best[1]]


if __name__ == "__main__":
    with open(sys.argv[1]) as inp:
        answer = design(json.load(inp))
    # Discard sub-millimetre variation between numerical libraries when
    # reporting new junctions. Keep each original stop exactly as supplied.
    nodes = answer["nodes"]
    for i in range(len(answer["peaks"]), len(nodes)):
        nodes[i] = [round(coord, 7) or 0.0 for coord in nodes[i]]
    with open(sys.argv[2], "w") as out:
        json.dump(answer, out)
