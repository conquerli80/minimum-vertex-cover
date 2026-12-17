import sys, os
sys.setrecursionlimit(10000)
_BIT = [1 << i for i in range(256)]
_TT = bytes.maketrans(b'\x00\x01', b'01')

# Exact minimum vertex cover, pure Python stdlib, int bitsets.
# Per connected component, dispatch by structure/density (MVC = k - alpha,
# alpha = maximum independent set size):
#  - bipartite: Koenig, MVC = maximum matching (greedy + Kuhn, smaller side)
#  - sparse: MIS branch-and-reduce (isolated / leaf / triangle / degree-2
#    folding reductions, branch on max-degree vertex), with a node budget
#    that falls back to BBMC so clique-ring type graphs cannot explode it
#  - denser: BBMC max-clique branch-and-bound on the complement with greedy
#    coloring bound (degree-order coloring when it beats label-order at the
#    root and degrees vary), seeded by a greedy independent set improved by
#    (1,2)-swap local search on sparse-ish cores
# A tight root coloring bound short-circuits the sparse path (clique rings).
# Self-loops force their vertex into every cover.

def _bipartite_mvc(adj, verts, color, comp, c0):
    side = 0 if c0 * 2 <= len(verts) else 1
    left = [v for v in verts if color[v] == side]
    match_r = {}
    matched_l = set()
    for u in left:
        nb = adj[u] & comp
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if v not in match_r:
                match_r[v] = u
                matched_l.add(u)
                break
    def try_k(u, seen):
        nb = adj[u] & comp
        while nb:
            b = nb & -nb
            v = b.bit_length() - 1
            nb ^= b
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or try_k(match_r[v], seen):
                match_r[v] = u
                return True
        return False
    matching = len(match_r)
    for u in left:
        if u not in matched_l and try_k(u, set()):
            matching += 1
    return matching

def _greedy_is(adj, verts, n):
    deg = [0] * n
    mindeg = 999
    maxdeg = 0
    low = 0
    for v in verts:
        d = adj[v].bit_count()
        deg[v] = d
        if d < mindeg:
            mindeg = d
        if d > maxdeg:
            maxdeg = d
        if d <= 2:
            low += 1
    order = sorted(verts, key=deg.__getitem__)
    blocked = 0
    best = 0
    mask = 0
    for v in order:
        if not (blocked >> v) & 1:
            best += 1
            blocked |= adj[v] | (1 << v)
            mask |= 1 << v
    return best, order, mindeg, maxdeg, low, mask

def _local_improve(adj, comp, order, S):
    # (1,2)-swap local search: swap in a vertex with exactly one neighbour
    # in S if that frees another vertex, growing |S| by one each round
    for _ in range(30):
        outside = comp & ~S
        ones = 0
        twos = 0
        mm = S
        while mm:
            b = mm & -mm
            u = b.bit_length() - 1
            mm ^= b
            nb = adj[u] & outside
            twos |= ones & nb
            ones ^= nb
        exactly1 = ones & ~twos
        if not exactly1:
            break
        grew = False
        mm = exactly1
        while mm and not grew:
            b = mm & -mm
            v = b.bit_length() - 1
            mm ^= b
            u = (adj[v] & S).bit_length() - 1
            S2 = (S & ~(1 << u)) | (1 << v)
            blocked = S2
            mm2 = S2
            while mm2:
                bb = mm2 & -mm2
                x = bb.bit_length() - 1
                mm2 ^= bb
                blocked |= adj[x]
            free = comp & ~blocked
            if free:
                for w in order:
                    if (free >> w) & 1:
                        S2 |= 1 << w
                        free &= ~(adj[w] | (1 << w))
                S = S2
                grew = True
        if not grew:
            break
    return S.bit_count()

class _Budget(Exception):
    pass

def _alpha_branch(adj, alive, best, budget):
    best_ref = [best]
    nodes = [0]
    def rec(adj, alive, chosen):
        nodes[0] += 1
        if nodes[0] > budget:
            raise _Budget()
        while True:
            if chosen + alive.bit_count() <= best_ref[0]:
                return
            action = None
            maxv = -1
            maxd = 0
            mm = alive
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                mm ^= b
                nb = adj[v] & alive
                d = nb.bit_count()
                if d == 0:
                    action = (0, v, nb)
                    break
                if d == 1:
                    action = (1, v, nb)
                    break
                if d == 2 and action is None:
                    action = (2, v, nb)
                if d > maxd:
                    maxd = d
                    maxv = v
            if action is None:
                break
            kind, v, nb = action
            if kind == 0:
                chosen += 1
                alive &= ~(1 << v)
                continue
            if kind == 1:
                u = (nb & -nb).bit_length() - 1
                chosen += 1
                alive &= ~((1 << v) | (1 << u))
                continue
            b1 = nb & -nb
            u = b1.bit_length() - 1
            w = (nb ^ b1).bit_length() - 1
            if (adj[u] >> w) & 1:
                chosen += 1
                alive &= ~((1 << v) | (1 << u) | (1 << w))
                continue
            # degree-2 folding: merge u, w into v; alpha grows by one
            new_nb = ((adj[u] | adj[w]) & alive) & ~((1 << v) | (1 << u) | (1 << w))
            adj = adj[:]
            mm2 = new_nb
            while mm2:
                b = mm2 & -mm2
                x = b.bit_length() - 1
                mm2 ^= b
                adj[x] = (adj[x] & ~((1 << u) | (1 << w))) | (1 << v)
            adj[v] = new_nb
            alive &= ~((1 << u) | (1 << w))
            chosen += 1
        if not alive:
            if chosen > best_ref[0]:
                best_ref[0] = chosen
            return
        v = maxv
        rec(adj, alive & ~(adj[v] | (1 << v)), chosen + 1)
        rec(adj, alive & ~(1 << v), chosen)
    try:
        rec(adj[:], alive, 0)
    except _Budget:
        return None, best_ref[0]
    return best_ref[0], best_ref[0]

def _alpha_bbmc(adj, alive, n, best, order_deg, avg, mindeg, maxdeg, root_a=None):
    full = (1 << n) - 1
    a = root_a if root_a is not None else [full & ~adj[i] & ~(1 << i) for i in range(n)]
    best_ref = [best]
    def color_bit(P):
        vs = []
        colors = []
        p = P
        color = 0
        va = vs.append
        ca = colors.append
        while p:
            color += 1
            q = p
            while q:
                b = q & -q
                v = b.bit_length() - 1
                va(v)
                ca(color)
                p ^= b
                q ^= b
                q &= ~a[v]
        return vs, colors
    verts_root, colors_root = color_bit(alive)
    if colors_root[-1] <= best:
        return best
    color_sort = color_bit
    if avg <= 10.0 and 12 <= alive.bit_count() <= 64 and mindeg < maxdeg:
        rank = [0] * n
        for i, v in enumerate(order_deg):
            rank[v] = i
        def color_deg(P):
            vs = []
            mm = P
            while mm:
                b = mm & -mm
                vs.append(b.bit_length() - 1)
                mm ^= b
            vs.sort(key=rank.__getitem__)
            classes = []
            for v in vs:
                av = a[v]
                for cls in classes:
                    if not (av & cls[0]):
                        cls[0] |= 1 << v
                        cls[1].append(v)
                        break
                else:
                    classes.append([1 << v, [v]])
            vs2 = []
            colors = []
            for i, cls in enumerate(classes):
                vs2.extend(cls[1])
                colors.extend([i + 1] * len(cls[1]))
            return vs2, colors
        vd, cd = color_deg(alive)
        if cd[-1] <= best:
            return best
        if cd[-1] < colors_root[-1]:
            color_sort = color_deg
            verts_root, colors_root = vd, cd
    def expand(depth, P, vs=None, colors=None):
        if vs is None:
            vs, colors = color_sort(P)
        for i in range(len(vs) - 1, -1, -1):
            if depth + colors[i] <= best_ref[0]:
                return
            v = vs[i]
            newP = P & a[v]
            if newP:
                expand(depth + 1, newP)
            elif depth + 1 > best_ref[0]:
                best_ref[0] = depth + 1
            P ^= (1 << v)
    expand(0, alive, verts_root, colors_root)
    return best_ref[0]

def _alpha_bbmc_remap(adj, comp, verts):
    # original-style BBMC (degree remap + max-degree greedy); used only for
    # out-of-spec large components where degree-order coloring / local
    # search overhead grows faster than the search it saves
    k = len(verts)
    idx = [0] * len(adj)
    for i, v in enumerate(verts):
        idx[v] = i
    sub = [0] * k
    for i, v in enumerate(verts):
        m = 0
        nb = adj[v] & comp
        while nb:
            b = nb & -nb
            m |= 1 << idx[b.bit_length() - 1]
            nb ^= b
        sub[i] = m & ~(1 << i)
    full = (1 << k) - 1
    comp_adj = [full & ~sub[i] & ~(1 << i) for i in range(k)]
    order = sorted(range(k), key=lambda v: -comp_adj[v].bit_count())
    remap = [0] * k
    for i, v in enumerate(order):
        remap[v] = i
    a = [0] * k
    for i, v in enumerate(order):
        m = 0
        nb = comp_adj[v]
        while nb:
            b = nb & -nb
            m |= 1 << remap[b.bit_length() - 1]
            nb ^= b
        a[i] = m
    cand = full
    best = 0
    while cand:
        bv = -1
        bd = -1
        mm = cand
        while mm:
            b = mm & -mm
            v = b.bit_length() - 1
            mm ^= b
            d = (a[v] & cand).bit_count()
            if d > bd:
                bd = d
                bv = v
        best += 1
        cand &= a[bv]
    best_ref = [best]
    def color_sort(P):
        vs = []
        colors = []
        p = P
        color = 0
        va = vs.append
        ca = colors.append
        while p:
            color += 1
            q = p
            while q:
                b = q & -q
                v = b.bit_length() - 1
                va(v)
                ca(color)
                p ^= b
                q ^= b
                q &= ~a[v]
        return vs, colors
    def expand(depth, P):
        vs, colors = color_sort(P)
        for i in range(len(vs) - 1, -1, -1):
            if depth + colors[i] <= best_ref[0]:
                return
            v = vs[i]
            newP = P & a[v]
            if newP:
                expand(depth + 1, newP)
            elif depth + 1 > best_ref[0]:
                best_ref[0] = depth + 1
            P ^= (1 << v)
    if k:
        expand(0, full)
    return best_ref[0]

def _alpha_component(adj, comp, verts, n, avg):
    k = len(verts)
    if k > 48 and avg > 6.0:
        return _alpha_bbmc_remap(adj, comp, sorted(verts))
    best, order_deg, mindeg, maxdeg, low, gmask = _greedy_is(adj, verts, n)
    branch_ok = avg <= 3.6 or (avg <= 5.0 and (low * 12 >= k or maxdeg >= 2.5 * avg)) or (k > 48 and avg <= 6.0)
    if branch_ok:
        if k >= 12 and best * 3 <= k:
            # tight coloring bound => clique-ring type graph; BBMC proves it
            # instantly where branch-and-reduce would explode
            full = (1 << n) - 1
            a = [full & ~adj[i] & ~(1 << i) for i in range(n)]
            p = comp
            colors = 0
            while p:
                colors += 1
                q = p
                while q:
                    b = q & -q
                    v = b.bit_length() - 1
                    p ^= b
                    q ^= b
                    q &= ~a[v]
            if colors <= best:
                return best
            if colors - best <= 2:
                return _alpha_bbmc(adj, comp, n, best, order_deg, avg, mindeg, maxdeg, a)
        res, best2 = _alpha_branch(adj, comp, best, 30000 if k > 48 else max(250, 6 * k))
        if res is not None:
            return res
        if k > 48:
            return _alpha_bbmc_remap(adj, comp, sorted(verts))
        return _alpha_bbmc(adj, comp, n, best2, order_deg, avg, mindeg, maxdeg)
    if avg <= 12.0 and 20 <= k <= 48:
        best = max(best, _local_improve(adj, comp, order_deg, gmask))
    return _alpha_bbmc(adj, comp, n, best, order_deg, avg, mindeg, maxdeg)

def _mvc(adj, n, forced):
    total = forced.bit_count()
    unvisited = ((1 << n) - 1) & ~forced
    color = [-1] * n
    while unvisited:
        b = unvisited & -unvisited
        comp = 0
        verts = []
        layer = b
        c = 0
        bip = True
        degsum = 0
        c0 = 0
        unvisited ^= b
        while layer:
            if c == 0:
                c0 += layer.bit_count()
            nxt = 0
            mm = layer
            while mm:
                bb = mm & -mm
                v = bb.bit_length() - 1
                mm ^= bb
                verts.append(v)
                color[v] = c
                degsum += (adj[v] & ~forced).bit_count()
                if adj[v] & layer:
                    bip = False
                nxt |= adj[v]
            comp |= layer
            nxt &= unvisited
            unvisited &= ~nxt
            layer = nxt
            c ^= 1
        k = len(verts)
        if k == 1:
            continue
        if degsum == k * (k - 1):
            total += k - 1
            continue
        if bip:
            total += _bipartite_mvc(adj, verts, color, comp, c0)
        else:
            total += k - _alpha_component(adj, comp, verts, n, degsum / k)
    return total

def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ''
    out = []
    i = 1
    nd = len(data)
    bit = _BIT
    for _ in range(data[0]):
        if i + 1 >= nd:
            break
        n = data[i]
        m = data[i + 1]
        i += 2
        seg = data[i:i + 2 * m]
        i += 2 * m
        forced = 0
        if m > 3 * n and n:
            rows = [bytearray(n) for _ in range(n)]
            for u, v in zip(seg[0::2], seg[1::2]):
                rows[u][v] = 1
                rows[v][u] = 1
            adj = []
            for v, r in enumerate(rows):
                if r[v]:
                    forced |= bit[v] if v < 256 else 1 << v
                adj.append(int(bytes(r)[::-1].translate(_TT), 2))
        else:
            adj = [0] * n
            if n <= 256:
                for u, v in zip(seg[0::2], seg[1::2]):
                    adj[u] |= bit[v]
                    adj[v] |= bit[u]
            else:
                for u, v in zip(seg[0::2], seg[1::2]):
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
            for v, row in enumerate(adj):
                if row & (bit[v] if v < 256 else 1 << v):
                    forced |= bit[v] if v < 256 else 1 << v
        out.append(str(_mvc(adj, n, forced)))
    return '\n'.join(out) + ('\n' if out else '')

def main():
    if os.path.isdir('/input'):
        files = sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        if files:
            os.makedirs('/output', exist_ok=True)
            for f in files:
                with open('/input/' + f, 'rb') as fh:
                    res = solve_text(fh.read())
                with open('/output/' + f[:-3] + '.out', 'w') as fh:
                    fh.write(res)
            return
    sys.stdout.write(solve_text(sys.stdin.buffer.read()))

if __name__ == '__main__':
    main()
