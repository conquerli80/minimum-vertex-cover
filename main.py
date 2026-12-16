import sys, os

def max_clique(adj, n):
    # BBMC branch and bound with greedy coloring, bitsets as ints
    best = [0]
    order = sorted(range(n), key=lambda v: -bin(adj[v]).count('1'))
    remap = [0]*n
    for i, v in enumerate(order):
        remap[v] = i
    a = [0]*n
    for i, v in enumerate(order):
        m = 0
        nb = adj[v]
        while nb:
            b = nb & -nb
            m |= 1 << remap[b.bit_length()-1]
            nb ^= b
        a[i] = m & ~(1 << i)

    def color_sort(P):
        verts = []
        colors = []
        p = P
        color = 0
        while p:
            color += 1
            q = p
            while q:
                b = q & -q
                v = b.bit_length()-1
                verts.append(v)
                colors.append(color)
                p ^= b
                q ^= b
                q &= ~a[v]
        return verts, colors

    # greedy clique lower bound first, so branch-and-bound prunes earlier
    cand = (1 << n) - 1
    greedy = 0
    while cand:
        v = max((i for i in range(n) if cand >> i & 1), key=lambda i: bin(a[i] & cand).count('1'))
        greedy += 1
        cand &= a[v]
    best[0] = greedy

    sys.setrecursionlimit(10000)
    def expand(depth, P):
        verts, colors = color_sort(P)
        for i in range(len(verts)-1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = verts[i]
            newP = P & a[v]
            if newP:
                expand(depth+1, newP)
            elif depth+1 > best[0]:
                best[0] = depth+1
            P ^= (1 << v)
    if n:
        expand(0, (1 << n) - 1)
    return best[0]

def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ''
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        try:
            n = next(it); m = next(it)
        except StopIteration:
            break
        adj = [0]*n
        for _ in range(m):
            u = next(it); v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        # complement graph (no self loops); isolated-in-original vertices
        # are universal in complement and always in MIS, handled naturally
        full = (1 << n) - 1
        comp = [full & ~adj[i] & ~(1 << i) for i in range(n)]
        out.append(str(n - max_clique(comp, n)))
    return '\n'.join(out) + ('\n' if out else '')

def main():
    if os.path.isdir('/input'):
        files = sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        if files:
            os.makedirs('/output', exist_ok=True)
            for f in files:
                with open('/input/'+f) as fh:
                    res = solve_text(fh.read())
                with open('/output/'+f[:-3]+'.out', 'w') as fh:
                    fh.write(res)
            return
    sys.stdout.write(solve_text(sys.stdin.read()))

if __name__ == '__main__':
    main()
