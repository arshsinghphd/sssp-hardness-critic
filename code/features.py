"""Global features of a parent graph: distances, counts and tree shape.

The score depends on which edges lie on shortest paths from the source and
on how many negative edges those paths cross. A local reader cannot see
that, so these features are computed once per parent and given to the
models.

For each parent graph this module computes:
    dist       shortest distance from vertex 0 to each vertex
    neg        the fewest negative edges on a shortest path to each vertex
    on_sp      1 for each edge (u, v) that lies on some shortest path to v
    parent     the edge that gives each vertex its shortest distance in a
               fixed shortest-path tree, as an index into the edge list,
               or -1 for vertex 0 and unreachable vertices
    depth      the number of edges on the path from vertex 0 to each vertex
               in that tree
    tree_neg   1 for each edge that is a tree edge and is negative

neg counts every negative edge on the path, including the first and last.
The paper's neg(G) (Dinitz and Itzhak, 2017, Section 3) leaves those two
out, so these values can be one higher than the paper's.

The tree is fixed by the first shortest path found for each vertex. It is
one of possibly many shortest-path trees, so on_sp covers all ties and
tree_neg covers one choice.

The graph must have no negative cycle reachable from vertex 0. Every parent
in the logs satisfies this.

Functions:
    parent_features  return the per-vertex and per-edge features
"""


def parent_features(n, edges):
    """Return the distance, count, tree and shortest-path features.

    The distances and counts are found with Bellman-Ford, keeping the pair
    (distance, negative count) and preferring the smaller distance and then
    the smaller count. The tree records, for each vertex, the edge that last
    improved its distance.

    Args:
        n: The number of vertices.
        edges: The parent's edge list, as (u, v, w) triples, in the order
            the search uses. Per-edge results are returned in this order.

    Returns:
        A dict with keys "dist", "neg", "parent", "depth" (lists of length
        n), and "on_sp" and "tree_neg" (lists of 0/1 values, one per edge).

    Raises:
        ValueError: If a negative cycle is reachable from vertex 0.
    """
    inf = float("inf")
    dist = [inf] * n
    neg = [0] * n
    parent = [-1] * n
    dist[0] = 0
    for _ in range(n - 1):
        changed = False
        for i, (u, v, w) in enumerate(edges):
            if dist[u] == inf:
                continue
            cand = (dist[u] + w, neg[u] + (w < 0))
            if cand < (dist[v], neg[v]):
                dist[v], neg[v] = cand
                parent[v] = i
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if dist[u] != inf and dist[u] + w < dist[v]:
            raise ValueError("a negative cycle is reachable from vertex 0")

    depth = [0] * n
    for v in range(n):
        d, x = 0, v
        while x != 0 and parent[x] != -1 and d <= n:
            x = edges[parent[x]][0]
            d += 1
        depth[v] = d if dist[v] != inf else 0

    on_sp = [
        1 if dist[u] != inf and dist[u] + w == dist[v] else 0
        for u, v, w in edges
    ]
    tree_neg = [
        1 if parent[v] == i and w < 0 else 0
        for i, (u, v, w) in enumerate(edges)
    ]
    return {
        "dist": dist,
        "neg": neg,
        "parent": parent,
        "depth": depth,
        "on_sp": on_sp,
        "tree_neg": tree_neg,
    }
