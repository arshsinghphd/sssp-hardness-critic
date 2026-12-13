"""Mutations for the MAP-Elites search.

A mutation is a small change to a copy of a graph. Each mutated graph
must follow two rules:

Rule 1: dot 0 can reach every other dot.
Rule 2: if the graph is in the half of the grid with no negative
        cycles, it must still have none. (The other half allows
        negative cycles, so Rule 2 does not apply there.)

Which checks each mutation needs:

    Mutation                    Rule 1      Rule 2
    --------------------------  ----------  ----------
    Remove an edge              check       safe
    Add an edge                 safe        check
    Lower a weight              safe        check
    Raise a weight              safe        safe
    Flip positive to negative   safe        check
    Flip negative to positive   safe        safe

Why:

- Removing an edge can cut off a dot, so Rule 1 must be checked. It
  cannot create a negative cycle, because it only removes arrows.
- Adding an edge or lowering a weight can push a cycle's total below
  zero, so Rule 2 must be checked. Neither can cut off a dot.
- Raising a weight can only raise the total of each cycle it lies on,
  so it is safe for both rules.
- A flip is either a lower (positive to negative) or a raise (negative
  to positive), so the rules above apply.

A negative cycle is a loop of edges whose weights add up to less than
zero. Shortest paths are undefined on such a loop.
"""
