import operator
from collections import deque
from functools import lru_cache

class Node:
    def __init__(self, v):
        self.v, self.next = v, None

class LinkedList:
    def __init__(self):
        self.head, self.n = None, 0

    def push(self, v):
        x = Node(v)
        x.next, self.head = self.head, x
        self.n += 1

    def reverse(self):
        prev, cur = None, self.head
        while cur:
            cur.next, prev, cur = prev, cur, cur.next
        self.head = prev

    def items(self):
        out, c = [], self.head
        while c:
            out.append(c.v)
            c = c.next
        return out

def insert(node, v):                      # BST node = [value, left, right]
    if node is None:
        return [v, None, None]
    i = 1 if v < node[0] else 2
    node[i] = insert(node[i], v)
    return node

inorder = lambda t: inorder(t[1]) + [t[0]] + inorder(t[2]) if t else []
height = lambda t: 1 + max(height(t[1]), height(t[2])) if t else 0

ll = LinkedList()
for v in [5, 3, 8, 1]:
    ll.push(v)
print("linked list:", ll.items(), "length", ll.n)
ll.reverse()
print("reversed   :", ll.items())

root = None
for v in [50, 30, 70, 20, 40, 60, 80, 35]:
    root = insert(root, v)
print("\nBST inorder:", inorder(root), "| height", height(root))

graph = {"A": ["B", "C"], "B": ["D"], "C": ["D", "E"], "D": ["F"], "E": ["F"], "F": []}

def bfs(s):
    seen, q, order = {s}, deque([s]), []
    while q:
        u = q.popleft()
        order.append(u)
        for w in graph[u]:
            if w not in seen:
                seen.add(w)
                q.append(w)
    return order

def dfs(u, seen=None):
    seen = [] if seen is None else seen
    seen.append(u)
    for w in graph[u]:
        if w not in seen:
            dfs(w, seen)
    return seen

print("\ngraph BFS:", bfs("A"), "| DFS:", dfs("A"))

indeg = {u: 0 for u in graph}
for u in graph:
    for w in graph[u]:
        indeg[w] += 1
order, q = [], deque(u for u in graph if indeg[u] == 0)
while q:
    u = q.popleft()
    order.append(u)
    for w in graph[u]:
        indeg[w] -= 1
        if indeg[w] == 0:
            q.append(w)
print("topological order:", order)

dist = {u: float("inf") for u in graph}
dist["A"] = 0
for u in bfs("A"):
    for w in graph[u]:
        dist[w] = min(dist[w], dist[u] + 1)
print("steps from A:", dist)

ops, stack = {"+": operator.add, "*": operator.mul}, []
for tok in "3 4 + 2 *".split():
    if tok.isdigit():
        stack.append(int(tok))
    else:
        b, a = stack.pop(), stack.pop()
        stack.append(ops[tok](a, b))
print("\npostfix 3 4 + 2 * =", stack[0])

@lru_cache(None)
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

print("memoised fibonacci(40) =", fib(40))

groups = {}
for w in ["tea", "eat", "tan", "nat", "bat", "ate"]:
    groups.setdefault("".join(sorted(w)), []).append(w)
print("anagram groups:", list(groups.values()))

matrix = [[2, 0, 1], [1, 3, 2], [0, 1, 4]]
print("row sums", [sum(r) for r in matrix], "| column sums", [sum(c) for c in zip(*matrix)],
      "| trace", sum(matrix[i][i] for i in range(3)))
