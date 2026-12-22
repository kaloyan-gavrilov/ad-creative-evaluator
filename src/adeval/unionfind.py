"""Minimal union-find, used to merge items that are connected by some evidence."""

from collections import defaultdict
from collections.abc import Iterable


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        self._parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[str]]:
        members = defaultdict(list)
        for item in self._parent:
            members[self.find(item)].append(item)
        return sorted(sorted(group) for group in members.values())
