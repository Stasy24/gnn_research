import json
from pathlib import Path

from .graph import MallGraph
from .models import Edge, Node, Shop

DATA = Path(__file__).parent / "data" / "mall.json"


class Catalog:
    def __init__(self, shops: list[Shop]):
        self.shops = {s.id: s for s in shops}

    def search(self, q: str | None = None, category: str | None = None, floor: int | None = None) -> list[Shop]:
        out = list(self.shops.values())
        if q:
            ql = q.casefold()
            out = [s for s in out if ql in s.name.casefold() or ql in s.category.casefold()]
        if category:
            out = [s for s in out if s.category.casefold() == category.casefold()]
        if floor is not None:
            out = [s for s in out if s.floor == floor]
        return out


def load(path: Path = DATA) -> tuple[MallGraph, Catalog]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    graph = MallGraph([Node(**n) for n in raw["nodes"]], [Edge(**e) for e in raw["edges"]])
    shops = [Shop(**s) for s in raw["shops"]]
    for s in shops:
        if s.node_id not in graph.nodes:
            raise ValueError(f"Shop {s.id} references unknown node {s.node_id}")
    return graph, Catalog(shops)
