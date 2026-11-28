from pydantic import BaseModel, Field


class Node(BaseModel):
    id: str
    x: float
    y: float
    floor: int
    kind: str = "corridor"  # corridor | entrance | stairs | escalator | elevator


class Edge(BaseModel):
    a: str
    b: str
    accessible: bool = True  # false for stairs/escalators (not wheelchair-friendly)
    cost: float | None = None  # override; default = euclid distance (same floor) or 15 m penalty


class Shop(BaseModel):
    id: str
    name: str
    category: str
    floor: int
    node_id: str
    hours: str | None = None


class Position(BaseModel):
    x: float
    y: float
    floor: int


class RouteRequest(BaseModel):
    to_shop_id: str
    from_node: str | None = None
    from_position: Position | None = None
    accessible: bool = False


class RouteStep(BaseModel):
    node_id: str
    x: float
    y: float
    floor: int
    kind: str


class RouteResponse(BaseModel):
    distance_m: float = Field(description="Approximate path length incl. floor-change penalties")
    steps: list[RouteStep]
