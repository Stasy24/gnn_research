import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .catalog import load
from .graph import NoRoute
from .localization.embedder import ThumbnailEmbedder
from .localization.index import VectorIndex
from .localization.locator import Locator, aggregate_sweep
from .models import RouteRequest, RouteResponse, RouteStep, Shop
from .service_api import router as service_router

app = FastAPI(title="Mall Routing Service", description="Learned dynamic edge weights + Dijkstra/A*/ALT with a classic fallback")
app.include_router(service_router)
app.mount("/demo", StaticFiles(directory=Path(__file__).parent / "static" / "demo", html=True), name="demo")
graph, catalog = load()

# Localizer is configured via env: MAP_INDEX (path to .npz), EMBEDDER=dino|thumb
locator: Locator | None = None
_idx = os.environ.get("MAP_INDEX")
if _idx and Path(_idx).exists():
    if os.environ.get("EMBEDDER", "dino") == "dino":
        from .localization.embedder import DinoV2Embedder
        _emb = DinoV2Embedder()
    else:
        _emb = ThumbnailEmbedder()
    locator = Locator(_emb, VectorIndex.load(Path(_idx)))


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/demo/")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/shops", response_model=list[Shop])
def list_shops(q: str | None = None, category: str | None = None, floor: int | None = None):
    return catalog.search(q, category, floor)


@app.get("/shops/{shop_id}", response_model=Shop)
def get_shop(shop_id: str):
    shop = catalog.shops.get(shop_id)
    if not shop:
        raise HTTPException(404, "Shop not found")
    return shop


@app.post("/route", response_model=RouteResponse)
def route(req: RouteRequest):
    shop = catalog.shops.get(req.to_shop_id)
    if not shop:
        raise HTTPException(404, "Shop not found")
    if req.from_node:
        start = req.from_node
    elif req.from_position:
        try:
            start = graph.nearest_node(req.from_position)
        except NoRoute as e:
            raise HTTPException(422, str(e))
    else:
        raise HTTPException(422, "Provide from_node or from_position")
    try:
        dist, path = graph.shortest_path(start, shop.node_id, req.accessible)
    except NoRoute as e:
        raise HTTPException(404, str(e))
    steps = [RouteStep(node_id=i, x=graph.nodes[i].x, y=graph.nodes[i].y,
                       floor=graph.nodes[i].floor, kind=graph.nodes[i].kind) for i in path]
    return RouteResponse(distance_m=round(dist, 2), steps=steps)


@app.post("/localize")
async def localize(image: UploadFile = File(...)):
    if locator is None:
        raise HTTPException(503, "Map index not loaded (set MAP_INDEX)")
    try:
        img = Image.open(io.BytesIO(await image.read()))
    except UnidentifiedImageError:
        raise HTTPException(422, "Not an image")
    res = await run_in_threadpool(locator.locate, img)
    if res is None:
        raise HTTPException(404, "Place not recognised")
    return {"x": res.x, "y": res.y, "floor": res.floor, "confidence": res.confidence}


MAX_SWEEP_FRAMES = 24


@app.post("/localize/sweep")
async def localize_sweep(images: list[UploadFile] = File(...)):
    """Initial localization from a slow 360° turn: several frames, one combined answer."""
    if locator is None:
        raise HTTPException(503, "Map index not loaded (set MAP_INDEX)")
    if not 2 <= len(images) <= MAX_SWEEP_FRAMES:
        raise HTTPException(422, f"Send between 2 and {MAX_SWEEP_FRAMES} frames")
    frames = []
    for up in images:
        try:
            frames.append(Image.open(io.BytesIO(await up.read())))
        except UnidentifiedImageError:
            raise HTTPException(422, f"Not an image: {up.filename}")
    results = await run_in_threadpool(lambda: [locator.locate(f) for f in frames])
    agg = aggregate_sweep(results)
    if agg is None:
        raise HTTPException(404, "Place not recognised consistently; move and try again")
    res, n_agree, n_recognised = agg
    return {"x": res.x, "y": res.y, "floor": res.floor, "confidence": res.confidence,
            "frames_sent": len(frames), "frames_recognised": n_recognised, "frames_agreeing": n_agree}
