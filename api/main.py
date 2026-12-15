"""FastAPI app. Run: uvicorn api.main:app

Data is read once, when the app is created. Nothing here contacts Hugging Face.
"""

import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from engine.data import DATA_DIR, load_gpus, load_models
from engine.formats import EMBEDDING_NOTE, FORMATS, native_format
from engine.memory import KV_BITS
from engine.settings import DEFAULT_OVERHEAD_GIB

from .estimate import estimate, limits_for
from .schemas import (
    ErrorResponse, EstimateRequest, EstimateResponse, FormatInfo, FormatList,
    GpuList, GpuRecord, ModelDetail, ModelList, ModelRecord, ModelSummary,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
# Windows can map these to text/plain through the registry.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

NOT_FOUND = {404: {"model": ErrorResponse}}
INVALID = {422: {"model": ErrorResponse}}


def create_app(data_dir: Path = DATA_DIR, web_dir: Path = WEB_DIR) -> FastAPI:
    models = load_models(data_dir)
    gpus = load_gpus(data_dir)
    # Validate everything now, so bad data stops the server from starting.
    records = {repo_id: ModelRecord.model_validate(m) for repo_id, m in models.items()}
    gpu_list = GpuList(gpus=[GpuRecord.model_validate(g) for g in gpus.values()])

    app = FastAPI(title="llm-memcalc")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        # The default handler echoes the input, and fails on Infinity or NaN.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    def find_model(repo_id: str) -> dict:
        if repo_id not in models:
            raise HTTPException(404, f"unknown model {repo_id!r}")
        return models[repo_id]

    @app.get("/api/models", response_model=ModelList, responses=INVALID)
    def list_models(q: str = Query("", max_length=200)):
        # Every word must appear in the repo id or the model type.
        words = q.lower().split()
        found = [
            ModelSummary(
                **{k: m[k] for k in ModelSummary.model_fields if k != "native_format"},
                native_format=native_format(m),
            )
            for m in models.values()
            if all(w in m["repo_id"].lower() or w in (m["model_type"] or "").lower() for w in words)
        ]
        found.sort(key=lambda s: (-(s.downloads or 0), s.repo_id))
        return ModelList(count=len(found), models=found)

    @app.get(
        "/api/models/{repo_id:path}", response_model=ModelDetail,
        response_model_exclude_unset=True, responses=NOT_FOUND,
    )
    def get_model(repo_id: str):
        model = find_model(repo_id)
        record = records[repo_id].model_dump(exclude_unset=True)
        return ModelDetail(
            **record, context_limits=limits_for(model), native_format=native_format(model),
        )

    @app.get("/api/gpus", response_model=GpuList)
    def list_gpus():
        return gpu_list

    @app.get("/api/formats", response_model=FormatList)
    def list_formats():
        return FormatList(
            formats=[
                FormatInfo(
                    id=f.id, label=f.label, bpw=f.bpw, exactness=f.exactness,
                    native_only=f.native_only,
                )
                for f in FORMATS.values()
            ],
            kv_bits=list(KV_BITS),
            default_kv_bits=16,
            default_overhead_gib_per_gpu=DEFAULT_OVERHEAD_GIB,
            embedding_note=EMBEDDING_NOTE,
        )

    @app.post(
        "/api/estimate", response_model=EstimateResponse, responses={**NOT_FOUND, **INVALID},
    )
    def post_estimate(body: EstimateRequest):
        model = find_model(body.model_id)
        chosen = list(gpus.values())
        if body.gpu_id is not None:
            if body.gpu_id not in gpus:
                raise HTTPException(404, f"unknown GPU {body.gpu_id!r}")
            chosen = [gpus[body.gpu_id]]
            if body.gpu_count is not None and body.gpu_count not in chosen[0]["allowed_counts"]:
                raise HTTPException(
                    422, f"gpu_count for {body.gpu_id} must be one of {chosen[0]['allowed_counts']}"
                )
        return estimate(model, chosen, body)

    # Last, so the API routes take precedence.
    class RevalidatingStaticFiles(StaticFiles):
        """Page files are checked with the server on every load (cheap: they carry an ETag),
        so an edited stylesheet or script shows up on a plain refresh."""

        async def get_response(self, path, scope):
            response = await super().get_response(path, scope)
            response.headers["Cache-Control"] = "no-cache"
            return response

    app.mount("/", RevalidatingStaticFiles(directory=web_dir, html=True), name="web")
    return app


app = create_app()
