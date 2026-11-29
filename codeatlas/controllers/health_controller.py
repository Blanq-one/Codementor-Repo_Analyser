"""The cheapest route in the app, for the platform's own liveness probe.

A host that restarts or routes to a container asks it, every few seconds, whether it is up.
Nothing else here is a fair answer to that question: `/repos` and `/eval/stats` read state and
`/metrics` needs the admin key, and a probe that is slow, that can fail for a reason unrelated
to the process being alive, or that needs a credential, is a probe that eventually restarts a
healthy server.

So this handler takes no parameters, has no dependencies, reads no configuration, touches no
store and reports nothing about the server beyond the fact that it answered. Both GET and HEAD
return 200 - HEAD because several platforms probe with it, and because a probe that wants no
body should not be answered with 405.
"""

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

router = APIRouter(tags=["ops"])

HEALTH_PATH = "/healthz"

# Two bytes, a constant, and deliberately not JSON: a probe reads the status line, and anything
# richer here is a thing someone will later be tempted to make it compute.
HEALTH_BODY = "ok"


# HEAD is declared, not inherited: FastAPI's `@router.get` registers GET alone, so without
# this a HEAD probe gets 405 from a server that is perfectly healthy. Out of the OpenAPI
# schema because one route answering two methods gets one operation id, and FastAPI warns
# about the duplicate while generating - a warning on every /openapi.json request, for a
# route whose documentation is its name.
@router.api_route(
    HEALTH_PATH,
    methods=["GET", "HEAD"],
    response_class=PlainTextResponse,
    include_in_schema=False,
)
def healthz() -> PlainTextResponse:
    return PlainTextResponse(HEALTH_BODY)
