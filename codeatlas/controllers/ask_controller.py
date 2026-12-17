import asyncio
import json
import queue
import time
from dataclasses import replace

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from codeatlas.app.di import (
    get_agent_orchestrator,
    get_conversation_store,
    get_llm_provider,
    get_repo_state_store,
    get_retrieval_service,
)
from codeatlas.controllers.repo_guard import require_known_repo
from codeatlas.observability.agent_metrics import (
    EDGE_EXCLUDED,
    EDGE_KEPT_FIRST,
    EDGE_KEPT_RETRY,
    EDGE_NOT_TRIGGERED,
    EDGE_VERIFIER_MENTOR,
    record_feedback,
)
from codeatlas.observability.metrics import ERROR_COUNT
from codeatlas.observability.timing import StageTimer, record_fact, run_timed, stage, timed_request
from codeatlas.observability.tracker import tracker
from codeatlas.schemas.ask import AskRequest, AskResponse
from codeatlas.services.agents.feedback import KEPT_RETRY, choose, retry_question, should_retry, verifier_edge_enabled
from codeatlas.services.agents.orchestration import ANSWER_ERROR_PREFIX, AgentOrchestrator
from codeatlas.services.agents.pipeline import AgentsPipeline, agents_mode, combine_facts, route, verifier_enabled
from codeatlas.services.llm.provider import LlmProvider
from codeatlas.services.memory.conversation import ConversationStore, Turn, format_history
from codeatlas.services.qa.answer_service import AnswerService
from codeatlas.services.qa.followup import needs_rewrite, rewrite_question
from codeatlas.services.qa.grounded_chat import (
    GROUNDED,
    STAGE_ANSWERING,
    STAGE_PLANNING,
    STAGE_RETRIEVING,
    STAGE_THINKING,
    build_messages,
    grounded_context,
    retrieved_event,
    stage_event,
    stream_tokens,
)
from codeatlas.services.qa.overview_context import REASONING_STEP, keep_top, overview_brief_for, overview_enabled
from codeatlas.services.state.repo_state_store import RepoStateStore

router = APIRouter(prefix="/ask", tags=["qa"])

# A question with no repository is answered by one model call, not by the agent graph.
# Recording it as "mentor" would claim an agent ran that did not.
DIRECT_ANSWER = ("direct",)

# Grounded mode runs no agent graph: one retrieval and one model call. Recording it as
# "mentor" would name an agent that did not run, which is the mistake fixed at 5d129c7.
GROUNDED_ANSWER = ("grounded",)


# ---------- normal (non-streaming) endpoint ----------
@router.post("", response_model=AskResponse)
def ask(
    request: AskRequest,
    response: Response,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    llm_provider: LlmProvider = Depends(get_llm_provider),
    state_store: RepoStateStore = Depends(get_repo_state_store),
) -> AskResponse:
    if request.repo_id:
        require_known_repo(state_store, request.repo_id)
    with timed_request() as timer:
        resp = _ask(request, orchestrator, llm_provider, timer)
        response.headers["Server-Timing"] = timer.server_timing()
        timer.log("ask")
    return resp


def _ask(request, orchestrator, llm_provider, timer: StageTimer) -> AskResponse:
    start = time.perf_counter()
    # General mode — no repo, just answer the coding question directly
    if not request.repo_id:
        llm = llm_provider.get_chat_model()
        from langchain_core.prompts import ChatPromptTemplate

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior software engineer and coding mentor. "
                    "Answer the user's coding question clearly with examples where helpful.",
                ),
                ("human", "{question}"),
            ]
        )
        chain = prompt | llm
        with timer.stage("llm"):
            response = chain.invoke({"question": request.question})
        resp = AskResponse(
            answer=response.content,
            citations=[],
            reasoning_steps=["General mode: answered without repo context."],
            agents_used=list(DIRECT_ANSWER),
        )
        _track(request, resp, start)
        return resp

    # session_id was ignored here before, so /ask had no conversation memory at all.
    result = orchestrator.handle_question(request.question, request.repo_id, session_id=request.session_id)
    resp = AskResponse(
        answer=result.answer,
        citations=result.citations,
        reasoning_steps=result.reasoning_steps,
        agents_used=result.agents_used,
        retrieval_note=result.note,
    )
    _track(request, resp, start)
    return resp


# ---------- streaming SSE endpoint ----------
@router.post("/stream")
async def ask_stream(
    request: AskRequest,
    http_request: Request,
    orchestrator: AgentOrchestrator = Depends(get_agent_orchestrator),
    llm_provider: LlmProvider = Depends(get_llm_provider),
    state_store: RepoStateStore = Depends(get_repo_state_store),
    conversations: ConversationStore = Depends(get_conversation_store),
    answers: AnswerService = Depends(get_retrieval_service),
):
    # Checked before the stream opens so the client gets a real 404, not a 200 with an error event.
    if request.repo_id:
        require_known_repo(state_store, request.repo_id)

    async def generate():
        start = time.perf_counter()
        # Not a contextvar here: the repo-mode work runs in a thread pool, which gets it via run_timed.
        timer = StageTimer()
        session_id = request.session_id
        history = conversations.history(session_id, request.repo_id) if session_id else []
        # How much of this conversation goes into the prompt. The first candidate for a chat
        # that slows down as it goes on, and the one number no stage duration can reveal.
        timer.fact("history_turns", len(history))
        try:
            if not request.repo_id:
                # ---- General mode: true LLM token streaming ----
                yield _sse(stage_event(STAGE_THINKING, "Thinking..."))
                llm = llm_provider.get_chat_model()
                from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

                prompt = ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "You are a senior software engineer and coding mentor. "
                            "Answer the user's coding question clearly with examples where helpful.",
                        ),
                        MessagesPlaceholder("history"),
                        ("human", "{question}"),
                    ]
                )
                chain = prompt | llm
                full_answer = ""
                for chunk in chain.stream({"question": request.question, "history": _as_messages(history)}):
                    token = chunk.content if hasattr(chunk, "content") else str(chunk)
                    if token:
                        timer.mark("first_model_token")
                        full_answer += token
                        timer.mark("first_token_sent")
                        yield _sse({"type": "token", "content": token})

                if session_id and full_answer:
                    conversations.add(session_id, None, request.question, full_answer)
                latency = (time.perf_counter() - start) * 1000
                tracker.record_query(
                    repo_id=None,
                    latency_ms=latency,
                    citation_count=0,
                    agents_used=list(DIRECT_ANSWER),
                )
                timer.log("ask_stream")
                yield _sse(
                    {
                        "type": "done",
                        "citations": [],
                        "reasoning_steps": ["General mode: streamed response."],
                        "agents_used": list(DIRECT_ANSWER),
                        "timings_ms": timer.as_dict(),
                    }
                )
            elif _grounded(http_request) and request.mode != "deep":
                # ---- Repo mode, grounded: one search, one streamed model call ----
                async for event in _run_grounded(
                    answers, llm_provider, request, history, timer, conversations, start, http_request, state_store
                ):
                    yield _sse(event)
            elif agents_mode(http_request.app.state.config) and request.mode != "deep":
                # ---- Repo mode, agents: a fixed route and one model call ----
                async for event in _run_agents(
                    orchestrator, llm_provider, request, history, timer, conversations, start, http_request, state_store
                ):
                    yield _sse(event)
            else:
                # ---- Repo mode ----
                if request.mode == "deep":
                    # The planned five-agent pipeline. Each agent's step is sent as it
                    # finishes, so the wait is visible rather than silent.
                    yield _sse(stage_event(STAGE_PLANNING, "Planning..."))
                    result = None
                    async for event in _run_deep(
                        orchestrator, llm_provider, request, history, timer, http_request, state_store
                    ):
                        if event["type"] == "result":
                            result = event["result"]
                        else:
                            yield _sse(event)
                    if result is None:  # pragma: no cover - the generator always ends with one
                        raise RuntimeError("deep mode produced no answer")
                else:
                    # ---- Repo mode, the default: one search, then one model call ----
                    yield _sse(stage_event(STAGE_RETRIEVING, "Retrieving context..."))
                    loop = asyncio.get_event_loop()
                    search_question = await loop.run_in_executor(
                        None,
                        run_timed,
                        timer,
                        lambda: _search_question(llm_provider, request.question, history),
                    )
                    retrieved = await loop.run_in_executor(
                        None,
                        run_timed,
                        timer,
                        lambda: orchestrator.search(search_question or request.question, request.repo_id),
                    )
                    brief = ""
                    if overview_enabled(http_request.app.state.config):
                        # Judged on the question search ran with, never on the raw follow-up.
                        brief = await loop.run_in_executor(
                            None,
                            run_timed,
                            timer,
                            lambda: overview_brief_for(
                                http_request.app.state.config,
                                state_store,
                                request.repo_id,
                                search_question or request.question,
                            ),
                        )
                    if brief:
                        # Before the file list goes out, so the list, the prompt and the citations
                        # are still one list.
                        retrieved = keep_top(retrieved)
                    # The search is finished and the model has not been asked anything yet. This
                    # path could not send this event while it summarised its own search through
                    # the model first; now that it does not, the one moment grounded mode has -
                    # after retrieval, before any spending - exists here too. The files are
                    # `retrieved.snippets`, and the citations below are `retrieved.citations`,
                    # built from that same list by the same search, so the two cannot disagree.
                    yield _sse(retrieved_event(retrieved.snippets))
                    result = await loop.run_in_executor(
                        None,
                        run_timed,
                        timer,
                        lambda: _answer_from(orchestrator, request, retrieved, history, search_question, brief),
                    )

                yield _sse(stage_event(STAGE_ANSWERING, "Streaming answer..."))

                # Stream answer in small chunks for natural feel
                answer = result.answer
                chunk_size = 4  # words per chunk
                words = answer.split(" ")
                for i in range(0, len(words), chunk_size):
                    chunk = " ".join(words[i : i + chunk_size])
                    if i + chunk_size < len(words):
                        chunk += " "
                    timer.mark("first_token_sent")
                    yield _sse({"type": "token", "content": chunk})
                    await asyncio.sleep(0.008)

                if session_id and not answer.startswith(ANSWER_ERROR_PREFIX):
                    conversations.add(session_id, request.repo_id, request.question, answer)
                latency = (time.perf_counter() - start) * 1000
                tracker.record_query(
                    repo_id=request.repo_id,
                    latency_ms=latency,
                    citation_count=len(result.citations),
                    agents_used=result.agents_used,
                )
                timer.log("ask_stream")
                yield _sse(
                    {
                        "type": "done",
                        "citations": result.citations,
                        "reasoning_steps": result.reasoning_steps,
                        "agents_used": result.agents_used,
                        "retrieval_note": result.note,
                        "timings_ms": timer.as_dict(),
                    }
                )
        except Exception as e:
            # The stream already answered 200, so the middleware cannot see this failure.
            ERROR_COUNT.labels(path="/ask/stream", kind="stream_error").inc()
            yield _sse({"type": "error", "content": str(e)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------- helpers ----------


def _grounded(http_request: Request) -> bool:
    """Whether this server answers repository questions the grounded way. Default: it does not."""
    return getattr(http_request.app.state.config, "chat_mode", "") == GROUNDED


async def _run_grounded(
    answers, llm_provider, request: AskRequest, history, timer, conversations, start, http_request, state_store
):
    """One search, then the model's own tokens, forwarded as they arrive.

    Everything the legacy path guarantees still holds: the unknown-repo 404 happened before the
    stream opened, the question cap was enforced by the request schema, the session history is
    in the prompt and the answer goes back into it, the semantic fallback note reaches the done
    event, and a provider refusal becomes the same plain sentence with the files beneath it.
    """
    loop = asyncio.get_event_loop()
    yield stage_event(STAGE_RETRIEVING, "Retrieving context...")

    rewritten = await loop.run_in_executor(
        None,
        run_timed,
        timer,
        lambda: _search_question(llm_provider, request.question, history),
    )
    search_question = rewritten or request.question

    context = await loop.run_in_executor(
        None,
        run_timed,
        timer,
        lambda: grounded_context(answers, request.repo_id, search_question, top_k=5, total_max_chars=6000),
    )
    brief = ""
    if overview_enabled(http_request.app.state.config):
        brief = await loop.run_in_executor(
            None,
            run_timed,
            timer,
            lambda: overview_brief_for(http_request.app.state.config, state_store, request.repo_id, search_question),
        )
    if brief:
        context = keep_top(context)

    # The search is finished and the model has not been asked anything yet, so this is the one
    # moment at which the files that will be cited are known and nothing has been spent. A
    # reasoning model then spends its first seconds on tokens nobody sees; rather than leaving
    # the visitor with a retrieval message that is already stale, they get the file list they
    # are about to be shown underneath the answer. It is the same list, by construction - see
    # retrieved_event - and no question text goes into it.
    yield retrieved_event(context.snippets)

    llm = llm_provider.get_chat_model()
    messages = build_messages(request.question, context, history, overview=brief)
    outcome = None
    stream = stream_tokens(llm, messages, context, on_first_token=lambda: timer.mark("first_model_token"))
    # This mode's one model call, timed as the `llm` stage the other paths record, so a grounded
    # question's line can be read beside a legacy one. `run_timed` reaches the worker thread the
    # stream is pulled on: the usage callback and the retry watcher both report into the timer
    # from in there, and without it neither had one to report into.
    model_started = time.perf_counter()
    while True:
        item = await loop.run_in_executor(None, run_timed, timer, lambda it=stream: next(it, None))
        if item is None:
            break
        token, finished = item
        if finished is not None:
            outcome = finished
            break
        if token:
            timer.mark("first_token_sent")
            yield {"type": "token", "content": token}
    timer.add("llm", (time.perf_counter() - model_started) * 1000)

    answer = outcome.answer if outcome else ""
    steps = list(context.reasoning_steps)
    if history:
        steps.append(f"Used {len(history)} earlier turn(s) of this conversation.")
    if search_question != request.question:
        steps.append(f"Searched with the follow-up rewritten as: {search_question}")
    if brief:
        steps.append(REASONING_STEP)

    if request.session_id and answer and outcome and not outcome.failed and not outcome.quota:
        conversations.add(request.session_id, request.repo_id, request.question, answer)
    tracker.record_query(
        repo_id=request.repo_id,
        latency_ms=(time.perf_counter() - start) * 1000,
        citation_count=len(context.citations),
        agents_used=list(GROUNDED_ANSWER),
    )
    timer.log("ask_stream")
    yield {
        "type": "done",
        "citations": context.citations,
        "reasoning_steps": steps,
        "agents_used": list(GROUNDED_ANSWER),
        "retrieval_note": context.note,
        "timings_ms": timer.as_dict(),
    }


async def _run_agents(
    orchestrator, llm_provider, request: AskRequest, history, timer, conversations, start, http_request, state_store
):
    """`agents` mode: memory, retrieval, analyst, mentor - one model call, each step reported.

    See `codeatlas/services/agents/pipeline.py` for what each step does and why a step may be
    skipped. What every other path guarantees still holds: the unknown-repo 404 happened before
    the stream opened, the question cap is the schema's, the history is in the prompt and the
    answer goes back into it, the fallback note reaches the done event, the early file list is
    the list the answer cites, and a provider refusal becomes the same plain sentence.
    """
    loop = asyncio.get_event_loop()
    config = http_request.app.state.config
    pipeline = AgentsPipeline(orchestrator)
    verify = verifier_enabled(config)
    steps_planned = route(verify)
    yield {**stage_event(STAGE_RETRIEVING, "Retrieving context..."), "route": steps_planned}

    def ms_since(t0: float) -> float:
        return (time.perf_counter() - t0) * 1000

    # memory (and the rewrite, the one other model call a follow-up can cost)
    t0 = time.perf_counter()
    rewritten = await loop.run_in_executor(
        None, run_timed, timer, lambda: _search_question(llm_provider, request.question, history)
    )
    search_question = rewritten or request.question
    yield pipeline.memory_event(len(history), rewritten is not None, ms_since(t0))

    brief = ""
    if overview_enabled(config):
        brief = await loop.run_in_executor(
            None,
            run_timed,
            timer,
            lambda: overview_brief_for(config, state_store, request.repo_id, search_question),
        )

    # retrieval: no summary call, so the file list can go out the moment the search is done
    t0 = time.perf_counter()
    retrieved = await loop.run_in_executor(
        None, run_timed, timer, lambda: pipeline.retrieve(search_question, request.repo_id, brief)
    )
    yield retrieved_event(retrieved.snippets)
    yield pipeline.retrieval_event(retrieved, ms_since(t0))

    # analyst: facts only when it found something
    t0 = time.perf_counter()
    facts = await loop.run_in_executor(
        None, run_timed, timer, lambda: pipeline.analyst(search_question, request.repo_id)
    )
    yield pipeline.analyst_event(facts, ms_since(t0))

    # mentor: the one call, over exactly the snippets in `retrieved`
    t0 = time.perf_counter()
    facts_text = combine_facts(brief, facts)
    history_text = format_history(history)
    outcome = await loop.run_in_executor(
        None,
        run_timed,
        timer,
        lambda: pipeline.mentor(request.question, retrieved, request.repo_id, history_text, facts_text),
    )
    yield pipeline.mentor_event(outcome, retrieved, bool(facts_text), len(history), ms_since(t0))

    # verifier: only when switched on; with it off no verification data of any kind is sent
    report = None
    if verify:
        t0 = time.perf_counter()
        state = state_store.get(request.repo_id)
        root = getattr(state, "root_path", "") if state is not None else ""
        report = await loop.run_in_executor(
            None, run_timed, timer, lambda: pipeline.verify(outcome.answer, root, retrieved.snippets)
        )
        yield pipeline.verifier_event(report, ms_since(t0))

    # feedback edge, verifier -> mentor: only with CODEATLAS_FEEDBACK_EDGES on, and at most once
    feedback = None
    first_hard = 0
    if verifier_edge_enabled(config):
        feedback = {"edge": EDGE_VERIFIER_MENTOR, "retried": False, "kept": None, "extra_calls": 0}
        if report is not None and should_retry(outcome.answer, report):
            t0 = time.perf_counter()
            first_hard = report.hard_failed
            asked = retry_question(request.question, report)
            second = await loop.run_in_executor(
                None,
                run_timed,
                timer,
                lambda: pipeline.mentor(asked, retrieved, request.repo_id, history_text, facts_text),
            )
            yield pipeline.retry_mentor_event(second, first_hard, ms_since(t0))
            t0 = time.perf_counter()
            second_report = await loop.run_in_executor(
                None, run_timed, timer, lambda: pipeline.verify(second.answer, root, retrieved.snippets)
            )
            yield pipeline.verifier_event(second_report, ms_since(t0), attempt=2)
            kept = choose(report, second.answer, second_report)
            feedback.update(retried=True, kept=kept, extra_calls=second.calls)
            record_feedback(EDGE_VERIFIER_MENTOR, EDGE_KEPT_RETRY if kept == KEPT_RETRY else EDGE_KEPT_FIRST)
            if kept == KEPT_RETRY:
                outcome, report = second, second_report
        elif report is not None:
            hard = report.hard_failed > 0
            record_feedback(EDGE_VERIFIER_MENTOR, EDGE_EXCLUDED if hard else EDGE_NOT_TRIGGERED)

    yield stage_event(STAGE_ANSWERING, "Streaming answer...")
    answer = outcome.answer
    chunk_size = 4  # words per chunk, as the default path does
    words = answer.split(" ")
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        if i + chunk_size < len(words):
            chunk += " "
        timer.mark("first_token_sent")
        yield {"type": "token", "content": chunk}
        await asyncio.sleep(0.008)

    agents_used = [
        *(["memory"] if history else []),
        "retrieval",
        *(["analyst"] if facts is not None else []),
        "mentor",
        *(["verifier"] if report is not None else []),
    ]
    steps = [
        f"Agents mode: {' -> '.join(steps_planned)} (a fixed route; no planner).",
        f"Retrieved {len(retrieved.snippets)} code snippet(s), cited as {len(outcome.citations)} citation(s).",
        "Analyst: structural facts found." if facts is not None else "Analyst: no structural answer for this question.",
    ]
    if history:
        steps.append(f"Used {len(history)} earlier turn(s) of this conversation.")
    if rewritten is not None:
        steps.append(f"Searched with the follow-up rewritten as: {search_question}")
    if brief:
        steps.append(REASONING_STEP)
    steps.append(f"Agents that ran: {' -> '.join(agents_used)}.")
    if report is not None:
        steps.append(f"Verifier: {report.detail()}.")
    if feedback is not None and feedback["retried"]:
        steps.append(
            f"Feedback: {first_hard} citation(s) pointed at nothing, so the mentor was asked "
            f"once more; the {'second' if feedback['kept'] == KEPT_RETRY else 'first'} answer was kept."
        )

    if request.session_id and not answer.startswith(ANSWER_ERROR_PREFIX):
        conversations.add(request.session_id, request.repo_id, request.question, answer)
    tracker.record_query(
        repo_id=request.repo_id,
        latency_ms=(time.perf_counter() - start) * 1000,
        citation_count=len(outcome.citations),
        agents_used=agents_used,
    )
    timer.log("ask_stream")
    done = {
        "type": "done",
        "citations": outcome.citations,
        "reasoning_steps": steps,
        "agents_used": agents_used,
        "retrieval_note": outcome.note,
        "model_calls": outcome.calls
        + (feedback["extra_calls"] if feedback is not None else 0)
        + (1 if rewritten is not None else 0),
        "route": steps_planned,
        "timings_ms": timer.as_dict(),
    }
    if report is not None:
        done["verification"] = report.as_dict()
    if feedback is not None:
        done["feedback"] = feedback
    yield done


def _search_question(llm_provider, question: str, history: list[Turn]) -> str | None:
    """The standalone rewrite of a follow-up, or None when the question stands on its own.

    One place rather than three, so `rewrite_ran` - whether this question paid for an extra
    model call - is recorded on every path that could make one, instead of on whichever paths
    someone remembered. The fact is recorded either way: a line with no `rewrite_ran` at all
    would be indistinguishable from an older line that never had the field.
    """
    if not needs_rewrite(question, history):
        record_fact("rewrite_ran", 0)
        return None
    record_fact("rewrite_ran", 1)
    with stage("rewrite"):
        return rewrite_question(llm_provider.get_chat_model(), question, history)


async def _run_deep(
    orchestrator,
    llm_provider,
    request: AskRequest,
    history: list[Turn],
    timer: StageTimer,
    http_request: Request | None = None,
    state_store=None,
):
    """Bridge the orchestrator's blocking generator into the event loop.

    The graph calls the model, so it must not run on the event loop. A worker thread pushes
    each event onto a queue as the graph produces it, and this reads them as they arrive, so
    an agent's step reaches the browser while the next agent is still working.
    """
    events: queue.Queue = queue.Queue()
    done = object()

    def produce() -> None:
        try:
            # A follow-up is rewritten into a standalone question for search, exactly as the
            # fast path does, so deep mode searches with the visitor's meaning rather than
            # with "why does it do that?".
            search_question = _search_question(llm_provider, request.question, history)
            config = http_request.app.state.config if http_request is not None else None
            kwargs = {}
            if overview_enabled(config):
                brief = overview_brief_for(config, state_store, request.repo_id, search_question or request.question)
                if brief:
                    kwargs["overview_brief"] = brief
            for event in orchestrator.stream_question(
                request.question, request.repo_id, request.session_id, search_question=search_question, **kwargs
            ):
                events.put(event)
        except Exception as exc:  # noqa: BLE001 - reported to the caller as an event
            events.put({"type": "failed", "error": exc})
        finally:
            events.put(done)

    loop = asyncio.get_event_loop()
    worker = loop.run_in_executor(None, run_timed, timer, produce)
    try:
        while True:
            event = await loop.run_in_executor(None, events.get)
            if event is done:
                break
            if event["type"] == "failed":
                raise event["error"]
            if event["type"] == "agent":
                timer.mark("first_agent_event")
            yield event
    finally:
        await worker


def _answer_from(
    orchestrator, request: AskRequest, retrieved, history: list[Turn], search_question: str | None, brief: str = ""
):
    """The default path's answer, over snippets the controller already holds.

    The two halves are run separately so the file list can go out between them; this is the
    second. It adds the same conversation notes the combined call used to add.

    **The result is copied, not rebuilt.** `replace` carries every field whether or not anyone
    here remembers the field exists; only `reasoning_steps` is given a new value. The
    field-by-field rebuild this replaces named four of the five and dropped `note`, which is
    the one sentence telling a visitor their answer came from keyword search rather than from
    semantic search - and on the live server, which runs the cloudflare provider, that is
    exactly the case it exists for. A field added to the result type later arrives carried.
    """
    # The facts keyword only when there is a brief, so an orchestrator stand-in written before it
    # existed is called exactly as it always was.
    extra = {"facts": brief} if brief else {}
    result = orchestrator.answer_from(
        request.question,
        retrieved,
        request.repo_id,
        history=format_history(history),
        **extra,
    )
    steps = list(result.reasoning_steps)
    if history:
        steps.append(f"Used {len(history)} earlier turn(s) of this conversation.")
    if search_question is not None:
        steps.append(f"Searched with the follow-up rewritten as: {search_question}")
    if brief:
        steps.append(REASONING_STEP)
    return replace(result, reasoning_steps=steps)


def _as_messages(history: list[Turn]) -> list:
    from langchain_core.messages import AIMessage, HumanMessage

    messages: list = []
    for turn in history:
        messages += [HumanMessage(turn.question), AIMessage(turn.answer)]
    return messages


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _track(request: AskRequest, resp: AskResponse, start: float) -> None:
    latency = (time.perf_counter() - start) * 1000
    tracker.record_query(
        repo_id=request.repo_id,
        latency_ms=latency,
        citation_count=len(resp.citations),
        # What really ran, as reported by the graph; this used to be a fixed list that named
        # a validator that does not exist and never named the analyst even when it ran.
        agents_used=resp.agents_used,
    )
