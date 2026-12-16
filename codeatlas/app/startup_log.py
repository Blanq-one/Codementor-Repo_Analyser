"""The one line a server prints about itself when it starts.

Every question this repository has had to answer twice - which embedder is running, what a
record is, whether BM25 is fused in, which chat path answers, which model, and whether
`reasoning_effort` is actually reaching it - is a setting that is already in `AppConfig` and
was nowhere in the log. Working it out meant reading the deployment's environment variables
against the defaults in `codeatlas/utils/config.py`, which is exactly the comparison a running
server can do for itself.

**Nothing secret can appear here, by construction rather than by care.** The line is built
from a fixed list of `AppConfig` fields, named one at a time below; there is no loop over the
config, no `asdict`, no `repr` of anything. `api_key` is not among them, and the Cloudflare
credentials are not in `AppConfig` at all - they live in `CloudflareCredentials`, which this
module does not import. tests/test_startup_settings_line.py pins the list of fields read, so
adding a field to this line is a change a test has to be told about.
"""

import logging

from codeatlas.services.llm.provider import reasoning_effort_kwargs
from codeatlas.services.retrieval.dual_index import FALLBACK_NAME
from codeatlas.utils.config import AppConfig

logger = logging.getLogger(__name__)

PREFIX = "Effective settings:"

# What `reasoning_effort` reads as when it is unset. Unset is a meaning of its own - the
# parameter is not sent at all - and is not the same as any of the three values, so it needs
# a word rather than an empty space after the "=".
UNSET = "unset"


def index_kinds(config: AppConfig) -> tuple[str, ...]:
    """The index kinds this server will build and search, in the order it uses them.

    One for every provider but "cloudflare", which builds a hash index alongside the semantic
    one so a question still has something to search when the API cannot be reached - see
    codeatlas/app/di.py:get_index_service. The two kinds need not agree about what a record is
    or about BM25, and under that provider both answers are live at once, so a line naming
    only one of them would be wrong exactly where this line is most useful.
    """
    if config.embedding_provider == "cloudflare":
        return ("cloudflare", FALLBACK_NAME)
    return (config.embedding_provider,)


def _per_kind(kinds: tuple[str, ...], value) -> str:
    """`value` for each index kind: the bare answer when they agree, `kind:answer+...` when not."""
    rendered = [(kind, value(kind)) for kind in kinds]
    if len({answer for _, answer in rendered}) == 1:
        return rendered[0][1]
    return "+".join(f"{kind}:{answer}" for kind, answer in rendered)


def _feedback_edges(config: AppConfig) -> str:
    """ "off", or "on" with the two narrower settings, which only matter while the master is on."""
    if config.feedback_edges != "on":
        return "off"
    return f"on (verifier={config.feedback_edge_verifier}, retrieval={config.feedback_edge_retrieval})"


def effective_settings_line(config: AppConfig) -> str:
    """The settings line, as one string, so a test can read it without a log handler."""
    kinds = index_kinds(config)
    # The same function the Groq client is built with, not a second copy of its rule. "yes"
    # here and nothing in the request body would be the one way this line could lie about the
    # setting it exists to report; see codeatlas/services/llm/provider.py.
    will_be_sent = "yes" if reasoning_effort_kwargs(config) else "no"
    return (
        f"{PREFIX} "
        f"embedding_provider={config.embedding_provider}, "
        f"record_format={_per_kind(kinds, config.record_format_for)}, "
        f"bm25={_per_kind(kinds, lambda kind: 'on' if config.bm25_enabled_for(kind) else 'off')}, "
        f"chat_mode={config.chat_mode}, "
        f"overview_brief={config.overview_brief}, "
        f"citation_verifier={config.citation_verifier}, "
        f"feedback_edges={_feedback_edges(config)}, "
        f"llm_model={config.llm_model}, "
        f"reasoning_effort={config.llm_reasoning_effort or UNSET} (sent for this model: {will_be_sent})"
    )


def log_effective_settings(config: AppConfig) -> None:
    logger.info("%s", effective_settings_line(config))
