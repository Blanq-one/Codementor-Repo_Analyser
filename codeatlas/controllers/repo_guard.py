from fastapi import HTTPException

from codeatlas.services.state.repo_state_store import RepoStateStore

# What a visitor is told when the server does not have the repository their page is still
# pointing at. Almost always this is a restart: the index lives in this process, the browser's
# `current_repo_id` lives in localStorage, and the second outlives the first. The old wording
# ("This repository is not indexed on the server...") described the server's state and left the
# visitor to work out that their own tab was the stale thing and what to do about it.
#
# One sentence, said the same way by every endpoint, because the website matches on it to offer
# the one action that fixes it - see codementor-ui/lib/sessionExpired.ts, which holds this exact
# string, and codementor-ui/lib/sessionExpired.test.ts, which reads this file to keep the two
# from drifting apart.
SESSION_EXPIRED = "This session expired, please index the repository again."


def require_known_repo(state_store: RepoStateStore, repo_id: str) -> None:
    """Raise 404 for an unknown repo id. Call before any language model work."""
    known_repo_state(state_store, repo_id)


def known_repo_state(state_store: RepoStateStore, repo_id: str):
    """The stored state for this repository, or 404 with the sentence above.

    For the callers that need the state itself rather than only the check, so that one
    lookup answers both and there is one place the message is raised from.
    """
    state = state_store.get(repo_id)
    if state is None:
        raise HTTPException(status_code=404, detail=SESSION_EXPIRED)
    return state
