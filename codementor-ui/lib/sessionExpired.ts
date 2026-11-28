/**
 * The one server error the visitor can fix themselves.
 *
 * The index lives in the backend process and the repository id lives in this browser's
 * localStorage, so the id outlives the index: after a restart (a free-tier sleep, a deploy)
 * every chat and file request for that repository comes back 404 with one sentence. Without
 * this module the sentence arrived as "**Error:** ..." in the chat, or as "Error loading
 * explorer." in the sidebar, and nothing told the visitor that indexing again fixes it.
 *
 * The string below is the backend's, character for character — see
 * codeatlas/controllers/repo_guard.py. sessionExpired.test.ts reads that file and fails if
 * the two ever differ, so a change on either side has to be a change on both.
 */

export const SESSION_EXPIRED_MESSAGE = "This session expired, please index the repository again.";

/** The button on the offer to re-index, and the thing it does. */
export const REINDEX_LABEL = "Index the repository again";

export const REPO_ID_KEY = "current_repo_id";
export const REPO_NAME_KEY = "current_repo_name";

/**
 * Whether this error is the expired session, rather than any other failed request.
 *
 * Matched on the whole sentence, not on a word inside it: "not found" or "repository" would
 * also match a missing file or a bad repository URL, and offering to re-index is the wrong
 * thing to do about either. Trimmed and case-insensitive so that wrapping the sentence in
 * other text is the only thing that stops it matching.
 */
export function isSessionExpired(message: string | null | undefined): boolean {
    if (typeof message !== "string") return false;
    return message.trim().toLowerCase() === SESSION_EXPIRED_MESSAGE.toLowerCase();
}

/**
 * Whether a rejected request failed because the repository is gone.
 *
 * `serverFetch` rejects with an Error carrying the backend's `detail`, but a caller catching
 * a request can be handed anything at all, and `err.message` on a non-Error is `undefined`.
 * One place decides, so a panel's catch block is a call rather than a shape assumption.
 */
export function sessionExpiredFrom(error: unknown): boolean {
    if (error instanceof Error) return isSessionExpired(error.message);
    if (typeof error === "string") return isSessionExpired(error);
    return false;
}

/**
 * Forget the repository this tab was pointing at, so the landing page does not send it back.
 *
 * Called when the visitor accepts the offer. localStorage can throw (private mode, blocked
 * site data) and a failure here must not stop the navigation that fixes the problem.
 */
export function forgetExpiredRepo(): void {
    try {
        localStorage.removeItem(REPO_ID_KEY);
        localStorage.removeItem(REPO_NAME_KEY);
    } catch {
        /* nothing stored is better than nothing happening, but neither is worth throwing over */
    }
}
