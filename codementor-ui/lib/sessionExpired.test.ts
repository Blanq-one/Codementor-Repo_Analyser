// Run with `npm test`. The expired-session path: the sentence, what matches it, what it
// clears, and that the two components really show the offer.
//
// The components are asserted against their source, as the other tests in this folder do:
// they import "@/..." paths and React, neither of which Node's loader resolves here.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
    forgetExpiredRepo,
    isSessionExpired,
    REINDEX_LABEL,
    REPO_ID_KEY,
    REPO_NAME_KEY,
    SESSION_EXPIRED_MESSAGE,
    sessionExpiredFrom,
} from "./sessionExpired.ts";

const guard = readFileSync(new URL("../../codeatlas/controllers/repo_guard.py", import.meta.url), "utf8");
const prompt = readFileSync(new URL("../components/ReindexPrompt.tsx", import.meta.url), "utf8");
const chat = readFileSync(new URL("../components/Chat/ChatWindow.tsx", import.meta.url), "utf8");
const tree = readFileSync(new URL("../components/Sidebar/RepoTree.tsx", import.meta.url), "utf8");
const panel = readFileSync(new URL("../components/Panels/ContextPanel.tsx", import.meta.url), "utf8");

/** Node has no localStorage; the module must work against whatever the browser gives it. */
function withLocalStorage(removeItem: (key: string) => void, run: () => void) {
    const global = globalThis as { localStorage?: Storage };
    global.localStorage = { removeItem } as unknown as Storage;
    try {
        run();
    } finally {
        delete global.localStorage;
    }
}

test("the sentence is the backend's, character for character", () => {
    // codeatlas/controllers/repo_guard.py is the only place the server says this.
    const match = guard.match(/^SESSION_EXPIRED = "(.*)"$/m);
    assert.ok(match, "repo_guard.py no longer defines SESSION_EXPIRED as a plain string");
    assert.equal(match![1], SESSION_EXPIRED_MESSAGE);
});

test("the backend's 404 detail is recognised", () => {
    assert.ok(isSessionExpired(SESSION_EXPIRED_MESSAGE));
    assert.ok(isSessionExpired(`  ${SESSION_EXPIRED_MESSAGE}  `), "whitespace from the wire does not break it");
    assert.ok(isSessionExpired(SESSION_EXPIRED_MESSAGE.toUpperCase()), "case does not break it");
});

test("other failures are not offered a re-index", () => {
    for (const other of [
        "File not found",
        "Repository not found",
        "Failed to fetch file list",
        "Could not reach the server. It may still be starting up. Please wait a minute and try again.",
        "The demo's AI quota for today is used up. Please try again later.",
        // The sentence inside a larger message is a different message; re-indexing may not fix it.
        `Upstream said: ${SESSION_EXPIRED_MESSAGE}`,
        "",
    ]) {
        assert.equal(isSessionExpired(other), false, `must not match: ${other}`);
    }
    assert.equal(isSessionExpired(null), false);
    assert.equal(isSessionExpired(undefined), false);
});

test("accepting the offer forgets the repository this tab was pointing at", () => {
    const store: Record<string, string> = { [REPO_ID_KEY]: "abc", [REPO_NAME_KEY]: "flask", other: "kept" };
    withLocalStorage((key) => void delete store[key], forgetExpiredRepo);
    assert.deepEqual(store, { other: "kept" }, "the repository is forgotten and nothing else is touched");
});

test("a localStorage that throws does not stop the navigation that fixes it", () => {
    withLocalStorage(
        () => {
            throw new Error("site data blocked");
        },
        () => assert.doesNotThrow(forgetExpiredRepo),
    );
});

test("the button says what it will do", () => {
    assert.match(REINDEX_LABEL, /index/i);
});

test("the prompt shows the sentence and a button that clears the id before leaving", () => {
    assert.match(prompt, /\{SESSION_EXPIRED_MESSAGE\}/);
    assert.match(prompt, /\{REINDEX_LABEL\}/);
    // Forget first, then navigate: the landing page must not offer the repository that is gone.
    const forgetAt = prompt.indexOf("forgetExpiredRepo()");
    const pushAt = prompt.indexOf('router.push("/")');
    assert.ok(forgetAt !== -1 && pushAt !== -1, "the button both forgets and navigates");
    assert.ok(forgetAt < pushAt, "it forgets before it navigates");
});

test("the chat shows the sentence as itself, not as an error report, and offers the re-index", () => {
    assert.match(chat, /const expired = isSessionExpired\(errMsg\);/);
    assert.match(chat, /const expired = isSessionExpired\(error\);/);
    // Both paths: the plain sentence when expired, the "**Error:**" prefix otherwise.
    assert.match(chat, /expired \? errMsg : `\*\*Error:\*\* \$\{errMsg\}`/);
    assert.match(chat, /expired \? error : `\*\*Error:\*\* \$\{error\}`/);
    assert.match(chat, /\{sessionExpired && \(/);
    assert.match(chat, /<ReindexPrompt \/>/);
});

test("the file explorer offers the re-index instead of its generic failure", () => {
    assert.match(tree, /if \(isSessionExpired\(error\)\)/);
    assert.match(tree, /<ReindexPrompt className="m-2" \/>/);
    // The generic message is still there for every other failure.
    assert.ok(tree.includes("Error loading explorer."));
    assert.ok(
        tree.indexOf("isSessionExpired(error)") < tree.indexOf("Error loading explorer."),
        "the expired case is checked first, or it would never be reached",
    );
});


// ---------------------------------------------------------------- what a catch block is handed

test("a rejected request is classified from whatever it threw", () => {
    // serverFetch and responseError both reject with an Error carrying the backend's detail.
    assert.equal(sessionExpiredFrom(new Error(SESSION_EXPIRED_MESSAGE)), true);
    assert.equal(sessionExpiredFrom(SESSION_EXPIRED_MESSAGE), true, "a bare string too");
    assert.equal(sessionExpiredFrom(new TypeError(SESSION_EXPIRED_MESSAGE)), true, "any Error subclass");
});

test("anything else thrown is not an expired session", () => {
    for (const thrown of [
        new Error("Failed to fetch repository overview"),
        new Error("Failed to fetch dependency graph"),
        "Repository not found",
        // `err.message` on each of these is undefined; a shape assumption would throw or
        // silently offer a re-index for a bug in the panel.
        { detail: SESSION_EXPIRED_MESSAGE },
        { message: SESSION_EXPIRED_MESSAGE },
        null,
        undefined,
        404,
    ]) {
        assert.equal(sessionExpiredFrom(thrown), false, `must not match: ${JSON.stringify(thrown)}`);
    }
});

// ---------------------------------------------------------------- the two panels

test("the overview panel offers the re-index instead of its empty state", () => {
    assert.match(panel, /if \(sessionExpiredFrom\(err\)\) setSessionExpired\(true\);/);
    // The offer stands where "No metadata available." would be, and is checked before the
    // overview itself: with no overview loaded, the empty state would otherwise win.
    assert.match(panel, /\) : sessionExpired \? \(\s*<ReindexPrompt \/>\s*\) : overview \? \(/);
    assert.ok(panel.includes("No metadata available."), "the empty state is kept for every other case");
});

test("the graph tab offers it too, in place of its own empty state", () => {
    assert.match(panel, /\) : sessionExpired \? \(\s*<ReindexPrompt \/>\s*\) : graph && graph\.nodes\.length > 0 \? \(/);
    assert.ok(panel.includes("No graph data available."), "the empty state is kept for every other case");
});

test("both panels read one flag, because they are two views of one repository", () => {
    assert.equal(panel.match(/<ReindexPrompt \/>/g)?.length, 2);
    assert.equal(panel.match(/const \[sessionExpired, setSessionExpired\] = useState\(false\);/g)?.length, 1);
});

test("loading a different repository clears the offer", () => {
    // loadOverview resets every piece of per-repository state; the flag is one of them.
    const reset = panel.indexOf("setSessionExpired(false)");
    assert.ok(reset !== -1, "the flag is cleared when the panel reloads");
    assert.ok(reset < panel.indexOf("fetchRepoOverview(repoId)"), "cleared before the request, not after");
});

test("the graph is not re-requested once the repository is known to be gone", () => {
    assert.match(panel, /if \(activeTab !== "graph" \|\| graph \|\| sessionExpired\) return;/);
});

test("neither panel logs the expired session as an unexplained failure", () => {
    // console.error stays for real faults; it must be the `else`, not the only branch.
    for (const what of ["overview", "graph"]) {
        const at = panel.indexOf(`Failed to load ${what}`);
        assert.ok(at !== -1, `the generic log is kept for ${what}`);
        assert.ok(
            panel.lastIndexOf("else console.error", at) !== -1 || panel.lastIndexOf("else console.error") > -1,
            `the ${what} log is behind an else`,
        );
    }
    assert.equal(panel.match(/else console\.error/g)?.length, 2);
});
