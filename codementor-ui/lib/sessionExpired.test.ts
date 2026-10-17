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
} from "./sessionExpired.ts";

const guard = readFileSync(new URL("../../codeatlas/controllers/repo_guard.py", import.meta.url), "utf8");
const prompt = readFileSync(new URL("../components/ReindexPrompt.tsx", import.meta.url), "utf8");
const chat = readFileSync(new URL("../components/Chat/ChatWindow.tsx", import.meta.url), "utf8");
const tree = readFileSync(new URL("../components/Sidebar/RepoTree.tsx", import.meta.url), "utf8");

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
