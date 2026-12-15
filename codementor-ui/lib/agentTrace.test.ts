// Run with `npm test`.
//
// The trace the `agents` mode sends and the verifier's report on the answer's citations. What has
// to hold is that a field the server did not send is never invented, a skipped step is still a
// step, and a soft failure (a name not found in the lines) is never presented as a missing file.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
    isSkipped,
    modelCalls,
    reasonText,
    severity,
    stepMeta,
    totalCallsLine,
    verificationBadge,
    verificationSummary,
    type CitationCheck,
    type Verification,
} from "./agentTrace.ts";

const check = (over: Partial<CitationCheck>): CitationCheck => ({
    citation: "pkg/signer.py (lines 6-7)",
    ok: true,
    reasons: [],
    identifiers_checked: 0,
    in_prompt: true,
    ...over,
});

test("a deep-mode step with only a name and a detail has no meta line and is not skipped", () => {
    const step = { name: "planner", detail: "planned 3 step(s)" };
    assert.equal(stepMeta(step), "");
    assert.equal(isSkipped(step), false);
});

test("the meta line says milliseconds and model calls, singular and plural", () => {
    assert.equal(stepMeta({ name: "mentor", detail: "", ms: 412, calls: 1 }), "412 ms · 1 model call");
    assert.equal(stepMeta({ name: "memory", detail: "", ms: 3, calls: 0 }), "3 ms · 0 model calls");
    assert.equal(stepMeta({ name: "x", detail: "", ms: 0 }), "0 ms");
    assert.equal(modelCalls(2), "2 model calls");
});

test("a skipped step is recognised, and nothing is invented for it", () => {
    const step = { name: "analyst", detail: "no structural answer for this question", status: "skipped" };
    assert.equal(isSkipped(step), true);
    assert.equal(stepMeta(step), "");
});

test("the total line appears only when the server reported a total", () => {
    assert.equal(totalCallsLine(undefined), "");
    assert.equal(totalCallsLine(1), "Model calls for this answer: 1");
    assert.equal(totalCallsLine(0), "Model calls for this answer: 0");
});

test("a missing file or range is a hard failure; a missing name alone is soft", () => {
    assert.equal(severity(check({})), "ok");
    assert.equal(severity(check({ ok: false, reasons: ["file_missing"] })), "hard");
    assert.equal(severity(check({ ok: false, reasons: ["range_outside_file"] })), "hard");
    assert.equal(severity(check({ ok: false, reasons: ["range_invalid"] })), "hard");
    assert.equal(severity(check({ ok: false, reasons: ["identifier_missing:Signer"] })), "soft");
});

test("reasons read as sentences, and an unknown one is passed through rather than hidden", () => {
    assert.equal(reasonText("file_missing"), "file not found in the repository");
    assert.equal(reasonText("identifier_missing:Signer,sign"), "not found in those lines: Signer,sign");
    assert.equal(reasonText("something_new"), "something_new");
});

test("the summary says what matched, and says plainly when there was nothing to check", () => {
    const v = (total: number, passed: number): Verification => ({
        total,
        passed,
        failed: total - passed,
        identifiers_checked: 0,
        items: [],
    });
    assert.equal(verificationSummary(v(4, 3)), "3 of 4 citations in the answer matched the repository.");
    assert.equal(verificationSummary(v(1, 1)), "1 of 1 citation in the answer matched the repository.");
    assert.equal(verificationSummary(v(0, 0)), "The answer cited no file locations to check.");
    assert.equal(verificationSummary(undefined), "");
    assert.equal(verificationBadge(v(4, 3)), "3/4");
    assert.equal(verificationBadge(v(0, 0)), "");
    assert.equal(verificationBadge(null), "");
});

test("the wording never claims the answer is true or false", () => {
    const source = readFileSync(new URL("./agentTrace.ts", import.meta.url), "utf8");
    assert.match(source, /citation hygiene, not truth/);
    assert.doesNotMatch(verificationSummary({ total: 2, passed: 0, failed: 2, identifiers_checked: 0, items: [] }), /wrong|false|incorrect/i);
});

test("the stream parser forwards the whole step, so no field the server sent is dropped", () => {
    const api = readFileSync(new URL("./api.ts", import.meta.url), "utf8");
    assert.match(api, /case "agent":\s*callbacks\.onAgent\?\.\(/);
    assert.doesNotMatch(api, /onAgent\?\.\(\{ name: data\.name, detail: data\.detail \}\)/);
    assert.match(api, /verification\?: Verification/);
});
