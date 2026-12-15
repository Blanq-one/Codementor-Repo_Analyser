/**
 * What the chat shows for the `agents` mode: one line per step of the trace, and the verifier's
 * report on the citations in the answer.
 *
 * The server sends each step as it finishes: `{name, status, detail, ms, calls, data}`. `status`
 * is "ran" or "skipped"; a skipped step is shown, dimmed, because "the analyst had nothing to say"
 * is part of the trace and hiding it would make the route look shorter than it was. Older
 * servers (and deep mode) send only `{name, detail}`, and every field here is optional for that
 * reason: nothing below assumes a field the server may not have sent.
 *
 * Declared here rather than in lib/api.ts so that this module imports nothing: `npm test` runs
 * the TypeScript directly, and lib/api.ts pulls in the fetch wrapper with it.
 *
 * **The verifier checks citation hygiene, not truth**, and the wording below says so: a citation
 * that "could not be verified" is one the checker could not match to the repository, not one that
 * is certainly wrong, which is why a soft failure is a warning and only a hard one is struck out.
 */

export interface AgentStep {
    name: string;
    detail: string;
    /** "ran" or "skipped"; absent from deep mode, which only reports agents that ran. */
    status?: string;
    ms?: number;
    calls?: number;
    data?: Record<string, unknown>;
}

export interface CitationCheck {
    citation: string;
    ok: boolean;
    reasons: string[];
    identifiers_checked: number;
    in_prompt: boolean;
}

export interface Verification {
    total: number;
    passed: number;
    failed: number;
    identifiers_checked: number;
    items: CitationCheck[];
}

export function isSkipped(step: AgentStep): boolean {
    return step.status === "skipped";
}

/** "412 ms · 1 model call", or "" when the server sent neither number. */
export function stepMeta(step: AgentStep): string {
    const parts: string[] = [];
    if (typeof step.ms === "number") parts.push(`${step.ms} ms`);
    if (typeof step.calls === "number") parts.push(modelCalls(step.calls));
    return parts.join(" · ");
}

export function modelCalls(n: number): string {
    return `${n} model call${n === 1 ? "" : "s"}`;
}

/** The total over a whole answer, or "" when the server did not report one. */
export function totalCallsLine(n: number | undefined): string {
    return typeof n === "number" ? `Model calls for this answer: ${n}` : "";
}

const HARD = ["file_missing", "range_invalid", "range_outside_file"];

export type Severity = "ok" | "soft" | "hard";

/** hard: the file or line range does not exist; soft: only a named identifier was not in the lines. */
export function severity(check: CitationCheck): Severity {
    if (check.ok) return "ok";
    return check.reasons.some((r) => HARD.includes(r)) ? "hard" : "soft";
}

export function reasonText(reason: string): string {
    if (reason === "file_missing") return "file not found in the repository";
    if (reason === "range_invalid") return "the line range is not valid";
    if (reason === "range_outside_file") return "the line range is outside the file";
    if (reason.startsWith("identifier_missing:")) {
        return `not found in those lines: ${reason.slice("identifier_missing:".length)}`;
    }
    return reason;
}

/** One sentence for the Verification header; the empty report says there was nothing to check. */
export function verificationSummary(v: Verification | undefined | null): string {
    if (!v) return "";
    if (v.total === 0) return "The answer cited no file locations to check.";
    return `${v.passed} of ${v.total} citation${v.total === 1 ? "" : "s"} in the answer matched the repository.`;
}

/** The short form shown beside the collapsed header: "3/4", or "" when there is no report. */
export function verificationBadge(v: Verification | undefined | null): string {
    return v && v.total > 0 ? `${v.passed}/${v.total}` : "";
}
