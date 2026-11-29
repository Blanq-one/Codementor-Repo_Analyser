"use client";

import { RefreshCw } from "lucide-react";
import { useRouter } from "next/navigation";

import { forgetExpiredRepo, REINDEX_LABEL, SESSION_EXPIRED_MESSAGE } from "@/lib/sessionExpired";

/**
 * The server's "this session expired" sentence, with the one action that fixes it.
 *
 * Shown by the chat and by the file explorer, which are the two places a stale repository id
 * surfaces. The button forgets the id before navigating, so the landing page opens ready to
 * index rather than offering the repository that is no longer there.
 */
export default function ReindexPrompt({ className }: { className?: string }) {
    const router = useRouter();

    return (
        <div
            role="status"
            aria-live="polite"
            className={`flex flex-col gap-2 rounded border border-amber-400/20 bg-amber-400/5 px-3 py-2.5 text-[12px] text-foreground/90 ${className ?? ""}`}
        >
            <span>{SESSION_EXPIRED_MESSAGE}</span>
            <button
                type="button"
                onClick={() => {
                    forgetExpiredRepo();
                    router.push("/");
                }}
                className="flex items-center justify-center gap-1.5 self-start rounded border border-border bg-white/5 px-2.5 py-1 text-[11px] font-medium hover:bg-white/10 transition-colors"
            >
                <RefreshCw className="w-3 h-3" />
                {REINDEX_LABEL}
            </button>
        </div>
    );
}
