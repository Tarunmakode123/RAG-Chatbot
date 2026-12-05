"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  FileText,
  Info,
  MessageSquareText,
  RotateCcw,
  Send,
  ShieldAlert,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  X,
} from "lucide-react";
import type { ChatMessage, ChatResponse, ChatTurn, QuotaInfo } from "@/types/chat";
import { BrightwaveLogo } from "@/components/BrightwaveLogo";

const SUGGESTED_QUESTIONS = [
  "What is the grace period for arriving late?",
  "How do I report an IT security incident?",
  "What are the password and MFA requirements?",
  "What is the remote work and MDM phone policy?",
];

const REFUSAL_FLAGS = new Set([
  "prompt_injection",
  "prompt_injection_llm",
  "legal_medical_advice",
  "off_topic",
  "low_retrieval_score",
  "not_found_in_context",
  "input_too_long",
  "empty_question",
  "invalid_citation",
  "groundedness_failed",
  "system_prompt_leak_blocked",
]);

interface ChatWidgetProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  queuedPrompt: string | null;
  onConsumeQueuedPrompt: () => void;
  onResponseReceived?: () => void;
}

export function ChatWidget({
  isOpen,
  onOpenChange,
  queuedPrompt,
  onConsumeQueuedPrompt,
  onResponseReceived,
}: ChatWidgetProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [expandedChips, setExpandedChips] = useState<Record<string, boolean>>({});
  const [quota, setQuota] = useState<QuotaInfo | null>(null);
  const [clientId, setClientId] = useState<string>("");
  const [conversationId, setConversationId] = useState<string>(() =>
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `conv-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    try {
      const existing = window.localStorage.getItem("brightwave_user_id");
      if (existing) {
        setClientId(existing);
      } else {
        const generated =
          typeof crypto !== "undefined" && crypto.randomUUID
            ? crypto.randomUUID()
            : `bw-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        window.localStorage.setItem("brightwave_user_id", generated);
        setClientId(generated);
      }
    } catch {
      setClientId("browser-session");
    }
  }, []);

  useEffect(() => {
    if (isOpen) {
      inputRef.current?.focus();
      if (clientId) {
        void fetch("/api/quota", { headers: { "X-User-Id": clientId } })
          .then((r) => (r.ok ? r.json() : null))
          .then((q: QuotaInfo | null) => {
            if (q) setQuota(q);
          })
          .catch(() => {});
      }
    }
  }, [isOpen, clientId]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && isOpen) {
        onOpenChange(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onOpenChange]);

  useEffect(() => {
    if (isOpen && queuedPrompt && !isLoading) {
      const promptToSend = queuedPrompt;
      onConsumeQueuedPrompt();
      void sendMessage(promptToSend);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, queuedPrompt]);

  function buildHistoryTurns(currentMessages: ChatMessage[]): ChatTurn[] {
    return currentMessages
      .filter((msg) => !msg.isError)
      .slice(-8)
      .map((msg) => ({
        role: msg.role,
        content: msg.content,
      }));
  }

  async function sendMessage(rawText?: string) {
    const question = (rawText ?? input).trim();
    if (!question || isLoading) return;

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: question,
    };

    const history = buildHistoryTurns(messages);
    setMessages((prev) => [...prev, userMsg]);
    if (rawText === undefined) {
      setInput("");
    }
    setIsLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(clientId ? { "X-User-Id": clientId } : {}),
        },
        body: JSON.stringify({ question, history, conversation_id: conversationId }),
      });

      if (!res.ok) {
        let friendly = "Unable to reach the policy assistant right now. Please try again.";
        if (res.status === 429) {
          friendly =
            "Rate or daily token quota reached for this session. Please wait a moment and try again.";
        } else if (res.status === 413) {
          friendly = "Your message was too large. Please shorten your question and try again.";
        }
        try {
          const errJson = (await res.json()) as { detail?: string; quota?: QuotaInfo };
          if (errJson.detail) friendly = errJson.detail;
          if (errJson.quota) setQuota(errJson.quota);
        } catch {
          // Keep default friendly message
        }
        setMessages((prev) => [
          ...prev,
          {
            id: `err-${Date.now()}`,
            role: "assistant",
            content: friendly,
            isError: true,
          },
        ]);
        return;
      }

      const data = (await res.json()) as ChatResponse;
      if (data.metadata?.quota) {
        setQuota(data.metadata.quota);
      }
      const isRefusal =
        (data.flags || []).some((flag) => REFUSAL_FLAGS.has(flag)) ||
        data.answer.trim() === "I couldn't find this in the documents.";

      setMessages((prev) => [
        ...prev,
        {
          id: `asst-${Date.now()}`,
          role: "assistant",
          content: data.answer,
          sources: data.sources || [],
          flags: data.flags || [],
          latencyMs: data.latency_ms,
          runId: data.run_id,
          feedbackScore: null,
          isRefusal,
        },
      ]);
      onResponseReceived?.();
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content:
            "Connection interrupted before a response arrived. Please check your connection and try again.",
          isError: true,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }

  async function handleFeedback(messageId: string, runId: string | null | undefined, score: 0 | 1) {
    setMessages((prev) =>
      prev.map((msg) => (msg.id === messageId ? { ...msg, feedbackScore: score } : msg))
    );

    if (!runId) return;
    try {
      await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, score }),
      });
    } catch {
      // Non-blocking feedback submission
    }
  }

  function toggleChip(chipKey: string) {
    setExpandedChips((prev) => ({ ...prev, [chipKey]: !prev[chipKey] }));
  }

  function clearChat() {
    setMessages([]);
    setExpandedChips({});
    setInput("");
    setConversationId(
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `conv-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    );
    inputRef.current?.focus();
  }

  function getRefusalLabel(flags?: string[]): string {
    if (!flags || flags.length === 0) return "Policy notice";
    if (flags.includes("low_retrieval_score") || flags.includes("not_found_in_context")) {
      return "Not found in the documents";
    }
    if (flags.includes("prompt_injection") || flags.includes("prompt_injection_llm")) {
      return "Request declined";
    }
    if (flags.includes("legal_medical_advice") || flags.includes("off_topic")) {
      return "Outside assistant scope";
    }
    return "Policy notice";
  }

  function formatShortFileName(file: string): string {
    return file.replace("Brightwave_", "").replace(".pdf", "");
  }

  return (
    <>
      {!isOpen && (
        <button
          type="button"
          onClick={() => onOpenChange(true)}
          aria-label="Open Brightwave Help Assistant"
          data-testid="chat-launcher"
          className="group fixed bottom-[calc(1rem+env(safe-area-inset-bottom))] right-3 z-40 flex items-center gap-2 rounded-full border border-teal-600/20 bg-teal-700 px-4 py-3 text-sm font-semibold text-white shadow-xl shadow-teal-950/25 transition duration-200 hover:-translate-y-0.5 hover:bg-teal-800 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-offset-2 sm:bottom-5 sm:right-5 sm:gap-3 sm:px-5 sm:py-3.5 dark:border-teal-400/20 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400"
        >
          <span className="relative flex h-2.5 w-2.5">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-300 opacity-75" />
            <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-emerald-300 dark:bg-slate-900" />
          </span>
          <MessageSquareText className="h-4 w-4 transition group-hover:scale-110" aria-hidden="true" />
          <span>Ask Policy AI</span>
        </button>
      )}

      {isOpen && (
        <section
          role="dialog"
          aria-label="Brightwave Help Assistant Chat"
          data-testid="chat-panel"
          className="fixed bottom-[calc(5.25rem+env(safe-area-inset-bottom))] right-3 z-50 flex h-[min(70dvh,560px)] min-h-[320px] w-[calc(100vw-1.5rem)] max-w-[385px] flex-col overflow-hidden rounded-2xl bg-white shadow-2xl ring-1 ring-slate-900/10 dark:bg-slate-900 dark:ring-white/10 sm:bottom-5 sm:right-5 sm:h-[min(560px,calc(100dvh-2.5rem))] sm:w-[min(385px,calc(100vw-2rem))]"
        >
          {/* Header */}
          <header className="flex items-start justify-between gap-2 border-b border-slate-800 bg-gradient-to-r from-slate-950 via-slate-900 to-teal-950 px-4 py-3.5 text-white sm:rounded-t-2xl">
            <div className="flex min-w-0 items-center gap-2.5">
              <BrightwaveLogo size="sm" />
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="inline-flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]" />
                  <h2 className="truncate text-sm font-semibold tracking-tight">
                    Brightwave Help Assistant
                  </h2>
                </div>
                <p className="mt-0.5 text-[11px] text-slate-300">
                  Demo using fictional company documents
                </p>
              </div>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={clearChat}
                title="Clear chat"
                aria-label="Clear chat"
                className="rounded-lg p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white focus:outline-none focus:ring-2 focus:ring-teal-400"
              >
                <RotateCcw className="h-4 w-4" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onOpenChange(false)}
                title="Close chat"
                aria-label="Close chat"
                className="rounded-lg p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white focus:outline-none focus:ring-2 focus:ring-teal-400"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </header>

          {/* Daily Token Quota Bar */}
          {quota && (
            <div className="border-b border-slate-200 bg-slate-50 px-4 py-1.5 text-[10px] text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-300">
              <div className="flex items-center justify-between">
                <span title="Per browser identity, not project-wide usage">Daily token budget · this browser</span>
                <span className="font-mono font-semibold">
                  {quota.used_tokens.toLocaleString()} / {quota.limit_tokens.toLocaleString()}
                </span>
              </div>
              <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className={`h-full transition-all ${
                    quota.remaining_tokens <= quota.limit_tokens * 0.15
                      ? "bg-amber-500"
                      : "bg-teal-600 dark:bg-teal-400"
                  }`}
                  style={{
                    width: `${Math.min(
                      100,
                      Math.round((quota.used_tokens / Math.max(1, quota.limit_tokens)) * 100)
                    )}%`,
                  }}
                />
              </div>
              <p className="mt-1 text-[9px] text-slate-500 dark:text-slate-400">
                Cached answers use 0 new tokens. Project-wide usage is shown in Token &amp; Cost analytics.
              </p>
            </div>
          )}

          {/* Messages */}
          <div className="min-h-0 flex-1 space-y-3.5 overflow-y-auto overscroll-contain px-3 py-3 sm:px-4 sm:py-4">
            {messages.length === 0 && (
              <div className="space-y-3.5">
                <div className="rounded-xl border border-teal-200/80 bg-gradient-to-br from-teal-50/90 to-white p-3.5 text-xs leading-relaxed text-slate-700 dark:border-teal-900/60 dark:from-teal-950/40 dark:to-slate-900 dark:text-slate-300">
                  <div className="mb-1 flex items-center gap-1.5 font-semibold text-teal-800 dark:text-teal-300">
                    <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Policy-Grounded Answers Only</span>
                  </div>
                  Ask about Brightwave HR or IT/Security policies. Every answer cites its exact
                  handbook file and page number.
                </div>
                <div>
                  <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    Try asking
                  </p>
                  <div className="space-y-1.5">
                    {SUGGESTED_QUESTIONS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => void sendMessage(q)}
                        className="block w-full rounded-xl border border-slate-200 bg-slate-50/80 px-3 py-2 text-left text-xs font-medium text-slate-700 transition hover:border-teal-500 hover:bg-teal-50/70 dark:border-slate-700/80 dark:bg-slate-800/70 dark:text-slate-200 dark:hover:border-teal-400"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-teal-700 px-3.5 py-2.5 text-sm leading-relaxed text-white shadow-sm dark:bg-teal-600">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              if (msg.isError) {
                return (
                  <div key={msg.id} className="flex justify-start">
                    <div className="max-w-[92%] rounded-2xl rounded-bl-sm border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs leading-relaxed text-rose-900 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              return (
                <div key={msg.id} className="flex flex-col items-start gap-1.5">
                  <div
                    className={
                      msg.isRefusal
                        ? "max-w-[93%] rounded-2xl rounded-bl-sm border border-amber-200/90 bg-amber-50/90 px-3.5 py-2.5 text-sm leading-relaxed text-slate-800 dark:border-amber-900/50 dark:bg-amber-950/30 dark:text-amber-100"
                        : "max-w-[93%] rounded-2xl rounded-bl-sm border border-slate-200/90 bg-slate-50 px-3.5 py-2.5 text-sm leading-relaxed text-slate-800 dark:border-slate-700/80 dark:bg-slate-800/90 dark:text-slate-100"
                    }
                  >
                    {msg.isRefusal && (
                      <div className="mb-1 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-amber-800 dark:text-amber-300">
                        {msg.flags?.includes("prompt_injection") ? (
                          <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                        ) : (
                          <Info className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        <span>{getRefusalLabel(msg.flags)}</span>
                      </div>
                    )}
                    <p className="whitespace-pre-wrap">{msg.content}</p>
                  </div>

                  {/* Source chips */}
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="w-full max-w-[93%] space-y-1.5">
                      <div className="flex flex-wrap gap-1.5">
                        {msg.sources.map((src, idx) => {
                          const chipKey = `${msg.id}-${src.chunk_id}-${idx}`;
                          const expanded = !!expandedChips[chipKey];
                          return (
                            <button
                              key={chipKey}
                              type="button"
                              onClick={() => toggleChip(chipKey)}
                              aria-expanded={expanded}
                              title={`${src.file} (Page ${src.page})`}
                              data-testid="source-chip"
                              className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50/90 px-2.5 py-1 text-[11px] font-medium text-teal-900 transition hover:border-teal-400 hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/60 dark:text-teal-200"
                            >
                              <FileText className="h-3 w-3 shrink-0" aria-hidden="true" />
                              <span className="max-w-[140px] truncate font-mono">
                                {formatShortFileName(src.file)}
                              </span>
                              <span className="rounded bg-teal-700/10 px-1 py-0.5 font-semibold dark:bg-teal-400/10">
                                p.{src.page}
                              </span>
                              {expanded ? (
                                <ChevronUp className="h-3 w-3 shrink-0" aria-hidden="true" />
                              ) : (
                                <ChevronDown className="h-3 w-3 shrink-0" aria-hidden="true" />
                              )}
                            </button>
                          );
                        })}
                      </div>

                      {msg.sources.map((src, idx) => {
                        const chipKey = `${msg.id}-${src.chunk_id}-${idx}`;
                        if (!expandedChips[chipKey]) return null;
                        return (
                          <div
                            key={`${chipKey}-snippet`}
                            className="rounded-xl border border-slate-200 bg-white p-2.5 text-xs text-slate-600 shadow-sm dark:border-slate-700 dark:bg-slate-950 dark:text-slate-300"
                          >
                            <div className="mb-1 flex items-center justify-between gap-2 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                              <span className="truncate font-mono">
                                {src.file} · p.{src.page}
                              </span>
                              <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] dark:bg-slate-800">
                                {src.score.toFixed(2)}
                              </span>
                            </div>
                            <p className="leading-relaxed">{src.snippet}</p>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {/* Feedback & latency */}
                  <div className="flex items-center gap-2 pl-1 text-[11px] text-slate-400">
                    <button
                      type="button"
                      onClick={() => void handleFeedback(msg.id, msg.runId, 1)}
                      aria-label="Thumbs up"
                      aria-pressed={msg.feedbackScore === 1}
                      className={`rounded p-1 transition hover:bg-slate-100 dark:hover:bg-slate-800 ${
                        msg.feedbackScore === 1
                          ? "text-teal-700 dark:text-teal-400"
                          : "text-slate-400 hover:text-slate-600"
                      }`}
                    >
                      <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleFeedback(msg.id, msg.runId, 0)}
                      aria-label="Thumbs down"
                      aria-pressed={msg.feedbackScore === 0}
                      className={`rounded p-1 transition hover:bg-slate-100 dark:hover:bg-slate-800 ${
                        msg.feedbackScore === 0
                          ? "text-rose-600 dark:text-rose-400"
                          : "text-slate-400 hover:text-slate-600"
                      }`}
                    >
                      <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                    {typeof msg.latencyMs === "number" && (
                      <span className="font-mono text-[10px]">{Math.round(msg.latencyMs)} ms</span>
                    )}
                    {msg.flags?.includes("cache_hit") && (
                      <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300">
                        cached · 0 tok
                      </span>
                    )}
                  </div>
                </div>
              );
            })}

            {isLoading && (
              <div className="flex justify-start" aria-live="polite" aria-label="Assistant is typing">
                <div className="flex items-center gap-1.5 rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-3.5 py-2.5 dark:border-slate-700 dark:bg-slate-800">
                  <span className="h-2 w-2 animate-bounce rounded-full bg-teal-600 [animation-delay:-0.2s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-teal-600 [animation-delay:-0.1s]" />
                  <span className="h-2 w-2 animate-bounce rounded-full bg-teal-600" />
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input */}
          <form
            onSubmit={(event) => {
              event.preventDefault();
              void sendMessage();
            }}
            className="shrink-0 border-t border-slate-200 bg-slate-50/60 p-3 sm:rounded-b-2xl dark:border-slate-800 dark:bg-slate-950/50"
          >
            <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-1.5 shadow-sm focus-within:border-teal-600 focus-within:ring-1 focus-within:ring-teal-600 dark:border-slate-700 dark:bg-slate-900">
              <input
                ref={inputRef}
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about HR or IT security policy..."
                aria-label="Policy question input"
                maxLength={1000}
                disabled={isLoading}
                className="w-full min-w-0 bg-transparent py-2 text-base text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-slate-100 sm:text-sm"
              />
              <button
                type="submit"
                disabled={isLoading || !input.trim()}
                aria-label="Send message"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-teal-700 text-white transition hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-teal-500 dark:text-slate-950"
              >
                <Send className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
            <div className="mt-1.5 flex items-center justify-between px-1 text-[10px] text-slate-400">
              <span>Enter to send · Esc to close</span>
              <span>{input.length}/1000</span>
            </div>
          </form>
        </section>
      )}
    </>
  );
}
