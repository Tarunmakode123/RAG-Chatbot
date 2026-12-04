"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  ArrowLeft,
  Coins,
  DatabaseZap,
  ExternalLink,
  Gauge,
  LayoutDashboard,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  Users,
} from "lucide-react";
import { BrightwaveLogo } from "@/components/BrightwaveLogo";
import { AnalyticsProvider, useAnalytics } from "@/context/AnalyticsContext";
import { ChatWidget } from "@/components/ChatWidget";
import { useTheme } from "@/hooks/useTheme";

const NAV_ITEMS = [
  { href: "/analytics", label: "Overview", icon: LayoutDashboard },
  { href: "/analytics/tokens", label: "Token & Cost", icon: Coins },
  { href: "/analytics/performance", label: "Performance", icon: Gauge },
  { href: "/analytics/rag", label: "RAG Pipeline", icon: DatabaseZap },
  { href: "/analytics/safety", label: "Quality & Safety", icon: ShieldCheck },
  { href: "/analytics/users", label: "Admin & Users", icon: Users },
];

function AdminGate({ children }: { children: React.ReactNode }) {
  const [checking, setChecking] = useState(true);
  const [authenticated, setAuthenticated] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    fetch("/api/admin/session", { cache: "no-store" })
      .then((res) => { if (active) setAuthenticated(res.ok); })
      .catch(() => { if (active) setAuthenticated(false); })
      .finally(() => { if (active) setChecking(false); });
    return () => { active = false; };
  }, []);
  async function login(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError("");
    try {
      const res = await fetch("/api/admin/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ email, password }) });
      if (!res.ok) { const body = await res.json(); throw new Error(body.detail || "Login failed."); }
      setAuthenticated(true); setPassword("");
    } catch (err) { setError(err instanceof Error ? err.message : "Unable to sign in."); }
  }
  if (checking) return <div className="grid min-h-screen place-items-center bg-slate-950 text-slate-300">Checking admin session…</div>;
  if (!authenticated) return <main className="grid min-h-screen place-items-center bg-slate-950 px-4 text-slate-100"><form onSubmit={login} className="w-full max-w-sm space-y-4 rounded-2xl border border-slate-700 bg-slate-900 p-7 shadow-2xl"><div><p className="text-xs font-semibold uppercase tracking-[0.2em] text-teal-400">Brightwave Console</p><h1 className="mt-2 text-2xl font-bold">Admin sign in</h1><p className="mt-1 text-sm text-slate-400">Sign in with the configured Super Admin account.</p></div><label className="block text-sm">Email<input required type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2" /></label><label className="block text-sm">Password<input required type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2" /></label>{error && <p role="alert" className="text-sm text-rose-400">{error}</p>}<button className="w-full rounded-lg bg-teal-500 px-4 py-2.5 font-semibold text-slate-950">Sign in</button></form></main>;
  return <>{children}</>;
}
function AnalyticsShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [darkMode, toggleTheme] = useTheme();
  const {
    hours,
    setHours,
    autoSync,
    setAutoSync,
    loading,
    data,
    errorMsg,
    fetchMetrics,
    chatOpen,
    setChatOpen,
    langsmithUrl,
    geminiUsageUrl,
  } = useAnalytics();

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Slim Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/95 backdrop-blur-md dark:border-slate-800 dark:bg-slate-900/95">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Portal</span>
            </Link>
            <div className="flex items-center gap-2.5">
              <BrightwaveLogo size="sm" />
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                    Brightwave Observability
                  </h1>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    data?.langsmith_connected
                      ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                      : "bg-amber-50 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      data?.langsmith_connected ? "bg-emerald-500" : "bg-amber-500"
                    }`}
                  />
                  {data?.langsmith_connected ? "LangSmith Live" : "Offline"}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                {data?.project ? `Project: ${data.project}` : "LangSmith telemetry"}
                {data?.synced_at
                  ? ` · Synced ${new Date(data.synced_at).toLocaleTimeString()}`
                  : ""}
              </p>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <a
              href={langsmithUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:border-teal-500 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <span>LangSmith</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>

            <a
              href={geminiUsageUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 transition hover:border-teal-500 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <span>AI Studio</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>

            <select
              value={hours}
              onChange={(e) => setHours(Number(e.target.value))}
              aria-label="Time window"
              className="rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <option value={1}>Last 1 hour</option>
              <option value={24}>Last 24 hours</option>
              <option value={168}>Last 7 days</option>
              <option value={720}>Last 30 days</option>
            </select>

            <button
              type="button"
              onClick={() => setAutoSync((v) => !v)}
              className={`rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                autoSync
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300"
                  : "border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
              }`}
            >
              {autoSync ? "Auto 15s" : "Manual"}
            </button>

            <button
              type="button"
              onClick={() => void fetchMetrics(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>Sync</span>
            </button>

            <button
              type="button"
              onClick={async () => {
                await fetch("/api/admin/logout", { method: "POST" });
                window.location.reload();
              }}
              className="rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              Sign out
            </button>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-xl border border-slate-200 bg-white p-1.5 text-slate-700 transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Dedicated Page Navigation Bar */}
        <nav
          aria-label="Analytics sections"
          className="mx-auto flex max-w-6xl items-center gap-1.5 overflow-x-auto border-t border-slate-100 px-4 py-2 sm:px-6 dark:border-slate-800/80"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/analytics"
                ? pathname === "/analytics"
                : pathname?.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "bg-teal-700 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </header>

      <main className="portal-grid-bg mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-6 sm:px-6">
        {errorMsg && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
            {errorMsg}
          </div>
        )}
        {data?.langsmith_error && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
            LangSmith sync notice: {data.langsmith_error}
          </div>
        )}

        {children}
      </main>

      <ChatWidget
        isOpen={chatOpen}
        onOpenChange={setChatOpen}
        queuedPrompt={null}
        onConsumeQueuedPrompt={() => {}}
        onResponseReceived={() => {
          void fetchMetrics(true);
        }}
      />
    </div>
  );
}

export default function AnalyticsLayout({ children }: { children: React.ReactNode }) {
  return (
    <AdminGate>
      <AnalyticsProvider>
        <AnalyticsShell>{children}</AnalyticsShell>
      </AnalyticsProvider>
    </AdminGate>
  );
}
