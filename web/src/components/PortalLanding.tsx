"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  BarChart3,
  BookOpenCheck,
  CheckCircle2,
  FileCheck2,
  FileText,
  LockKeyhole,
  Mail,
  Moon,
  Search,
  ShieldCheck,
  Sparkles,
  Sun,
  Users,
} from "lucide-react";
import { BrightwaveLogo } from "@/components/BrightwaveLogo";
import { ChatWidget } from "@/components/ChatWidget";
import { useTheme } from "@/hooks/useTheme";

const QUICK_PILLS = [
  { label: "Late Grace Period", prompt: "What is the grace period for arriving late?" },
  { label: "Notice Period", prompt: "What is the notice period for confirmed employees?" },
  { label: "Password & MFA", prompt: "What are the password and MFA requirements?" },
  { label: "Incident SLA", prompt: "How do I report an IT security incident?" },
  { label: "Remote & MDM", prompt: "What is the remote work and MDM phone policy?" },
];

const HR_TOPICS = [
  {
    title: "Working Hours, Grace Period & Comp-Off",
    subtitle: "Standard shifts, core hours, late marks & compensatory leave",
    prompt: "What are the standard working hours, core hours, and grace period?",
  },
  {
    title: "Annual Leave, Sick Leave & Carryover",
    subtitle: "Leave entitlements, advance notice rules & public holidays",
    prompt: "How many days of annual leave and sick leave do employees receive?",
  },
  {
    title: "Hybrid Work & Outstation Remote Days",
    subtitle: "Weekly hybrid split and annual remote work allowance",
    prompt: "What is Brightwave's hybrid work and remote work eligibility policy?",
  },
  {
    title: "Probation, Notice Period & Grievance IC",
    subtitle: "Exit timelines, buyouts, referrals & Internal Committee contacts",
    prompt: "What is the notice period and how do employees contact the Internal Committee?",
  },
];

const IT_TOPICS = [
  {
    title: "Passwords, Passkeys & Mandatory MFA",
    subtitle: "Length, rotation rules & hardware/app MFA standards",
    prompt: "What are Brightwave's password complexity and MFA requirements?",
  },
  {
    title: "VPN, Endpoint Encryption & Personal Devices",
    subtitle: "Remote access controls and MDM enrolment rules for mobile email",
    prompt: "When is VPN required and when can personal phones access company email?",
  },
  {
    title: "Security Incident Reporting & SLAs",
    subtitle: "P1/P2/P3 response windows, phishing escalation & evidence rules",
    prompt: "How do I report an IT security incident and what are the response SLAs?",
  },
  {
    title: "Vulnerability Remediation & Data Handling",
    subtitle: "Critical patch timelines and confidential data classification",
    prompt: "How soon must critical vulnerabilities be fixed?",
  },
];

const TRUST_PILLARS = [
  {
    step: "01",
    title: "Page-Level Vector Retrieval",
    description:
      "Every page of both 8-page handbooks is indexed separately in Pinecone so citations never drift across pages.",
    icon: Search,
  },
  {
    step: "02",
    title: "Strict Guardrails & PII Redaction",
    description:
      "Personal identifiers (Aadhaar, PAN, Indian phone numbers, emails) are masked before any LLM call or LangSmith trace.",
    icon: ShieldCheck,
  },
  {
    step: "03",
    title: "Verifiable Inline Citations",
    description:
      "Every claim cites [filename.pdf p.X] and attaches clickable source chips so you can inspect the exact policy snippet.",
    icon: CheckCircle2,
  },
];

export function PortalLanding() {
  const [darkMode, toggleTheme] = useTheme();
  const [chatOpen, setChatOpen] = useState(false);
  const [queuedPrompt, setQueuedPrompt] = useState<string | null>(null);
  const [heroQuery, setHeroQuery] = useState("");
  const heroInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setChatOpen(true);
      }
    };
    window.addEventListener("keydown", onShortcut);
    return () => window.removeEventListener("keydown", onShortcut);
  }, []);

  function askQuestion(prompt: string) {
    const trimmed = prompt.trim();
    if (!trimmed) return;
    setQueuedPrompt(trimmed);
    setChatOpen(true);
  }

  function handleHeroSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!heroQuery.trim()) {
      setChatOpen(true);
      return;
    }
    const q = heroQuery.trim();
    setHeroQuery("");
    askQuestion(q);
  }

  return (
    <div className="flex min-h-screen flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-[#F7F6F2]/90 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#090D16]/90">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-2 px-3 py-3 sm:gap-4 sm:px-6">
          <div className="flex min-w-0 items-center gap-2 sm:gap-3">
            <BrightwaveLogo size="md" />
            <div>
              <span className="block truncate text-xs font-bold tracking-tight text-slate-900 dark:text-white sm:text-sm">
                Brightwave Technologies
              </span>
              <span className="block truncate text-[10px] text-slate-500 dark:text-slate-400 sm:text-[11px]">
                Employee Policy &amp; Help Portal
              </span>
            </div>
          </div>

          <nav className="hidden items-center gap-6 text-xs font-medium text-slate-600 dark:text-slate-300 md:flex">
            <a href="#policies" className="transition hover:text-teal-700 dark:hover:text-teal-400">
              Policy Handbooks
            </a>
            <a href="#how-it-works" className="transition hover:text-teal-700 dark:hover:text-teal-400">
              Trust &amp; Guardrails
            </a>
            <a href="#escalations" className="transition hover:text-teal-700 dark:hover:text-teal-400">
              Escalations
            </a>
            <Link
              href="/analytics"
              className="inline-flex items-center gap-1.5 rounded-lg border border-teal-200 bg-teal-50/80 px-2.5 py-1 font-semibold text-teal-800 transition hover:border-teal-400 hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300"
            >
              <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Analytics</span>
            </Link>
          </nav>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2.5">
            <Link
              href="/analytics"
              aria-label="Analytics Dashboard"
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2.5 py-2 text-xs font-semibold text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 md:hidden"
            >
              <BarChart3 className="h-4 w-4 text-teal-700 dark:text-teal-400" aria-hidden="true" />
            </Link>
            <span className="hidden rounded-full border border-amber-300/80 bg-amber-50 px-3 py-1 text-[11px] font-medium text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200 sm:inline-flex">
              Demo using fictional company documents
            </span>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-xl border border-slate-200 bg-white p-2 text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={() => setChatOpen(true)}
              className="hidden items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400 sm:inline-flex"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Ask AI</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="portal-grid-bg flex-1">
        {/* Hero Split */}
        <section className="mx-auto w-full max-w-6xl min-w-0 px-4 pb-8 pt-7 sm:px-6 sm:pb-12 sm:pt-14 lg:pt-16">
          <div className="grid min-w-0 grid-cols-1 items-start gap-7 sm:gap-9 lg:grid-cols-12 lg:items-center lg:gap-10">
            {/* Left Hero */}
            <div className="min-w-0 lg:col-span-7">
              <div className="mb-4 inline-flex max-w-full items-start gap-2 rounded-2xl border border-teal-200 bg-teal-50 px-3 py-2 text-[11px] font-semibold leading-snug text-teal-800 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300 sm:items-center sm:rounded-full sm:py-1 sm:text-xs">
                <BookOpenCheck className="h-3.5 w-3.5" aria-hidden="true" />
                <span className="min-w-0 whitespace-normal">Grounded exclusively in 2 internal policy handbooks</span>
              </div>

              <h1 className="max-w-3xl break-words text-[2rem] font-bold leading-[1.12] tracking-tight text-slate-900 dark:text-white sm:text-5xl sm:leading-[1.1]">
                Answers from Brightwave policy handbooks, cited down to the page.
              </h1>

              <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-600 dark:text-slate-300 sm:mt-4 sm:text-lg sm:leading-relaxed">
                Search HR benefits, leave policies, authentication standards, and incident SLAs.
                Every response is strictly verified against official handbook excerpts—or clearly
                declined if out of scope.
              </p>

              {/* Interactive Hero Search Bar */}
              <form
                onSubmit={handleHeroSubmit}
                className="mt-5 flex min-w-0 flex-col gap-2 rounded-2xl border border-slate-200/90 bg-white p-2 shadow-lg shadow-slate-900/5 focus-within:border-teal-600 focus-within:ring-2 focus-within:ring-teal-600/20 dark:border-slate-800 dark:bg-slate-900 sm:mt-7 sm:flex-row sm:items-center"
              >
                <div className="flex min-w-0 flex-1 items-center gap-2.5 px-2.5">
                  <Search className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
                  <input
                    ref={heroInputRef}
                    type="text"
                    value={heroQuery}
                    onChange={(e) => setHeroQuery(e.target.value)}
                    placeholder="Ask anything (e.g., notice period, MFA, hotel cap)..."
                    aria-label="Search Brightwave policies"
                    className="w-full min-w-0 bg-transparent py-2 text-base text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-slate-100 sm:text-sm"
                  />
                  <kbd className="hidden rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] text-slate-400 dark:border-slate-700 dark:bg-slate-800 sm:inline-block">
                    Ctrl+K
                  </kbd>
                </div>
                <button
                  type="submit"
                  className="inline-flex w-full shrink-0 items-center justify-center gap-2 rounded-xl bg-teal-700 px-5 py-3 text-sm font-semibold text-white transition hover:bg-teal-800 focus:outline-none focus:ring-2 focus:ring-teal-500 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400 sm:w-auto sm:py-2.5"
                >
                  <span>Ask Assistant</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </form>

              {/* Quick Topic Pills */}
              <div className="mt-4 flex min-w-0 flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  Popular:
                </span>
                {QUICK_PILLS.map((pill) => (
                  <button
                    key={pill.label}
                    type="button"
                    onClick={() => askQuestion(pill.prompt)}
                    className="rounded-full border border-slate-200 bg-white/90 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-teal-500 hover:bg-teal-50 hover:text-teal-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-teal-400"
                  >
                    {pill.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Right Hero Status & Citation Preview Card */}
            <div className="min-w-0 lg:col-span-5">
              <div className="min-w-0 rounded-2xl border border-slate-200/90 bg-white p-4 shadow-xl shadow-slate-900/5 dark:border-slate-800 dark:bg-slate-900/95 sm:p-5">
                <div className="flex items-center justify-between border-b border-slate-100 pb-3.5 dark:border-slate-800">
                  <div className="flex items-center gap-2">
                    <span className="inline-flex h-2.5 w-2.5 rounded-full bg-emerald-500" />
                    <span className="text-xs font-semibold text-slate-900 dark:text-white">
                      Indexed Knowledge Base
                    </span>
                  </div>
                  <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-mono text-[11px] font-medium text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                    16 Pages · 2 PDFs
                  </span>
                </div>

                <div className="mt-4 space-y-2.5">
                  <div className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-800/50">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <Users className="h-4 w-4 shrink-0 text-teal-700 dark:text-teal-400" />
                      <span className="truncate font-mono text-xs font-medium text-slate-800 dark:text-slate-200">
                        Brightwave_HR_Policy_Handbook.pdf
                      </span>
                    </div>
                    <span className="shrink-0 text-[11px] text-slate-500 dark:text-slate-400">
                      8 pages
                    </span>
                  </div>

                  <div className="flex items-center justify-between rounded-xl border border-slate-100 bg-slate-50/70 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-800/50">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <LockKeyhole className="h-4 w-4 shrink-0 text-teal-700 dark:text-teal-400" />
                      <span className="truncate font-mono text-xs font-medium text-slate-800 dark:text-slate-200">
                        Brightwave_IT_Security_Policy.pdf
                      </span>
                    </div>
                    <span className="shrink-0 text-[11px] text-slate-500 dark:text-slate-400">
                      8 pages
                    </span>
                  </div>
                </div>

                {/* Sample Verified Output Preview */}
                <div className="mt-4 rounded-xl border border-teal-200/70 bg-teal-50/50 p-3.5 dark:border-teal-900/60 dark:bg-teal-950/30">
                  <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold text-teal-800 dark:text-teal-300">
                    <span>Sample Verified Citation</span>
                    <span className="font-mono text-[10px] opacity-80">Cosine + Guardrails</span>
                  </div>
                  <p className="text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                    &ldquo;A grace period of 15 minutes applies to the start time for employees{" "}
                    <span className="font-mono font-semibold text-teal-800 dark:text-teal-300">
                      [Brightwave_HR_Policy_Handbook.pdf p.2]
                    </span>
                    .&rdquo;
                  </p>
                </div>

                <div className="mt-4 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                  <span className="inline-flex items-center gap-1.5">
                    <FileCheck2 className="h-3.5 w-3.5 text-teal-700 dark:text-teal-400" />
                    Demo using fictional company documents
                  </span>
                  <button
                    type="button"
                    onClick={() => setChatOpen(true)}
                    className="font-semibold text-teal-700 hover:underline dark:text-teal-400"
                  >
                    Open chat →
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Policy Domain Cards */}
        <section id="policies" className="mx-auto max-w-6xl px-3 pb-12 sm:px-6 sm:pb-16">
          <div className="mb-6 flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
                Browse Policy Domains
              </h2>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
                Select any topic below to launch the assistant with a pre-filled policy query.
              </p>
            </div>
          </div>

          <div className="grid gap-6 md:grid-cols-2">
            {/* HR Help Card */}
            <article className="flex flex-col rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm transition hover:border-teal-300 dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-teal-700">
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-teal-50 text-teal-700 dark:bg-teal-950/60 dark:text-teal-300">
                    <Users className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <h3 className="text-lg font-bold text-slate-900 dark:text-white">HR Help</h3>
                    <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      <FileText className="h-3 w-3" aria-hidden="true" />
                      Brightwave_HR_Policy_Handbook.pdf
                    </span>
                  </div>
                </div>
              </div>

              <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                Attendance rules, paid time off, hybrid/remote work guidelines, expense caps,
                exit notice periods, and workplace conduct.
              </p>

              <div className="mt-5 space-y-2.5">
                {HR_TOPICS.map((topic) => (
                  <button
                    key={topic.title}
                    type="button"
                    onClick={() => askQuestion(topic.prompt)}
                    className="group flex w-full items-center justify-between gap-3 rounded-xl border border-slate-200/90 bg-slate-50/70 px-4 py-3 text-left transition hover:border-teal-500 hover:bg-teal-50/60 dark:border-slate-800 dark:bg-slate-800/50 dark:hover:border-teal-500"
                  >
                    <div className="min-w-0">
                      <span className="block text-sm font-semibold text-slate-800 dark:text-slate-100">
                        {topic.title}
                      </span>
                      <span className="block truncate text-xs text-slate-500 dark:text-slate-400">
                        {topic.subtitle}
                      </span>
                    </div>
                    <ArrowRight
                      className="h-4 w-4 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-teal-700 dark:group-hover:text-teal-400"
                      aria-hidden="true"
                    />
                  </button>
                ))}
              </div>
            </article>

            {/* IT & Security Help Card */}
            <article className="flex flex-col rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm transition hover:border-teal-300 dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-teal-700">
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-slate-100 text-slate-800 dark:bg-slate-800 dark:text-teal-300">
                    <LockKeyhole className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <div>
                    <h3 className="text-lg font-bold text-slate-900 dark:text-white">
                      IT &amp; Security Help
                    </h3>
                    <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      <FileText className="h-3 w-3" aria-hidden="true" />
                      Brightwave_IT_Security_Policy.pdf
                    </span>
                  </div>
                </div>
              </div>

              <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                Authentication standards, VPN and MDM device rules, vulnerability patching SLAs,
                and security incident escalation procedures.
              </p>

              <div className="mt-5 space-y-2.5">
                {IT_TOPICS.map((topic) => (
                  <button
                    key={topic.title}
                    type="button"
                    onClick={() => askQuestion(topic.prompt)}
                    className="group flex w-full items-center justify-between gap-3 rounded-xl border border-slate-200/90 bg-slate-50/70 px-4 py-3 text-left transition hover:border-teal-500 hover:bg-teal-50/60 dark:border-slate-800 dark:bg-slate-800/50 dark:hover:border-teal-500"
                  >
                    <div className="min-w-0">
                      <span className="block text-sm font-semibold text-slate-800 dark:text-slate-100">
                        {topic.title}
                      </span>
                      <span className="block truncate text-xs text-slate-500 dark:text-slate-400">
                        {topic.subtitle}
                      </span>
                    </div>
                    <ArrowRight
                      className="h-4 w-4 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-teal-700 dark:group-hover:text-teal-400"
                      aria-hidden="true"
                    />
                  </button>
                ))}
              </div>
            </article>
          </div>
        </section>

        {/* How It Works / Trust Strip */}
        <section
          id="how-it-works"
          className="border-y border-slate-200/80 bg-white/70 py-14 dark:border-slate-800/80 dark:bg-slate-900/40"
        >
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="mb-8 max-w-2xl">
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
                Built for Verified, Policy-Safe Answers
              </h2>
              <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-400">
                Unlike generic chatbots, Brightwave Help Assistant never guesses outside the two
                approved policy PDFs.
              </p>
            </div>

            <div className="grid gap-5 md:grid-cols-3">
              {TRUST_PILLARS.map((pillar) => {
                const Icon = pillar.icon;
                return (
                  <div
                    key={pillar.step}
                    className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-50 text-teal-700 dark:bg-teal-950/60 dark:text-teal-300">
                        <Icon className="h-5 w-5" aria-hidden="true" />
                      </div>
                      <span className="font-mono text-xs font-bold text-slate-300 dark:text-slate-700">
                        {pillar.step}
                      </span>
                    </div>
                    <h3 className="mt-4 text-base font-bold text-slate-900 dark:text-white">
                      {pillar.title}
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
                      {pillar.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Escalation Directory */}
        <section id="escalations" className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
          <div className="grid gap-5 rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900 md:grid-cols-2 md:p-8">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-[11px] font-semibold text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
                Human Escalation Paths
              </span>
              <h2 className="mt-3 text-xl font-bold text-slate-900 dark:text-white">
                Need help beyond the policy handbooks?
              </h2>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                For personal HR exceptions, legal or medical concerns, or active IT security
                incidents, reach out directly to the designated Brightwave team.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-white">
                  <Mail className="h-4 w-4 text-teal-700 dark:text-teal-400" />
                  <span>HR &amp; Internal Committee</span>
                </div>
                <p className="mt-1.5 font-mono text-xs text-teal-700 dark:text-teal-300">
                  ic@brightwave.example
                </p>
                <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  Leave exceptions, grievances &amp; conduct inquiries
                </p>
              </div>

              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-900 dark:text-white">
                  <ShieldCheck className="h-4 w-4 text-teal-700 dark:text-teal-400" />
                  <span>Security Incidents</span>
                </div>
                <p className="mt-1.5 font-mono text-xs text-teal-700 dark:text-teal-300">
                  security@brightwave.example
                </p>
                <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  Report within 1 hour · #security-incidents
                </p>
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white/80 py-6 dark:border-slate-800 dark:bg-slate-950/80">
        <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-3 px-4 text-xs text-slate-500 dark:text-slate-400 sm:flex-row sm:items-center sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <BrightwaveLogo size="sm" />
            <span>
              Brightwave Technologies Pvt. Ltd. (Fictional) · Demo using fictional company documents
            </span>
          </div>
          <span>HR &amp; IC: ic@brightwave.example · Security: security@brightwave.example</span>
        </div>
      </footer>

      <ChatWidget
        isOpen={chatOpen}
        onOpenChange={setChatOpen}
        queuedPrompt={queuedPrompt}
        onConsumeQueuedPrompt={() => setQueuedPrompt(null)}
      />
    </div>
  );
}
