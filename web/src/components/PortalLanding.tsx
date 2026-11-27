"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  BookOpenCheck,
  Building2,
  FileCheck2,
  LockKeyhole,
  Moon,
  ShieldCheck,
  Sun,
  Users,
} from "lucide-react";
import { ChatWidget } from "@/components/ChatWidget";

const HR_TOPICS = [
  {
    title: "Leave & Time Off",
    prompt: "How many days of annual leave and sick leave do employees receive?",
  },
  {
    title: "Hybrid & Remote Work",
    prompt: "What is Brightwave's hybrid work and remote work eligibility policy?",
  },
  {
    title: "Internal Complaints & Conduct",
    prompt: "How can an employee contact HR or the Internal Committee for workplace grievances?",
  },
];

const IT_TOPICS = [
  {
    title: "Passwords & MFA",
    prompt: "What are Brightwave's password complexity and MFA requirements?",
  },
  {
    title: "VPN & Endpoint Security",
    prompt: "When is VPN required and what are the laptop encryption rules?",
  },
  {
    title: "Incident Reporting",
    prompt: "How quickly must employees report a suspected phishing or security incident?",
  },
];

export function PortalLanding() {
  const [darkMode, setDarkMode] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [queuedPrompt, setQueuedPrompt] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [darkMode]);

  function askQuestion(prompt: string) {
    setQueuedPrompt(prompt);
    setChatOpen(true);
  }

  return (
    <div className="flex min-h-screen flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-[#F7F6F2]/90 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#090D16]/90">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-700 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950">
              <Building2 className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <span className="block text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                Brightwave Technologies
              </span>
              <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                Employee Help Portal
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden rounded-full border border-amber-300/80 bg-amber-50 px-3 py-1 text-xs font-medium text-amber-900 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-200 sm:inline-flex">
              Demo using fictional company documents
            </span>
            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-xl border border-slate-200 bg-white p-2 text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="portal-grid-bg flex-1">
        {/* Hero */}
        <section className="mx-auto max-w-6xl px-4 pb-12 pt-14 sm:px-6 sm:pt-20">
          <div className="max-w-3xl">
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-800 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300">
              <BookOpenCheck className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Grounded exclusively in 2 internal policy handbooks</span>
            </div>

            <h1 className="text-4xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-5xl">
              Answers from Brightwave policy handbooks, cited down to the page.
            </h1>

            <p className="mt-4 max-w-2xl text-base leading-relaxed text-slate-600 dark:text-slate-300 sm:text-lg">
              Need quick clarity on leave balances, hybrid work, password standards, or incident
              escalation? Launch the assistant to get verified answers with expandable document
              excerpts.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => setChatOpen(true)}
                className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-5 py-3 text-sm font-semibold text-white shadow-md shadow-teal-900/15 transition hover:bg-teal-800 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-offset-2 dark:bg-teal-500 dark:text-slate-950 dark:hover:bg-teal-400"
              >
                <span>Open Help Assistant</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
              <span className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs font-medium text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
                <FileCheck2 className="h-4 w-4 text-teal-700 dark:text-teal-400" aria-hidden="true" />
                Demo using fictional company documents
              </span>
            </div>
          </div>
        </section>

        {/* Policy Domain Cards */}
        <section className="mx-auto max-w-6xl px-4 pb-20 sm:px-6">
          <div className="grid gap-6 md:grid-cols-2">
            {/* HR Help Card */}
            <article className="flex flex-col justify-between rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm transition hover:border-teal-300 dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-teal-700">
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-teal-50 text-teal-700 dark:bg-teal-950/60 dark:text-teal-300">
                    <Users className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    Brightwave_HR_Policy_Handbook.pdf
                  </span>
                </div>
                <h2 className="mt-4 text-xl font-bold text-slate-900 dark:text-white">
                  HR Help
                </h2>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                  Leave policies, remote work schedules, employee benefits, code of conduct, and
                  Internal Committee escalation paths.
                </p>

                <div className="mt-5 space-y-2">
                  {HR_TOPICS.map((topic) => (
                    <button
                      key={topic.title}
                      type="button"
                      onClick={() => askQuestion(topic.prompt)}
                      className="flex w-full items-center justify-between rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-left text-sm font-medium text-slate-700 transition hover:border-teal-500 hover:bg-teal-50/60 dark:border-slate-800 dark:bg-slate-800/60 dark:text-slate-200 dark:hover:border-teal-500"
                    >
                      <span>{topic.title}</span>
                      <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
                    </button>
                  ))}
                </div>
              </div>
            </article>

            {/* IT & Security Help Card */}
            <article className="flex flex-col justify-between rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm transition hover:border-teal-300 dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-teal-700">
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-slate-100 text-slate-800 dark:bg-slate-800 dark:text-teal-300">
                    <LockKeyhole className="h-5 w-5" aria-hidden="true" />
                  </div>
                  <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    Brightwave_IT_Security_Policy.pdf
                  </span>
                </div>
                <h2 className="mt-4 text-xl font-bold text-slate-900 dark:text-white">
                  IT &amp; Security Help
                </h2>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                  Authentication, MFA, VPN usage, device encryption, acceptable use, and security
                  incident reporting timelines.
                </p>

                <div className="mt-5 space-y-2">
                  {IT_TOPICS.map((topic) => (
                    <button
                      key={topic.title}
                      type="button"
                      onClick={() => askQuestion(topic.prompt)}
                      className="flex w-full items-center justify-between rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-left text-sm font-medium text-slate-700 transition hover:border-teal-500 hover:bg-teal-50/60 dark:border-slate-800 dark:bg-slate-800/60 dark:text-slate-200 dark:hover:border-teal-500"
                    >
                      <span>{topic.title}</span>
                      <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
                    </button>
                  ))}
                </div>
              </div>
            </article>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white/80 py-6 dark:border-slate-800 dark:bg-slate-950/80">
        <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-3 px-4 text-xs text-slate-500 dark:text-slate-400 sm:flex-row sm:items-center sm:px-6">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-teal-700 dark:text-teal-400" aria-hidden="true" />
            <span>
              Brightwave Technologies Pvt. Ltd. (Fictional) · Demo using fictional company documents
            </span>
          </div>
          <span>Escalations: HR Desk or ic@brightwave.example</span>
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
