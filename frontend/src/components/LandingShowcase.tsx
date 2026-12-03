import React, { useState } from 'react';
import {
  Activity,
  ArrowRight,
  BellRing,
  BrainCircuit,
  CalendarClock,
  CheckCircle2,
  Layers,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  TrendingUp,
  Upload,
} from 'lucide-react';
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, type OverviewResponse } from '../lib/api';
import { formatINR, formatPct, formatShortDate } from '../lib/format';
import { BrandMark, PillButton, SectionPill, StatusPill, SurfaceCard } from './ui';

export type WorkspaceTab =
  | 'overview'
  | 'transactions'
  | 'forecasts'
  | 'clusters'
  | 'recurring'
  | 'nudges'
  | 'planner';

interface Props {
  overview: OverviewResponse | null;
  onEnterWorkspace: (tab?: WorkspaceTab) => void;
  onOpenImport: () => void;
}

export function LandingShowcase({ overview, onEnterWorkspace, onOpenImport }: Props) {
  const [quickNote, setQuickNote] = useState('Idli medu Vada breakfast & filter coffee');
  const [quickAmount, setQuickAmount] = useState('145');
  const [quickMode, setQuickMode] = useState('Cash');
  const [quickResult, setQuickResult] = useState<any>(null);
  const [classifying, setClassifying] = useState(false);

  const runQuickClassify = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!quickNote.trim()) return;
    setClassifying(true);
    try {
      const res = await api.classify([
        {
          note: quickNote.trim(),
          amount: Math.max(1, Number(quickAmount) || 100),
          mode: quickMode,
          date: overview?.as_of_date ?? '2018-09-20',
        },
      ]);
      setQuickResult(res.predictions[0]);
    } catch {
      // handled silently
    } finally {
      setClassifying(false);
    }
  };

  const chartData = overview?.monthly_series?.slice(-12) ?? [];
  const sparkConsumption = chartData.map((d) => d.consumption_inr);
  const sparkIncome = chartData.map((d) => d.income_inr);
  const sparkCommit = chartData.map((d) => d.commitments_inr);

  const clfAcc = overview?.validation_highlights?.classifier_accuracy ?? 0.8189;
  const wkSil = overview?.validation_highlights?.weekly_cluster_silhouette ?? 0.7674;
  const nudgePrec = overview?.validation_highlights?.nudge_precision ?? 0.8571;
  const zbdF1 = overview?.validation_highlights?.zbd_protocol_a_f1 ?? 0.92;

  return (
    <div className="min-h-screen bg-transparent text-zinc-100">
      {/* Top Marketing + App Navigation */}
      <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#070709]/65 backdrop-blur-2xl shadow-[0_10px_34px_-18px_rgba(0,0,0,0.9)]">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6 lg:px-8">
          <BrandMark />

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-zinc-300">
            <a href="#features" className="transition hover:text-orange-300">Features</a>
            <a href="#classifier" className="transition hover:text-orange-300">ML Classifier</a>
            <a href="#cashflow" className="transition hover:text-orange-300">Cash-Flow &amp; What-If</a>
            <a href="#architecture" className="transition hover:text-orange-300">Validation</a>
          </nav>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onOpenImport}
              className="hidden sm:inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.05] backdrop-blur-md px-4 py-2 text-xs font-semibold text-zinc-100 transition-all hover:bg-white/[0.11] hover:border-orange-400/40 hover:-translate-y-0.5 cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5 text-orange-400" />
              Import CSV
            </button>
            <PillButton variant="primary" onClick={() => onEnterWorkspace('overview')}>
              Dashboard
            </PillButton>
          </div>
        </div>
      </header>

      {/* Atmospheric Hero + Embedded Live Dashboard Preview */}
      <section className="fs-hero-backdrop relative overflow-hidden border-b border-white/[0.08]">
        <div className="pointer-events-none absolute inset-x-0 top-0 h-[560px] bg-[radial-gradient(ellipse_65%_52%_at_50%_10%,rgba(249,115,22,0.25),transparent_72%)]" />

        <div className="relative mx-auto max-w-7xl px-4 pt-14 pb-16 sm:px-6 sm:pt-20 lg:px-8 lg:pb-24">
          <div className="mx-auto flex max-w-3xl flex-col items-center text-center">
            <SectionPill label="AI-Powered Personal Finance Intelligence" />

            <h1 className="mt-6 text-4xl font-bold tracking-tight text-white sm:text-5xl lg:text-[62px] leading-[1.06] drop-shadow-[0_12px_36px_rgba(0,0,0,0.85)]">
              Manage Money{' '}
              <em className="font-serif italic font-semibold text-orange-200 drop-shadow-[0_0_28px_rgba(249,115,22,0.38)]">
                Smarter, Faster,
              </em>{' '}
              Better
            </h1>

            <p className="mt-5 max-w-2xl text-sm sm:text-base leading-relaxed text-zinc-300">
              FORESIGHT unifies Linear-SVM expense categorisation, rolling-median forecasting,
              K-Means behavioural clustering, causal anomaly detection, zero-balance runway
              simulation, and interactive what-if planning in one audited intelligence workspace.
            </p>

            <div className="mt-8 flex flex-wrap items-center justify-center gap-3.5">
              <PillButton variant="primary" onClick={() => onEnterWorkspace('overview')}>
                Launch Live Workspace
              </PillButton>
              <PillButton variant="secondary" onClick={() => onEnterWorkspace('planner')}>
                Try What-If Planner
              </PillButton>
            </div>
          </div>

          {/* Embedded Dashboard Frame (Mirroring Reference Visual) */}
          <div className="mt-12 sm:mt-16 rounded-3xl border border-white/15 bg-[#0d0e13]/72 backdrop-blur-2xl p-3 sm:p-5 shadow-[0_40px_120px_-24px_rgba(0,0,0,0.96),0_0_95px_-30px_rgba(249,115,22,0.28),inset_0_1px_0_rgba(255,255,255,0.12)]">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Mini Sidebar Preview */}
              <div className="hidden lg:flex lg:col-span-3 flex-col justify-between rounded-2xl border border-white/[0.07] bg-[#0a0b0d] p-4">
                <div>
                  <div className="flex items-center justify-between pb-4 border-b border-white/[0.06]">
                    <BrandMark />
                    <StatusPill label="LIVE" tone="orange" />
                  </div>
                  <p className="mt-4 px-2 text-[10px] font-semibold uppercase tracking-widest text-zinc-500">
                    Intelligence Modules
                  </p>
                  <div className="mt-2 space-y-1">
                    {[
                      { label: 'Overview', tab: 'overview' as WorkspaceTab, active: true },
                      { label: 'Transactions', tab: 'transactions' as WorkspaceTab },
                      { label: 'Forecasts & Alerts', tab: 'forecasts' as WorkspaceTab },
                      { label: 'Spending Habits', tab: 'clusters' as WorkspaceTab },
                      { label: 'Recurring & SIPs', tab: 'recurring' as WorkspaceTab },
                      { label: 'Smart Tips', tab: 'nudges' as WorkspaceTab },
                      { label: 'Cash-Flow & What-If', tab: 'planner' as WorkspaceTab },
                    ].map((item) => (
                      <button
                        key={item.label}
                        type="button"
                        onClick={() => onEnterWorkspace(item.tab)}
                        className={`flex w-full items-center justify-between rounded-xl px-3 py-2 text-left text-xs font-medium transition cursor-pointer ${
                          item.active
                            ? 'bg-gradient-to-r from-orange-600/20 to-transparent text-orange-300 border border-orange-500/25'
                            : 'text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-200'
                        }`}
                      >
                        <span>{item.label}</span>
                        <ArrowRight className="h-3 w-3 opacity-60" />
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mt-6 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                  <p className="text-[11px] font-medium text-zinc-300">Verified Household Ledger</p>
                  <p className="mt-1 text-[11px] text-zinc-500 fs-tabular">
                    {overview ? `${overview.audit.rows_used_total.toLocaleString()} rows • as of ${formatShortDate(overview.as_of_date)}` : 'Loading dataset...'}
                  </p>
                </div>
              </div>

              {/* Mini Main Panel */}
              <div className="lg:col-span-9 flex flex-col gap-4 min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.07] bg-[#111216] px-4 py-3">
                  <div>
                    <p className="text-xs text-zinc-400">ForeSight Analytical Snapshot</p>
                    <p className="text-base font-semibold text-white">
                      Scope-Separated Cash Flow &amp; Predictive Runway
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusPill
                      label={overview ? `As of ${overview.as_of_date}` : 'Syncing'}
                      tone="orange"
                    />
                    <button
                      type="button"
                      onClick={() => onEnterWorkspace('overview')}
                      className="rounded-full bg-white/10 px-3 py-1 text-xs font-medium text-white hover:bg-orange-600 transition cursor-pointer"
                    >
                      Explore Full View
                    </button>
                  </div>
                </div>

                {/* 4 KPI Strip */}
                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
                  {[
                    {
                      label: 'Household Consumption',
                      val: formatINR(overview?.scope_totals?.household_consumption_inr, true),
                      sub: `${overview?.audit?.rows_used_consumption ?? 0} verified tx`,
                      sp: sparkConsumption,
                    },
                    {
                      label: 'Total Income Tracked',
                      val: formatINR(overview?.scope_totals?.income_inr, true),
                      sub: `${overview?.audit?.rows_used_income ?? 0} salary/inflows`,
                      sp: sparkIncome,
                    },
                    {
                      label: 'Financial Commitments',
                      val: formatINR(overview?.scope_totals?.financial_commitments_inr, true),
                      sub: 'SIP / PPF / Transfers',
                      sp: sparkCommit,
                    },
                    {
                      label: 'Next-Week Forecast',
                      val: formatINR(overview?.forecasts?.weekly?.forecast_next_week_inr),
                      sub: '7-Week Rolling Median',
                      sp: sparkConsumption,
                    },
                  ].map((kpi) => (
                    <div
                      key={kpi.label}
                      className="rounded-xl border border-white/[0.1] bg-white/[0.035] backdrop-blur-md p-3.5 min-w-0 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_12px_28px_-16px_rgba(0,0,0,0.85)] transition-all duration-200 hover:-translate-y-0.5 hover:border-orange-500/35 hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.14),0_18px_32px_-16px_rgba(234,88,12,0.28)]"
                    >
                      <p className="text-[11px] font-medium text-zinc-400 truncate">{kpi.label}</p>
                      <p className="mt-1.5 text-lg font-bold text-white fs-tabular truncate">{kpi.val}</p>
                      <div className="mt-2 flex items-end justify-between gap-2">
                        <span className="text-[11px] text-zinc-500 truncate">{kpi.sub}</span>
                        {kpi.sp.length > 0 && (
                          <div className="flex h-4 items-end gap-0.5">
                            {kpi.sp.slice(-6).map((v, idx) => (
                              <span
                                key={idx}
                                style={{ height: `${Math.max(20, Math.round((v / Math.max(...kpi.sp, 1)) * 100))}%` }}
                                className={`w-1 rounded-full ${idx === 5 ? 'bg-orange-500' : 'bg-white/20'}`}
                              />
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Area Chart + Right Intelligence Card */}
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
                  <div className="xl:col-span-8 rounded-2xl border border-white/[0.07] bg-[#111216] p-4 min-w-0">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                      <div>
                        <p className="text-xs font-semibold text-white">Consumption vs. Income Trajectory</p>
                        <p className="text-[11px] text-zinc-500">Trailing 12 months (INR)</p>
                      </div>
                      <StatusPill label="Chronological Leak-Free" tone="emerald" />
                    </div>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={chartData}>
                          <defs>
                            <linearGradient id="heroOrange" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#f97316" stopOpacity={0.38} />
                              <stop offset="95%" stopColor="#f97316" stopOpacity={0} />
                            </linearGradient>
                            <linearGradient id="heroSlate" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#a1a1aa" stopOpacity={0.2} />
                              <stop offset="95%" stopColor="#a1a1aa" stopOpacity={0} />
                            </linearGradient>
                          </defs>
                          <XAxis dataKey="month" stroke="#52525b" fontSize={10} tickLine={false} axisLine={false} />
                          <YAxis
                            stroke="#52525b"
                            fontSize={10}
                            tickLine={false}
                            axisLine={false}
                            tickFormatter={(v) => `₹${Math.round(v / 1000)}k`}
                          />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#111215',
                              borderColor: 'rgba(255,255,255,0.12)',
                              borderRadius: '12px',
                              fontSize: '12px',
                            }}
                            formatter={(val: any) => formatINR(Number(val))}
                          />
                          <Area type="monotone" dataKey="income_inr" name="Income" stroke="#a1a1aa" strokeWidth={1.6} fill="url(#heroSlate)" />
                          <Area type="monotone" dataKey="consumption_inr" name="Consumption" stroke="#f97316" strokeWidth={2.2} fill="url(#heroOrange)" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="xl:col-span-4 fs-surface-warm rounded-2xl p-4 flex flex-col justify-between min-w-0">
                    <div>
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-orange-300">
                          30-Day Runway Preview
                        </span>
                        <StatusPill
                          label={overview?.zbd_preview?.risk_level ?? 'Low'}
                          tone={overview?.zbd_preview?.risk_level === 'Low' ? 'emerald' : 'amber'}
                        />
                      </div>
                      <p className="mt-3 text-2xl font-bold text-white fs-tabular">
                        {overview?.zbd_preview?.days_of_runway ?? 30} Days Safe
                      </p>
                      <p className="mt-1 text-xs text-zinc-300/90 leading-relaxed">
                        {overview?.zbd_preview?.status_message ?? 'Deterministic daily cash-flow engine active.'}
                      </p>
                    </div>
                    <div className="mt-4 pt-3 border-t border-white/10 flex items-center justify-between text-xs">
                      <span className="text-zinc-400">Active Nudges</span>
                      <button
                        type="button"
                        onClick={() => onEnterWorkspace('nudges')}
                        className="font-semibold text-orange-300 hover:text-orange-200 cursor-pointer"
                      >
                        {overview?.nudges_summary?.total ?? 11} Insights →
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Core Technology Strip */}
          <div className="mt-10 flex flex-wrap items-center justify-center gap-x-8 gap-y-3 text-xs font-medium tracking-wide text-zinc-500">
            <span>SCIKIT-LEARN 1.9</span>
            <span>•</span>
            <span>LINEAR SVM + TF-IDF</span>
            <span>•</span>
            <span>K-MEANS CLUSTERING</span>
            <span>•</span>
            <span>ROLLING MEDIAN &amp; MAD</span>
            <span>•</span>
            <span>FASTAPI + REACT</span>
          </div>
        </div>
      </section>

      {/* Section 2: 6 ML & Intelligence Modules (Bento Grid) */}
      <section id="features" className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div>
            <SectionPill label="End-to-End Intelligence" />
            <h2 className="mt-4 text-3xl sm:text-4xl font-semibold tracking-tight text-white">
              Manage Your{' '}
              <em className="font-serif italic font-normal text-orange-200">Finances Smarter</em>
            </h2>
          </div>
          <p className="max-w-md text-sm text-zinc-400 leading-relaxed">
            Built directly on FORESIGHT&apos;s validated notebooks and Python backend engines—every
            card opens a live interactive module backed by trained models.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {[
            {
              title: 'Expense Classification',
              desc: 'LinearSVC with word + character TF-IDF across 22 categories, mode & calendar features, plus human feedback loop.',
              metric: `${formatPct(clfAcc)} Accuracy`,
              icon: <BrainCircuit className="h-5 w-5" />,
              tab: 'transactions' as WorkspaceTab,
              warm: false,
            },
            {
              title: 'Spending Forecasting',
              desc: 'Chronologically validated 7-week rolling median & Naive monthly baseline with full AI discovery leaderboard.',
              metric: `Weekly MAE ${formatINR(overview?.validation_highlights?.weekly_median_7_mae ?? 2557.57)}`,
              icon: <TrendingUp className="h-5 w-5" />,
              tab: 'forecasts' as WorkspaceTab,
              warm: true,
            },
            {
              title: 'Behavioural Clustering',
              desc: 'Monthly intensity K-Means (A1) & weekly category-share K-Means (A2) with centroid-derived profiles.',
              metric: `Silhouette ${wkSil.toFixed(2)}`,
              icon: <Layers className="h-5 w-5" />,
              tab: 'clusters' as WorkspaceTab,
              warm: false,
            },
            {
              title: 'Recurring & Subscriptions',
              desc: 'Jaccard merchant grouping, circular calendar alignment, and 2-cycle obligation guard separating active vs stopped.',
              metric: `${overview?.recurring_summary?.active_count ?? 12} Active Schedules`,
              icon: <CalendarClock className="h-5 w-5" />,
              tab: 'recurring' as WorkspaceTab,
              warm: false,
            },
            {
              title: 'Intelligent Nudge Engine',
              desc: 'Deterministic 5-category alert engine combining MAD anomalies, MTD pace, and recurring dues with evidence scores.',
              metric: `${formatPct(nudgePrec)} Alert Precision`,
              icon: <BellRing className="h-5 w-5" />,
              tab: 'nudges' as WorkspaceTab,
              warm: false,
            },
            {
              title: 'Zero-Balance & What-If',
              desc: 'Daily B_d simulation, shock-bill testing, anti-double-counting category cuts, and binary-search goal solver.',
              metric: `Protocol-A F1 ${zbdF1.toFixed(2)}`,
              icon: <SlidersHorizontal className="h-5 w-5" />,
              tab: 'planner' as WorkspaceTab,
              warm: true,
            },
          ].map((card) => (
            <SurfaceCard
              key={card.title}
              warm={card.warm}
              tilt3d
              className="group flex flex-col justify-between gap-6"
            >
              <div>
                <div className="flex items-center justify-between gap-3">
                  <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-white/15 bg-white/[0.06] text-orange-400 shadow-[inset_0_1px_0_rgba(255,255,255,0.12)] transition-transform duration-200 group-hover:scale-110 group-hover:border-orange-500/40">
                    {card.icon}
                  </div>
                  <StatusPill label={card.metric} tone={card.warm ? 'orange' : 'neutral'} />
                </div>
                <h3 className="mt-5 text-lg font-semibold text-white">{card.title}</h3>
                <p className="mt-2 text-sm text-zinc-300 leading-relaxed">{card.desc}</p>
              </div>
              <button
                type="button"
                onClick={() => onEnterWorkspace(card.tab)}
                className="inline-flex items-center gap-2 text-xs font-semibold text-zinc-200 group-hover:text-orange-300 transition cursor-pointer"
              >
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-orange-500/18 text-orange-300 transition-transform duration-200 group-hover:translate-x-1">
                  <ArrowRight className="h-3.5 w-3.5" />
                </span>
                <span>Open Module</span>
              </button>
            </SurfaceCard>
          ))}
        </div>
      </section>

      {/* Section 3: Split Feature Showcase + Live Interactive Classifier */}
      <section id="classifier" className="border-t border-white/[0.06] bg-[#0a0b0d]/60">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            <div className="lg:col-span-6">
              <SectionPill label="Live ML Inference" />
              <h2 className="mt-4 text-3xl sm:text-4xl font-semibold tracking-tight text-white">
                Built for Clarity{' '}
                <em className="font-serif italic font-normal text-orange-200">and Precision</em>
              </h2>
              <p className="mt-3 text-sm text-zinc-400 leading-relaxed">
                Test FORESIGHT&apos;s trained <code className="text-orange-300">LinearSVC</code>{' '}
                pipeline live. It combines word n-grams, character n-grams, payment mode, amount, and
                calendar signals to classify noisy transaction descriptions.
              </p>

              <div className="mt-7 space-y-4 border-t border-white/[0.07] pt-6">
                {[
                  {
                    icon: <CheckCircle2 className="h-4 w-4 text-orange-400" />,
                    title: 'Strict Scope Separation',
                    text: 'Household Consumption is never mixed with SIPs, PPF, or Transfer-Out commitments.',
                  },
                  {
                    icon: <ShieldAlert className="h-4 w-4 text-orange-400" />,
                    title: 'Leak-Free Chronological Integrity',
                    text: 'Every forecast, MAD anomaly, and recurring obligation slices strictly <= as_of_date.',
                  },
                  {
                    icon: <Activity className="h-4 w-4 text-orange-400" />,
                    title: 'Human-in-the-Loop Feedback',
                    text: 'Correct any predicted category inside the workspace to log training feedback.',
                  },
                ].map((item) => (
                  <div key={item.title} className="flex items-start gap-3">
                    <div className="mt-0.5 shrink-0">{item.icon}</div>
                    <div>
                      <p className="text-sm font-semibold text-white">{item.title}</p>
                      <p className="text-xs text-zinc-400 mt-0.5">{item.text}</p>
                    </div>
                  </div>
                ))}
              </div>

              <div className="mt-8">
                <PillButton variant="primary" onClick={() => onEnterWorkspace('transactions')}>
                  Explore Full Classifier
                </PillButton>
              </div>
            </div>

            {/* Right Interactive Card */}
            <div className="lg:col-span-6">
              <SurfaceCard warm tilt3d className="p-6 sm:p-7">
                <div className="flex items-center justify-between gap-2 pb-4 border-b border-white/10">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-wider text-orange-300">
                      Live Expense Classifier
                    </p>
                    <p className="text-xs text-zinc-400 mt-0.5">
                      Real-time inference via saved LinearSVC artifact
                    </p>
                  </div>
                  <Sparkles className="h-4 w-4 text-orange-400" />
                </div>

                <form onSubmit={runQuickClassify} className="mt-5 space-y-4">
                  <div>
                    <label className="block text-xs font-medium text-zinc-300 mb-1.5">
                      Transaction Note / Description
                    </label>
                    <input
                      value={quickNote}
                      onChange={(e) => setQuickNote(e.target.value)}
                      placeholder="e.g. Metro card recharge, Swiggy dinner, Netflix..."
                      className="w-full rounded-xl border border-white/12 bg-black/40 px-3.5 py-2.5 text-sm text-white placeholder:text-zinc-500 focus:border-orange-500 focus:outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs font-medium text-zinc-300 mb-1.5">Amount (INR)</label>
                      <input
                        type="number"
                        min="1"
                        value={quickAmount}
                        onChange={(e) => setQuickAmount(e.target.value)}
                        className="w-full rounded-xl border border-white/12 bg-black/40 px-3.5 py-2.5 text-sm text-white fs-tabular focus:border-orange-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-zinc-300 mb-1.5">Payment Mode</label>
                      <select
                        value={quickMode}
                        onChange={(e) => setQuickMode(e.target.value)}
                        className="w-full rounded-xl border border-white/12 bg-[#14110f] px-3.5 py-2.5 text-sm text-white focus:border-orange-500 focus:outline-none"
                      >
                        <option value="Cash">Cash</option>
                        <option value="Saving Bank account 1">Saving Bank account 1</option>
                        <option value="Credit Card">Credit Card</option>
                        <option value="Debit Card">Debit Card</option>
                      </select>
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={classifying}
                    className="w-full rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 py-2.5 text-sm font-semibold text-white shadow-[0_8px_24px_-6px_rgba(234,88,12,0.6)] hover:brightness-110 transition cursor-pointer disabled:opacity-50"
                  >
                    {classifying ? 'Running LinearSVC Inference...' : 'Predict Expense Category'}
                  </button>
                </form>

                {quickResult && (
                  <div className="mt-5 rounded-xl border border-white/10 bg-black/45 p-4">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs text-zinc-400">Predicted Category</span>
                      <StatusPill label={quickResult.predicted_category} tone="orange" />
                    </div>
                    <div className="mt-3 space-y-2">
                      {quickResult.top_candidates.slice(0, 3).map((c: any) => (
                        <div key={c.category} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-zinc-300">{c.category}</span>
                            <span className="text-zinc-400 fs-tabular">
                              margin {c.decision_margin.toFixed(2)} ({c.relative_score_pct}%)
                            </span>
                          </div>
                          <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-orange-500 to-amber-400"
                              style={{ width: `${Math.min(100, Math.max(6, c.relative_score_pct))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </SurfaceCard>
            </div>
          </div>
        </div>
      </section>

      {/* Section 4: Cash-Flow & Report Validation Showcase */}
      <section id="cashflow" className="border-t border-white/[0.06]">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            {/* Left Upcoming Recurring Card */}
            <div className="lg:col-span-6 order-2 lg:order-1">
              <SurfaceCard className="p-6">
                <div className="flex items-center justify-between border-b border-white/[0.07] pb-3.5">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                      Detected Active Schedule
                    </p>
                    <p className="text-sm font-semibold text-white mt-0.5">
                      Upcoming Recurring Obligations
                    </p>
                  </div>
                  <StatusPill
                    label={`${overview?.recurring_summary?.active_count ?? 12} Active`}
                    tone="orange"
                  />
                </div>
                <div className="mt-4 space-y-2.5">
                  {(overview?.recurring_summary?.upcoming ?? []).slice(0, 5).map((r: any) => (
                    <div
                      key={r.Merchant_Key}
                      className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2.5"
                    >
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-white truncate">{r.Merchant_Name}</p>
                        <p className="text-[11px] text-zinc-400 truncate">
                          {r.Detected_Frequency} • Next {r.Expected_Next_Date} • {r.Evidence_Label} ({r.Evidence_Score})
                        </p>
                      </div>
                      <span className="text-sm font-semibold text-orange-300 fs-tabular shrink-0">
                        {formatINR(r.Expected_Next_Amount)}
                      </span>
                    </div>
                  ))}
                </div>
              </SurfaceCard>
            </div>

            <div className="lg:col-span-6 order-1 lg:order-2">
              <SectionPill label="Forward-Looking Cash Flow" />
              <h2 className="mt-4 text-3xl sm:text-4xl font-semibold tracking-tight text-white">
                Take Control of Your{' '}
                <em className="font-serif italic font-normal text-orange-200">Financial Future</em>
              </h2>
              <p className="mt-3 text-sm text-zinc-400 leading-relaxed">
                Move beyond retrospective expense logs. Simulate your daily balance trajectory,
                avoid double-counting recurring bills, and solve the exact weekly spending cut needed
                to stay above your safety buffer.
              </p>

              <div className="mt-8 grid grid-cols-3 gap-4 border-t border-white/[0.08] pt-6">
                <div>
                  <p className="text-2xl sm:text-3xl font-bold text-white fs-tabular">
                    {overview?.audit?.rows_used_total?.toLocaleString() ?? '2,452'}
                  </p>
                  <p className="mt-1 text-xs text-zinc-400">Verified Transactions</p>
                </div>
                <div>
                  <p className="text-2xl sm:text-3xl font-bold text-white fs-tabular">10</p>
                  <p className="mt-1 text-xs text-zinc-400">Validated Engines</p>
                </div>
                <div>
                  <p className="text-2xl sm:text-3xl font-bold text-orange-400 fs-tabular">0</p>
                  <p className="mt-1 text-xs text-zinc-400">Future Leakage Rows</p>
                </div>
              </div>

              <div className="mt-8">
                <PillButton variant="accent" onClick={() => onEnterWorkspace('planner')}>
                  Run Zero-Balance Simulator
                </PillButton>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 5: System Tiers / Architecture Overview (3-column matching screenshot) */}
      <section id="architecture" className="border-t border-white/[0.06] bg-[#0a0b0d]/80">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
          <div className="mx-auto max-w-2xl text-center">
            <SectionPill label="System Architecture" />
            <h2 className="mt-4 text-3xl sm:text-4xl font-semibold tracking-tight text-white">
              Three Integrated Layers of{' '}
              <em className="font-serif italic font-normal text-orange-200">Financial Intelligence</em>
            </h2>
            <p className="mt-3 text-sm text-zinc-400">
              Directly aligned with the GLA University B.Tech Capstone architecture and enhanced with
              production cash-flow simulation modules.
            </p>
          </div>

          <div className="mt-12 grid grid-cols-1 lg:grid-cols-3 gap-6">
            <SurfaceCard tilt3d className="flex flex-col justify-between gap-6">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Layer 01</p>
                <h3 className="mt-2 text-2xl font-bold text-white">Core ML Models</h3>
                <p className="mt-2 text-xs text-zinc-300">
                  Trained scikit-learn pipelines and chronological baselines from Notebooks 01–07.
                </p>
                <ul className="mt-6 space-y-2.5 text-sm text-zinc-200">
                  <li>• LinearSVC Word+Char TF-IDF (81.9% acc)</li>
                  <li>• 7-Week Rolling Median Forecaster</li>
                  <li>• Monthly &amp; Weekly K-Means Clusters</li>
                  <li>• Causal Rolling MAD &amp; Log-MAD</li>
                </ul>
              </div>
              <PillButton variant="secondary" onClick={() => onEnterWorkspace('forecasts')}>
                Inspect Models
              </PillButton>
            </SurfaceCard>

            <SurfaceCard warm tilt3d className="relative flex flex-col justify-between gap-6 lg:-translate-y-2">
              <div>
                <div className="flex items-center justify-between">
                  <p className="text-xs font-semibold uppercase tracking-wider text-orange-300">Layer 02</p>
                  <StatusPill label="Core Engine" tone="orange" />
                </div>
                <h3 className="mt-2 text-2xl font-bold text-white">Cash-Flow &amp; Nudges</h3>
                <p className="mt-2 text-xs text-zinc-200">
                  Deterministic daily runway simulation, recurring billing intelligence, and prioritized alerts.
                </p>
                <ul className="mt-6 space-y-2.5 text-sm text-zinc-100">
                  <li>• Zero-Balance Day Predictor (F1 0.92)</li>
                  <li>• Active vs Historical Recurring Detector</li>
                  <li>• 5-Category Nudge Engine (85.7% prec)</li>
                  <li>• Strict dayfirst=True CSV Validation</li>
                </ul>
              </div>
              <PillButton variant="accent" onClick={() => onEnterWorkspace('nudges')}>
                Launch Engine
              </PillButton>
            </SurfaceCard>

            <SurfaceCard tilt3d className="flex flex-col justify-between gap-6">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Layer 03</p>
                <h3 className="mt-2 text-2xl font-bold text-white">Decision &amp; What-If</h3>
                <p className="mt-2 text-xs text-zinc-300">
                  Interactive scenario modeling and binary-search goal solving built on FastAPI + React.
                </p>
                <ul className="mt-6 space-y-2.5 text-sm text-zinc-200">
                  <li>• Anti-Double-Counting Category Cuts</li>
                  <li>• Multi-Scenario Ranked Leaderboard</li>
                  <li>• Minimum Weekly Cut Goal Solver</li>
                  <li>• Custom CSV Import &amp; Feedback Loop</li>
                </ul>
              </div>
              <PillButton variant="secondary" onClick={() => onEnterWorkspace('planner')}>
                Open Planner
              </PillButton>
            </SurfaceCard>
          </div>
        </div>
      </section>

      <footer className="border-t border-white/[0.06] py-8 px-4 sm:px-6 lg:px-8">
        <div className="mx-auto flex max-w-7xl flex-col sm:flex-row items-center justify-between gap-4 text-xs text-zinc-500">
          <BrandMark />
          <p>FORESIGHT — AI-Powered Personal Finance Intelligence System • Built with FastAPI, scikit-learn &amp; React</p>
        </div>
      </footer>
    </div>
  );
}
