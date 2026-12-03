import { useState } from 'react';
import {
  ArrowRight,
  BellRing,
  CalendarClock,
  CreditCard,
  Layers,
  ShieldCheck,
  TrendingUp,
  Wallet,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { OverviewResponse } from '../lib/api';
import { formatINR, formatPct, formatShortDate } from '../lib/format';
import type { WorkspaceTab } from './LandingShowcase';
import { StatusPill, StatCard, SurfaceCard } from './ui';

export function WorkspaceOverview({
  overview,
  onNavigate,
  showModelDetails = false,
}: {
  overview: OverviewResponse;
  onNavigate: (tab: WorkspaceTab) => void;
  showModelDetails?: boolean;
}) {
  const [windowMonths, setWindowMonths] = useState<6 | 12 | 18>(18);
  const series = overview.monthly_series.slice(-windowMonths);
  const modes = Object.entries(overview.payment_modes.by_mode).slice(0, 5);

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Household Consumption"
          value={formatINR(overview.scope_totals.household_consumption_inr)}
          subtitle={`${overview.audit.rows_used_consumption.toLocaleString()} tx • median ${formatINR(overview.historical_baselines.monthly_median_inr)}/mo`}
          badge="Scope Isolated"
          badgeTone="orange"
          icon={<Wallet className="h-4 w-4" />}
          sparkline={series.map((d) => d.consumption_inr)}
        />
        <StatCard
          title="Total Income Tracked"
          value={formatINR(overview.scope_totals.income_inr)}
          subtitle={`${overview.audit.rows_used_income} inflows`}
          badge="Salary & Credits"
          badgeTone="emerald"
          icon={<TrendingUp className="h-4 w-4" />}
          sparkline={series.map((d) => d.income_inr)}
        />
        <StatCard
          title="Financial Commitments"
          value={formatINR(overview.scope_totals.financial_commitments_inr)}
          subtitle={`${overview.audit.rows_used_commitments} SIP / PPF / transfers`}
          badge={formatPct(overview.scope_totals.commitment_to_total_outflow_ratio) + ' outflow'}
          badgeTone="sky"
          icon={<CreditCard className="h-4 w-4" />}
          sparkline={series.map((d) => d.commitments_inr)}
        />
        <StatCard
          warm
          title="7-Week Median"
          value={formatINR(overview.forecasts.weekly.forecast_next_week_inr)}
          subtitle={`Estimated next week's living spend • 30d Runway: ${overview.zbd_preview.days_of_runway}d (${overview.zbd_preview.risk_level})`}
          badge={showModelDetails ? 'Rolling Median' : 'Weekly Forecast'}
          badgeTone="orange"
          icon={<ShieldCheck className="h-4 w-4" />}
          sparkline={series.map((d) => d.consumption_inr / 4.3)}
        />
      </div>

      {/* Main Chart + Payment Mode / Cluster Side Panel */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <SurfaceCard className="xl:col-span-8 min-w-0">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-5">
            <div>
              <h2 className="text-lg font-semibold text-white">Monthly Cash-Flow &amp; Consumption Trend</h2>
              <p className="text-xs text-zinc-400">
                Scope-separated Household Consumption vs. Income and Financial Commitments (as of{' '}
                {formatShortDate(overview.as_of_date)})
              </p>
            </div>
            <div className="inline-flex rounded-xl border border-white/10 bg-black/40 p-1 self-start">
              {([6, 12, 18] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setWindowMonths(m)}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold transition cursor-pointer ${
                    windowMonths === m ? 'bg-orange-600 text-white' : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  {m}M
                </button>
              ))}
            </div>
          </div>

          <div className="h-72 sm:h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={series}>
                <defs>
                  <linearGradient id="ovCons" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f97316" stopOpacity={0.38} />
                    <stop offset="95%" stopColor="#f97316" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="ovInc" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.22} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                <XAxis dataKey="month" stroke="#71717a" fontSize={11} tickLine={false} axisLine={false} />
                <YAxis
                  stroke="#71717a"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(v) => `₹${Math.round(v / 1000)}k`}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#111216',
                    borderColor: 'rgba(255,255,255,0.12)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                  formatter={(val: any) => formatINR(Number(val))}
                />
                <Area type="monotone" dataKey="income_inr" name="Income" stroke="#10b981" strokeWidth={1.8} fill="url(#ovInc)" />
                <Area type="monotone" dataKey="consumption_inr" name="Household Consumption" stroke="#f97316" strokeWidth={2.4} fill="url(#ovCons)" />
                <Area type="monotone" dataKey="commitments_inr" name="Financial Commitments" stroke="#38bdf8" strokeWidth={1.6} fillOpacity={0} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </SurfaceCard>

        {/* Right Side Intelligence Stack */}
        <div className="xl:col-span-4 flex flex-col gap-5 min-w-0">
          <SurfaceCard warm tilt3d>
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-orange-300">
                Behavioural Profile
              </span>
              <Layers className="h-4 w-4 text-orange-400" />
            </div>
            <p className="mt-2.5 text-lg font-bold text-white">
              {overview.clustering.monthly?.cluster_label ?? 'Modest-Intensity Month'}
            </p>
            <p className="mt-1 text-xs text-zinc-300">
              Latest completed month ({overview.clustering.monthly?.evaluated_month}):{' '}
              <span className="font-semibold text-white fs-tabular">
                {formatINR(overview.clustering.monthly?.observed_features?.total_spending_inr)}
              </span>{' '}
              across {overview.clustering.monthly?.observed_features?.tx_count} transactions.
            </p>
            <div className="mt-3 pt-3 border-t border-white/10 flex items-center justify-between text-xs">
              <span className="text-zinc-300 truncate">
                Weekly: {overview.clustering.weekly?.latest_completed_week?.cluster_label ?? 'Routine Mix'}
              </span>
              <button
                type="button"
                onClick={() => onNavigate('clusters')}
                className="font-semibold text-orange-300 hover:text-orange-200 shrink-0 cursor-pointer"
              >
                Spending Habits →
              </button>
            </div>
          </SurfaceCard>

          <SurfaceCard className="flex-1">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-white">Payment Mode Mix</h3>
              <StatusPill
                label={`${formatPct(overview.payment_modes.digital_share_inr)} Digital`}
                tone="emerald"
              />
            </div>
            <div className="space-y-3">
              {modes.map(([mode, stats]) => (
                <div key={mode} className="space-y-1">
                  <div className="flex items-center justify-between text-xs gap-2">
                    <span className="text-zinc-200 truncate">{mode}</span>
                    <span className="text-zinc-400 fs-tabular shrink-0">
                      {formatINR(stats.total_inr, true)} ({formatPct(stats.share_inr)})
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-white/[0.06] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-orange-500 to-amber-400"
                      style={{ width: `${Math.max(4, stats.share_inr * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </SurfaceCard>
        </div>
      </div>

      {/* Category Distribution + Nudges + Recurring */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SurfaceCard className="lg:col-span-5 min-w-0">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-semibold text-white">Top Consumption Categories</h3>
              <p className="text-xs text-zinc-400">Share of Household Consumption spend</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('transactions')}
              className="text-xs font-semibold text-orange-400 hover:text-orange-300 cursor-pointer"
            >
              View Ledger →
            </button>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.top_categories.slice(0, 7)} layout="vertical" margin={{ left: 10, right: 14 }}>
                <XAxis type="number" hide />
                <YAxis
                  type="category"
                  dataKey="category"
                  width={105}
                  stroke="#a1a1aa"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#111216',
                    borderColor: 'rgba(255,255,255,0.12)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                  formatter={(v: any) => formatINR(Number(v))}
                />
                <Bar dataKey="total_inr" name="Total Spend" radius={[0, 6, 6, 0]}>
                  {overview.top_categories.slice(0, 7).map((_, idx) => (
                    <Cell key={idx} fill={idx === 0 ? '#f97316' : idx === 1 ? '#fb923c' : '#3f3f46'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SurfaceCard>

        <SurfaceCard className="lg:col-span-4 min-w-0 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <BellRing className="h-4 w-4 text-orange-400" />
                <h3 className="text-base font-semibold text-white">Priority Nudges</h3>
              </div>
              <StatusPill label={`${overview.nudges_summary.total} Active`} tone="orange" />
            </div>
            <div className="space-y-2.5">
              {overview.nudges_summary.top_nudges.slice(0, 4).map((n) => (
                <div
                  key={n.nudge_id}
                  className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <StatusPill
                      label={n.priority}
                      tone={n.priority === 'High' ? 'rose' : n.priority === 'Medium' ? 'amber' : 'neutral'}
                    />
                    <span className="text-[11px] text-zinc-500">{n.evidence_strength} Evidence</span>
                  </div>
                  <p className="mt-1.5 text-xs font-medium text-white line-clamp-2">{n.title}</p>
                </div>
              ))}
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('nudges')}
            className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-orange-400 hover:text-orange-300 cursor-pointer"
          >
            Open Smart Tips <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </SurfaceCard>

        <SurfaceCard className="lg:col-span-3 min-w-0 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <CalendarClock className="h-4 w-4 text-orange-400" />
                <h3 className="text-base font-semibold text-white">Upcoming Bills</h3>
              </div>
            </div>
            <p className="text-xs text-zinc-400 mb-3">
              Active monthly equivalent:{' '}
              <span className="font-semibold text-white fs-tabular">
                {formatINR(overview.recurring_summary.total_active_monthly_equivalent_inr)}
              </span>
            </p>
            <div className="space-y-2">
              {overview.recurring_summary.upcoming.slice(0, 4).map((r: any) => (
                <div key={r.Merchant_Key} className="flex items-center justify-between gap-2 text-xs py-1.5 border-b border-white/[0.05] last:border-0">
                  <div className="min-w-0">
                    <p className="text-zinc-200 font-medium truncate">{r.Merchant_Name}</p>
                    <p className="text-[11px] text-zinc-500">{r.Expected_Next_Date}</p>
                  </div>
                  <span className="font-semibold text-orange-300 fs-tabular shrink-0">
                    {formatINR(r.Expected_Next_Amount)}
                  </span>
                </div>
              ))}
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('recurring')}
            className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-orange-400 hover:text-orange-300 cursor-pointer"
          >
            All Recurring &amp; SIPs <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </SurfaceCard>
      </div>

      {/* Recent Transactions Table */}
      <SurfaceCard className="min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-base font-semibold text-white">Recent Verified Transactions</h3>
            <p className="text-xs text-zinc-400">Parsed with dayfirst=True (zero DD/MM date inversions)</p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('transactions')}
            className="text-xs font-semibold text-orange-400 hover:text-orange-300 cursor-pointer"
          >
            Search &amp; Classify All →
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-zinc-400">
                <th className="py-2.5 pr-4 font-medium">Date</th>
                <th className="py-2.5 pr-4 font-medium">Category</th>
                <th className="py-2.5 pr-4 font-medium">Note / Description</th>
                <th className="py-2.5 pr-4 font-medium">Mode</th>
                <th className="py-2.5 pr-4 font-medium">Scope</th>
                <th className="py-2.5 text-right font-medium">Amount</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {overview.recent_transactions.map((tx) => (
                <tr key={tx.tx_id} className="hover:bg-white/[0.02]">
                  <td className="py-2.5 pr-4 text-zinc-400 fs-tabular whitespace-nowrap">{tx.date}</td>
                  <td className="py-2.5 pr-4 text-white font-medium whitespace-nowrap">{tx.category}</td>
                  <td className="py-2.5 pr-4 text-zinc-300 max-w-xs truncate">{tx.note}</td>
                  <td className="py-2.5 pr-4 text-zinc-400 whitespace-nowrap">{tx.mode}</td>
                  <td className="py-2.5 pr-4 whitespace-nowrap">
                    <StatusPill
                      label={tx.scope === 'Household Consumption' ? 'Consumption' : tx.scope === 'Income' ? 'Income' : 'Commitment'}
                      tone={tx.scope === 'Income' ? 'emerald' : tx.scope === 'Household Consumption' ? 'orange' : 'sky'}
                    />
                  </td>
                  <td className="py-2.5 text-right font-semibold text-white fs-tabular whitespace-nowrap">
                    {formatINR(tx.amount_inr)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SurfaceCard>
    </div>
  );
}
