import { useEffect, useState } from 'react';
import {
  AlertOctagon,
  CheckCircle2,
  Info,
  Plus,
  ShieldCheck,
  SlidersHorizontal,
  Target,
  TrendingUp,
  X,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import { formatINR } from '../lib/format';
import { ErrorPanel, LoadingPanel, StatCard, StatusPill, SurfaceCard } from './ui';

interface CategoryCutItem {
  category: string;
  pct: number;
}

export function CashflowPlannerView({
  asOfDate,
  showModelDetails = false,
}: {
  asOfDate: string;
  showModelDetails?: boolean;
}) {
  // Simulation inputs
  const [balance, setBalance] = useState(5000);
  const [horizon, setHorizon] = useState(45);
  const [buffer, setBuffer] = useState(5000);
  const [includeCommits, setIncludeCommits] = useState(true);
  const [allocMethod, setAllocMethod] = useState('uniform');

  // What-If levers
  const [overallCutPct, setOverallCutPct] = useState(0);
  const [categoryCuts, setCategoryCuts] = useState<CategoryCutItem[]>([
    { category: 'Household', pct: -25 },
  ]);
  const [useCatCuts, setUseCatCuts] = useState(true);
  const [pausedMerchants, setPausedMerchants] = useState<string[]>([]);
  const [incomeAdjMode, setIncomeAdjMode] = useState<'pct' | 'amount'>('pct');
  const [incomeAdjValue, setIncomeAdjValue] = useState(0);
  const [balanceTopup, setBalanceTopup] = useState(0);
  const [shockAmount, setShockAmount] = useState(0);

  // Goal solver target
  const [targetMode, setTargetMode] = useState<'zero' | 'buffer' | 'custom'>('zero');
  const [targetMinBal, setTargetMinBal] = useState(0);

  // Results
  const [baselines, setBaselines] = useState<any>(null);
  const [zbd, setZbd] = useState<any>(null);
  const [whatIf, setWhatIf] = useState<any>(null);
  const [goalSol, setGoalSol] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  const effectiveTargetMin =
    targetMode === 'zero' ? 0 : targetMode === 'buffer' ? buffer : Math.max(0, targetMinBal);

  const runSimulation = async (overrideTargetMin?: number) => {
    setRunning(true);
    setError('');
    const resolvedTarget =
      overrideTargetMin !== undefined ? overrideTargetMin : effectiveTargetMin;
    try {
      const shockEvents =
        shockAmount > 0
          ? [
              {
                date: zbd?.forecast_start_date ?? asOfDate,
                amount: shockAmount,
                name: 'Simulated Shock Expense',
              },
            ]
          : undefined;

      const catAdjustments: Record<string, number> = {};
      if (useCatCuts) {
        categoryCuts.forEach((item) => {
          if (item.category && item.pct !== 0) {
            catAdjustments[item.category] = item.pct;
          }
        });
      }

      const [zbdRes, wiRes, gsRes] = await Promise.all([
        api.zeroBalance({
          current_balance: balance,
          as_of_date: asOfDate,
          horizon_days: horizon,
          allocation_method: allocMethod,
          include_financial_commitments: includeCommits,
          low_balance_buffer: buffer,
        }),
        api.whatIf({
          scenario_name: 'My Custom Plan',
          current_balance: balance,
          as_of_date: asOfDate,
          horizon_days: horizon,
          include_financial_commitments: includeCommits,
          low_balance_buffer: buffer,
          overall_weekly_pct_adjustment: overallCutPct !== 0 ? -Math.abs(overallCutPct) : null,
          category_pct_adjustments:
            Object.keys(catAdjustments).length > 0 ? catAdjustments : null,
          paused_recurring_merchants:
            pausedMerchants.length > 0 ? pausedMerchants : null,
          income_pct_adjustment:
            incomeAdjMode === 'pct' && incomeAdjValue !== 0 ? incomeAdjValue : null,
          income_amount_adjustment:
            incomeAdjMode === 'amount' && incomeAdjValue !== 0 ? incomeAdjValue : null,
          balance_delta_inr: balanceTopup,
          extra_bill_events: shockEvents,
        }),
        api.goalSolve({
          current_balance: balance,
          target_min_balance_inr: resolvedTarget,
          as_of_date: asOfDate,
          horizon_days: horizon,
          include_financial_commitments: includeCommits,
          low_balance_buffer: buffer,
        }),
      ]);

      setZbd(zbdRes);
      setWhatIf(wiRes);
      setGoalSol(gsRes);
    } catch (e: any) {
      setError(e.message || 'Simulation failed');
    } finally {
      setRunning(false);
      setLoading(false);
    }
  };

  useEffect(() => {
    setLoading(true);
    api
      .plannerBaselines(asOfDate)
      .then((b) => {
        setBaselines(b);
        const topCat = Object.keys(b?.category_baselines?.category_weekly_inr ?? {})[0];
        if (topCat) {
          setCategoryCuts([{ category: topCat, pct: -25 }]);
        }
      })
      .catch(() => {})
      .finally(() => {
        runSimulation();
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asOfDate]);

  if (loading && !zbd) {
    return <LoadingPanel label="Running daily cash-flow trajectory & What-If solver..." />;
  }
  if (error && !zbd) return <ErrorPanel message={error} onRetry={() => runSimulation()} />;

  const customScenario = whatIf?.scenarios?.['My Custom Plan'];
  const chartData = (zbd?.daily_trajectory ?? []).map((d: any, idx: number) => ({
    date: d.date,
    baseline_inr: d.closing_balance_inr,
    modified_inr:
      customScenario?.daily_comparison_trajectory?.[idx]?.modified_closing_balance_inr ?? null,
  }));

  const riskTone =
    zbd?.risk_level === 'Low'
      ? 'emerald'
      : zbd?.risk_level === 'Moderate'
        ? 'amber'
        : 'rose';

  const catOptions = Object.keys(baselines?.category_baselines?.category_weekly_inr ?? {});
  const activeRecurringList: Array<{ merchant_name: string; amount_inr: number; frequency: string }> =
    baselines?.active_recurring ?? [];
  const doubleCountPrevented =
    customScenario?.modifications_applied?.weekly_budget_resolution
      ?.double_counting_prevented_weekly_inr ?? 0;

  const minDayRecord = (zbd?.daily_trajectory ?? []).find(
    (d: any) => d.date === zbd?.min_projected_balance_date
  );
  const dipEvents: any[] = zbd?.depletion_drivers?.trigger_day_events ?? minDayRecord?.events ?? [];

  const handleTogglePauseMerchant = (name: string) => {
    setPausedMerchants((prev) =>
      prev.includes(name) ? prev.filter((m) => m !== name) : [...prev, name]
    );
  };

  const handleTargetModeChange = (mode: 'zero' | 'buffer' | 'custom') => {
    setTargetMode(mode);
    const nextTarget = mode === 'zero' ? 0 : mode === 'buffer' ? buffer : Math.max(0, targetMinBal);
    if (mode !== 'custom') setTargetMinBal(nextTarget);
    runSimulation(nextTarget);
  };

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          warm={zbd?.risk_level === 'Critical' || zbd?.risk_level === 'High'}
          title="Zero-Balance Status"
          value={zbd?.zero_balance_day ?? 'Safe Horizon'}
          subtitle={zbd?.zero_balance_projected ? `Depletes in ${zbd.days_until_zero} days` : `${zbd?.days_of_runway ?? horizon} days runway`}
          badge={`Risk: ${zbd?.risk_level}`}
          badgeTone={riskTone}
          icon={zbd?.zero_balance_projected ? <AlertOctagon className="h-4 w-4" /> : <ShieldCheck className="h-4 w-4" />}
        />
        <StatCard
          title="Minimum Projected Balance"
          value={formatINR(zbd?.min_projected_balance_inr)}
          subtitle={`Occurs on ${zbd?.min_projected_balance_date ?? '—'}`}
          badge={`Buffer ${formatINR(buffer)}`}
          badgeTone={(zbd?.min_projected_balance_inr ?? 0) < buffer ? 'amber' : 'emerald'}
        />
        <StatCard
          title="Custom Plan Ending Balance"
          value={formatINR(customScenario?.modified_summary?.ending_balance_inr ?? zbd?.ending_balance_inr)}
          subtitle={`Delta vs Baseline: ${formatINR(customScenario?.comparison?.ending_balance_delta_inr ?? 0)}`}
          badge={customScenario?.comparison?.risk_transition ?? 'Baseline'}
          badgeTone="orange"
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <StatCard
          warm
          title="Goal Solver Minimum Cut"
          value={
            goalSol?.already_meets_target
              ? '₹0 / wk'
              : goalSol?.feasible_via_variable_spend_only
                ? `${formatINR(goalSol.required_weekly_cut_inr)} / wk`
                : 'Shortfall'
          }
          subtitle={
            goalSol?.already_meets_target
              ? `Already >= ${formatINR(effectiveTargetMin)}`
              : goalSol?.feasible_via_variable_spend_only
                ? `${goalSol.required_weekly_cut_pct}% cut to keep >= ${formatINR(effectiveTargetMin)}`
                : `Remaining shortfall ${formatINR(goalSol?.remaining_shortfall_at_zero_spend_inr)}`
          }
          badge={showModelDetails ? 'Binary Search' : 'Goal Solver'}
          badgeTone={goalSol?.feasible_via_variable_spend_only ? 'emerald' : 'rose'}
          icon={<Target className="h-4 w-4" />}
        />
      </div>

      {/* Depletion / Lowest-Balance-Day Driver Callout */}
      {zbd && (
        <SurfaceCard className="py-3.5 px-4 sm:px-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
            <div className="flex items-start gap-2.5 min-w-0">
              <Info className="h-4 w-4 text-orange-400 shrink-0 mt-0.5" />
              <div className="space-y-1 min-w-0">
                <p className="text-zinc-200 font-medium">
                  {zbd.status_message}
                </p>
                {zbd.depletion_drivers && zbd.depletion_drivers.trigger_date ? (
                  <p className="text-zinc-400 fs-tabular">
                    Primary depletion driver on <span className="text-zinc-200">{zbd.depletion_drivers.trigger_date}</span>:{' '}
                    <span className="text-orange-300 font-medium">
                      {String(zbd.depletion_drivers.primary_trigger_day_component || '').replaceAll('_', ' ')}
                    </span>{' '}
                    (day outflow {formatINR(zbd.depletion_drivers.trigger_day_outflow_inr)}).
                  </p>
                ) : (
                  <p className="text-zinc-400 fs-tabular">
                    Lowest projected balance is{' '}
                    <span className="text-zinc-200 font-medium">{formatINR(zbd.min_projected_balance_inr)}</span>{' '}
                    on <span className="text-zinc-200">{zbd.min_projected_balance_date}</span>
                    {minDayRecord ? ` (day outflow ${formatINR(minDayRecord.total_outflow_inr)}, income ${formatINR(minDayRecord.income_inflow_inr)})` : ''}.
                  </p>
                )}
              </div>
            </div>

            {dipEvents.length > 0 && (
              <div className="flex flex-wrap gap-1.5 shrink-0">
                {dipEvents.slice(0, 3).map((ev: any, i: number) => (
                  <StatusPill
                    key={i}
                    label={`${ev.name ?? ev.category ?? 'Event'}: ${formatINR(ev.amount_inr ?? ev.amount)}`}
                    tone={ev.scope === 'Income' ? 'emerald' : 'amber'}
                  />
                ))}
              </div>
            )}
          </div>
        </SurfaceCard>
      )}

      {/* Controls + Trajectory Chart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Simulator & What-If Control Panel */}
        <SurfaceCard className="xl:col-span-4 space-y-4 min-w-0">
          <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-orange-400" />
              <h2 className="text-base font-semibold text-white">Cash-Flow &amp; What-If Levers</h2>
            </div>
            {running && <StatusPill label="Computing..." tone="orange" />}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Starting Balance (INR)</label>
              <input
                type="number"
                value={balance}
                onChange={(e) => setBalance(Number(e.target.value) || 0)}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white fs-tabular"
              />
            </div>
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Horizon (Days)</label>
              <select
                value={horizon}
                onChange={(e) => setHorizon(Number(e.target.value))}
                className="w-full rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
              >
                {[14, 30, 45, 60, 90].map((h) => (
                  <option key={h} value={h}>{h} Days</option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Safety Buffer (INR)</label>
              <input
                type="number"
                min="0"
                value={buffer}
                onChange={(e) => setBuffer(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white fs-tabular"
              />
            </div>
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Daily Allocation</label>
              <select
                value={allocMethod}
                onChange={(e) => setAllocMethod(e.target.value)}
                className="w-full rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
              >
                <option value="uniform">Uniform (Lowest MAE)</option>
                <option value="shrunk_dow_50_50">Shrunk DOW 50/50</option>
                <option value="capped_dow">Capped DOW</option>
              </select>
            </div>
          </div>

          <label className="flex items-center justify-between rounded-xl border border-white/[0.08] bg-white/[0.02] px-3 py-2.5 text-xs text-zinc-200 cursor-pointer">
            <span>Include Recurring Commitments (SIP/PPF)</span>
            <input
              type="checkbox"
              checked={includeCommits}
              onChange={(e) => setIncludeCommits(e.target.checked)}
              className="accent-orange-500 h-4 w-4"
            />
          </label>

          <div className="pt-2 border-t border-white/[0.07] space-y-3">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-orange-300">
              What-If Adjustments (Anti-Double-Counting)
            </p>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-zinc-300">Overall Variable Cut</span>
                <span className="text-orange-300 font-semibold fs-tabular">-{overallCutPct}%</span>
              </div>
              <input
                type="range"
                min="0"
                max="60"
                step="5"
                value={overallCutPct}
                onChange={(e) => setOverallCutPct(Number(e.target.value))}
                className="w-full accent-orange-500"
              />
            </div>

            <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-xs text-zinc-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useCatCuts}
                    onChange={(e) => setUseCatCuts(e.target.checked)}
                    className="accent-orange-500"
                  />
                  <span>Category Adjustments</span>
                </label>
                {useCatCuts && catOptions.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      const nextCat = catOptions.find((c) => !categoryCuts.some((x) => x.category === c)) ?? catOptions[0];
                      setCategoryCuts((prev) => [...prev, { category: nextCat, pct: -15 }]);
                    }}
                    className="inline-flex items-center gap-1 text-[11px] font-semibold text-orange-400 hover:text-orange-300 cursor-pointer"
                  >
                    <Plus className="h-3 w-3" /> Add
                  </button>
                )}
              </div>
              {useCatCuts && (
                <div className="space-y-2">
                  {categoryCuts.map((item, idx) => (
                    <div key={idx} className="flex items-center gap-2">
                      <select
                        value={item.category}
                        onChange={(e) =>
                          setCategoryCuts((prev) =>
                            prev.map((row, i) => (i === idx ? { ...row, category: e.target.value } : row))
                          )
                        }
                        className="flex-1 min-w-0 rounded-lg border border-white/12 bg-[#121316] px-2.5 py-1.5 text-xs text-white"
                      >
                        {catOptions.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                      <select
                        value={item.pct}
                        onChange={(e) =>
                          setCategoryCuts((prev) =>
                            prev.map((row, i) => (i === idx ? { ...row, pct: Number(e.target.value) } : row))
                          )
                        }
                        className="w-20 rounded-lg border border-white/12 bg-[#121316] px-2 py-1.5 text-xs text-white"
                      >
                        {[-50, -35, -25, -15, 15, 30].map((v) => (
                          <option key={v} value={v}>{v > 0 ? `+${v}%` : `${v}%`}</option>
                        ))}
                      </select>
                      {categoryCuts.length > 1 && (
                        <button
                          type="button"
                          onClick={() => setCategoryCuts((prev) => prev.filter((_, i) => i !== idx))}
                          className="rounded-lg p-1 text-zinc-400 hover:text-white hover:bg-white/10 cursor-pointer"
                          aria-label="Remove category adjustment"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {activeRecurringList.length > 0 && (
              <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 space-y-2">
                <span className="block text-xs text-zinc-200">Pause Recurring Bills in Plan</span>
                <div className="flex flex-wrap gap-1.5">
                  {activeRecurringList.slice(0, 8).map((m) => {
                    const paused = pausedMerchants.includes(m.merchant_name);
                    return (
                      <button
                        key={m.merchant_name}
                        type="button"
                        onClick={() => handleTogglePauseMerchant(m.merchant_name)}
                        className={`rounded-full border px-2.5 py-1 text-[11px] transition cursor-pointer ${
                          paused
                            ? 'border-orange-500/40 bg-orange-500/20 text-orange-200'
                            : 'border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        {paused ? 'Paused: ' : ''}{m.merchant_name}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">Income Adjust Mode</label>
                <select
                  value={incomeAdjMode}
                  onChange={(e) => setIncomeAdjMode(e.target.value as 'pct' | 'amount')}
                  className="w-full rounded-lg border border-white/12 bg-[#121316] px-2 py-1.5 text-xs text-white"
                >
                  <option value="pct">Income % Change</option>
                  <option value="amount">Income ₹ Delta</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">
                  {incomeAdjMode === 'pct' ? 'Income Adjust (%)' : 'Income Delta (₹)'}
                </label>
                <input
                  type="number"
                  step={incomeAdjMode === 'pct' ? 5 : 1000}
                  value={incomeAdjValue}
                  onChange={(e) => setIncomeAdjValue(Number(e.target.value) || 0)}
                  className="w-full rounded-lg border border-white/12 bg-black/40 px-2 py-1.5 text-xs text-white fs-tabular"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">Starting Top-Up (₹)</label>
                <input
                  type="number"
                  step="500"
                  value={balanceTopup}
                  onChange={(e) => setBalanceTopup(Number(e.target.value) || 0)}
                  className="w-full rounded-lg border border-white/12 bg-black/40 px-2 py-1.5 text-xs text-white fs-tabular"
                />
              </div>
              <div>
                <label className="block text-[10px] text-zinc-400 mb-1">One-Off Shock Bill (₹)</label>
                <input
                  type="number"
                  min="0"
                  step="500"
                  value={shockAmount}
                  onChange={(e) => setShockAmount(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-white/12 bg-black/40 px-2 py-1.5 text-xs text-white fs-tabular"
                />
              </div>
            </div>

            {doubleCountPrevented > 0 && (
              <div className="rounded-xl border border-emerald-500/25 bg-emerald-950/15 px-3 py-2 text-[11px] text-emerald-300 fs-tabular">
                Anti-double-counting prevented {formatINR(doubleCountPrevented)}/wk overlap between category and overall cuts.
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => runSimulation()}
            disabled={running}
            className="w-full rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 py-2.5 text-sm font-semibold text-white shadow-[0_8px_24px_-6px_rgba(234,88,12,0.55)] hover:brightness-110 cursor-pointer disabled:opacity-50"
          >
            {running ? 'Simulating Cash Flow...' : 'Run Simulation & Goal Solver'}
          </button>
        </SurfaceCard>

        {/* Daily Trajectory Overlay Chart */}
        <SurfaceCard className="xl:col-span-8 min-w-0 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Projected Daily Cash-Flow Trajectory (Baseline vs. Custom Plan)
                </h3>
                <p className="text-xs text-zinc-400">
                  {zbd?.status_message}
                </p>
              </div>
              <StatusPill label={`${horizon}-Day Horizon`} tone="orange" />
            </div>

            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData}>
                  <defs>
                    <linearGradient id="zbdBase" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#71717a" stopOpacity={0.22} />
                      <stop offset="95%" stopColor="#71717a" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="zbdMod" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#f97316" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#f97316" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                  <XAxis dataKey="date" stroke="#71717a" fontSize={10} tickLine={false} axisLine={false} />
                  <YAxis
                    stroke="#71717a"
                    fontSize={11}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(v) => `₹${Math.round(v / 1000)}k`}
                  />
                  <ReferenceLine y={0} stroke="#f43f5e" strokeDasharray="4 4" />
                  {buffer > 0 && <ReferenceLine y={buffer} stroke="#f59e0b" strokeDasharray="3 3" />}
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#111216',
                      borderColor: 'rgba(255,255,255,0.12)',
                      borderRadius: '12px',
                      fontSize: '12px',
                    }}
                    formatter={(v: any) => formatINR(Number(v))}
                  />
                  <Area type="monotone" dataKey="baseline_inr" name="Baseline Balance" stroke="#a1a1aa" strokeWidth={1.8} fill="url(#zbdBase)" />
                  <Area type="monotone" dataKey="modified_inr" name="Custom Plan Balance" stroke="#f97316" strokeWidth={2.4} fill="url(#zbdMod)" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {goalSol && (
            <div className="mt-4 rounded-xl border border-orange-500/25 bg-orange-950/15 p-3.5 space-y-3 text-xs text-zinc-200">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-2.5">
                <span className="font-semibold text-orange-300">Goal-Solver Target Minimum Balance:</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => handleTargetModeChange('zero')}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold cursor-pointer ${
                      targetMode === 'zero' ? 'bg-orange-600 text-white' : 'bg-white/5 text-zinc-300 hover:bg-white/10'
                    }`}
                  >
                    ₹0
                  </button>
                  <button
                    type="button"
                    onClick={() => handleTargetModeChange('buffer')}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold cursor-pointer ${
                      targetMode === 'buffer' ? 'bg-orange-600 text-white' : 'bg-white/5 text-zinc-300 hover:bg-white/10'
                    }`}
                  >
                    {formatINR(buffer)} Buffer
                  </button>
                  <button
                    type="button"
                    onClick={() => handleTargetModeChange('custom')}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold cursor-pointer ${
                      targetMode === 'custom' ? 'bg-orange-600 text-white' : 'bg-white/5 text-zinc-300 hover:bg-white/10'
                    }`}
                  >
                    Custom ₹
                  </button>
                  {targetMode === 'custom' && (
                    <div className="flex items-center gap-1">
                      <input
                        type="number"
                        min="0"
                        step="500"
                        value={targetMinBal}
                        onChange={(e) => setTargetMinBal(Math.max(0, Number(e.target.value) || 0))}
                        className="w-24 rounded-lg border border-white/15 bg-black/40 px-2 py-1 text-[11px] text-white fs-tabular"
                      />
                      <button
                        type="button"
                        onClick={() => runSimulation(Math.max(0, targetMinBal))}
                        className="rounded-lg bg-white/15 px-2 py-1 text-[11px] font-semibold text-white hover:bg-white/25 cursor-pointer"
                      >
                        Solve
                      </button>
                    </div>
                  )}
                </div>
              </div>
              <div className="flex items-start gap-2.5">
                <CheckCircle2 className="h-4 w-4 text-orange-400 shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold text-orange-300">Goal Solver Recommendation: </span>
                  <span>{goalSol.recommendation}</span>
                </div>
              </div>
            </div>
          )}
        </SurfaceCard>
      </div>

      {/* What-If Scenario Comparison Leaderboard */}
      <SurfaceCard className="min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-base font-semibold text-white">What-If Scenario Comparison Leaderboard</h3>
            <p className="text-xs text-zinc-400">
              Deterministically ranked by zero-balance avoidance, risk severity, minimum balance, and ending balance
            </p>
          </div>
          <StatusPill label="Zero Double-Counting Verified" tone="emerald" />
        </div>

        <div className="w-full overflow-x-auto pb-1">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-zinc-400">
                <th className="py-2.5 pr-4 font-medium">Rank</th>
                <th className="py-2.5 pr-4 font-medium">Scenario</th>
                <th className="py-2.5 pr-4 font-medium">Outcome</th>
                <th className="py-2.5 pr-4 font-medium">Risk Transition</th>
                <th className="py-2.5 pr-4 font-medium">Modified ZBD</th>
                <th className="py-2.5 pr-4 text-right font-medium">Min Balance</th>
                <th className="py-2.5 pr-4 text-right font-medium">Ending Balance</th>
                <th className="py-2.5 text-right font-medium">Net Savings Impact</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {(whatIf?.leaderboard ?? []).map((row: any) => (
                <tr key={row.scenario_name} className={row.rank === 1 ? 'bg-orange-500/[0.06]' : ''}>
                  <td className="py-3 pr-4 font-bold text-orange-400 fs-tabular">#{row.rank}</td>
                  <td className="py-3 pr-4 font-semibold text-white whitespace-nowrap">{row.scenario_name}</td>
                  <td className="py-3 pr-4 whitespace-nowrap">
                    <StatusPill
                      label={row.zero_balance_outcome.replaceAll('_', ' ')}
                      tone={row.zero_balance_outcome.includes('eliminated') || row.zero_balance_outcome.includes('safe') ? 'emerald' : 'amber'}
                    />
                  </td>
                  <td className="py-3 pr-4 text-zinc-300 whitespace-nowrap">{row.risk_transition}</td>
                  <td className="py-3 pr-4 text-zinc-300 fs-tabular whitespace-nowrap">{row.modified_zbd}</td>
                  <td className="py-3 pr-4 text-right text-zinc-200 fs-tabular whitespace-nowrap">{formatINR(row.min_bal_inr)}</td>
                  <td className="py-3 pr-4 text-right font-semibold text-white fs-tabular whitespace-nowrap">
                    {formatINR(row.end_bal_inr)}
                    <span className="ml-1.5 text-[11px] text-emerald-400">
                      ({row.end_bal_delta_inr >= 0 ? '+' : ''}{formatINR(row.end_bal_delta_inr)})
                    </span>
                  </td>
                  <td className="py-3 text-right text-orange-300 font-medium fs-tabular whitespace-nowrap">
                    {formatINR(row.net_savings_impact_inr)}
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
