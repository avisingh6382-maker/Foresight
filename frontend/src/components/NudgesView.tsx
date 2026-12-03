import { useEffect, useState } from 'react';
import { BellRing, Info, RotateCcw, ShieldCheck, X } from 'lucide-react';
import { api } from '../lib/api';
import { ErrorPanel, LoadingPanel, StatCard, StatusPill, SurfaceCard } from './ui';

function formatTriggerSource(raw: string): string {
  const s = (raw || '').toLowerCase();
  if (s.includes('payment_mode')) return 'Payment Habits';
  if (s.includes('recurring')) return 'Upcoming Bills';
  if (s.includes('forecast')) return 'Spending Forecast';
  if (s.includes('unusual') || s.includes('mad')) return 'Unusual Spending';
  if (s.includes('baseline') || s.includes('category') || s.includes('clustering')) return 'Category Trends';
  return 'Spending Insights';
}

export function NudgesView({
  asOfDate,
  showModelDetails = false,
}: {
  asOfDate: string;
  showModelDetails?: boolean;
}) {
  const [data, setData] = useState<any>(null);
  const [minEvidence, setMinEvidence] = useState<'Strong' | 'Moderate' | 'Weak'>('Weak');
  const [budget, setBudget] = useState('');
  const [scopeFilter, setScopeFilter] = useState('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const bVal = Number(budget);
      const res = await api.nudges(asOfDate, minEvidence, bVal > 0 ? bVal : undefined);
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to generate nudges');
    } finally {
      setLoading(false);
    }
  };

  const handleDismiss = async (nudgeId: string) => {
    await api.dismissNudge(nudgeId);
    load();
  };

  const handleRestoreDismissed = async () => {
    await api.resetDismissedNudges();
    load();
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asOfDate, minEvidence]);

  if (loading) return <LoadingPanel label="Synthesizing unified signals into financial nudges..." />;
  if (error) return <ErrorPanel message={error} onRetry={load} />;

  const filteredNudges = (data.nudges ?? []).filter(
    (n: any) => scopeFilter === 'all' || n.scope === scopeFilter
  );

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          warm
          title="Active Smart Tips"
          value={String(data.nudge_count)}
          subtitle={showModelDetails ? 'Out-of-time recurring precision 85.7%' : 'Actionable insights for your ledger'}
          badge={`As of ${data.as_of_date}`}
          badgeTone="orange"
          icon={<BellRing className="h-4 w-4" />}
        />
        <StatCard
          title="High / Medium Priority"
          value={`${data.summary?.by_priority?.High ?? 0} High / ${data.summary?.by_priority?.Medium ?? 0} Med`}
          subtitle="Urgency + INR impact"
          badgeTone="amber"
        />
        <StatCard
          title="Strong Evidence"
          value={String(data.summary?.by_evidence_strength?.Strong ?? 0)}
          subtitle="High statistical/model support"
          badge="Verified"
          badgeTone="emerald"
          icon={<ShieldCheck className="h-4 w-4" />}
        />
        <StatCard
          title="Household Consumption"
          value={String(data.summary?.by_scope?.['Household Consumption'] ?? 0)}
          subtitle={`${data.summary?.by_scope?.['Financial Commitment / Transfer'] ?? 0} Commitment alerts`}
          badge="Scope Separated"
          badgeTone="sky"
        />
      </div>

      {/* Controls */}
      <SurfaceCard>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Minimum Evidence</label>
              <select
                value={minEvidence}
                onChange={(e) => setMinEvidence(e.target.value as any)}
                className="rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
              >
                <option value="Weak">Weak &amp; Above</option>
                <option value="Moderate">Moderate &amp; Strong</option>
                <option value="Strong">Strong Only</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Scope Filter</label>
              <select
                value={scopeFilter}
                onChange={(e) => setScopeFilter(e.target.value)}
                className="rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
              >
                <option value="all">All Scopes</option>
                <option value="Household Consumption">Household Consumption</option>
                <option value="Financial Commitment / Transfer">Financial Commitment / Transfer</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-end gap-2">
            <div>
              <label className="block text-[11px] text-zinc-400 mb-1">Monthly Budget (₹)</label>
              <input
                type="number"
                placeholder="e.g. 25000"
                value={budget}
                onChange={(e) => setBudget(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && load()}
                className="w-40 rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white fs-tabular"
              />
            </div>
            <button
              type="button"
              onClick={load}
              className="rounded-xl bg-orange-600 px-4 py-2 text-xs font-semibold text-white hover:bg-orange-500 cursor-pointer"
            >
              Re-evaluate
            </button>
            {(data.dismissed_count ?? 0) > 0 && (
              <button
                type="button"
                onClick={handleRestoreDismissed}
                className="inline-flex items-center gap-1 rounded-xl border border-white/12 bg-white/[0.04] px-3 py-2 text-xs text-zinc-300 hover:bg-white/[0.08] cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Restore ({data.dismissed_count})
              </button>
            )}
          </div>
        </div>

        {showModelDetails && (
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 text-xs text-zinc-400">
            <Info className="h-4 w-4 text-orange-400 shrink-0 mt-0.5" />
            <span>
              Priority (urgency + rupee impact) and Evidence Strength (data support + statistical reliability) are strictly separate deterministic indicators—heuristic scores are not calibrated probabilities.
            </span>
          </div>
        )}
      </SurfaceCard>

      {/* Nudge Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {filteredNudges.map((n: any) => (
          <SurfaceCard
            key={n.nudge_id}
            warm={n.priority === 'High'}
            tilt3d
            className="flex flex-col justify-between gap-4"
          >
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusPill
                    label={`${n.priority} Priority`}
                    tone={n.priority === 'High' ? 'rose' : n.priority === 'Medium' ? 'amber' : 'neutral'}
                  />
                  <StatusPill
                    label={`${n.evidence_strength} Evidence`}
                    tone={n.evidence_strength === 'Strong' ? 'emerald' : n.evidence_strength === 'Moderate' ? 'sky' : 'neutral'}
                  />
                </div>
                <div className="flex items-center gap-2">
                  {showModelDetails && (
                    <span className="text-[11px] font-mono text-zinc-500">{n.nudge_id}</span>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDismiss(n.nudge_id)}
                    title="Dismiss tip"
                    className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-[11px] text-zinc-400 hover:text-white hover:bg-white/[0.1] cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                    Dismiss
                  </button>
                </div>
              </div>

              <h3 className="mt-3 text-base font-semibold text-white">{n.title}</h3>
              <p className="mt-1.5 text-sm text-zinc-300 leading-relaxed">{n.message}</p>
            </div>

            <div className="space-y-2 border-t border-white/[0.07] pt-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 text-zinc-400">
                <span>
                  Topic:{' '}
                  {showModelDetails ? (
                    <code className="text-zinc-200">{n.trigger_source}</code>
                  ) : (
                    <span className="text-zinc-200 font-medium">{formatTriggerSource(n.trigger_source)}</span>
                  )}
                </span>
                <span>Scope: <span className="text-zinc-200">{n.scope}</span></span>
              </div>
              {showModelDetails && (
                <p className="text-[11px] text-zinc-500">
                  {n.priority_rationale} • {n.evidence_rationale}
                </p>
              )}
            </div>
          </SurfaceCard>
        ))}
      </div>
    </div>
  );
}
