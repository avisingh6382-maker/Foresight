import { useEffect, useState } from 'react';
import { CalendarClock, CheckCircle2, PauseCircle } from 'lucide-react';
import { api } from '../lib/api';
import { formatINR, formatPct } from '../lib/format';
import { ErrorPanel, LoadingPanel, StatCard, StatusPill, SurfaceCard } from './ui';

export function RecurringView({
  asOfDate,
  showModelDetails = false,
  onScheduleChanged,
}: {
  asOfDate: string;
  showModelDetails?: boolean;
  onScheduleChanged?: () => void;
}) {
  const [data, setData] = useState<any>(null);
  const [statusFilter, setStatusFilter] = useState<'all' | 'active' | 'historical' | 'recurring'>('active');
  const [loading, setLoading] = useState(true);
  const [togglingKey, setTogglingKey] = useState<string | null>(null);
  const [error, setError] = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.recurring(asOfDate, statusFilter);
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load recurring schedules');
    } finally {
      setLoading(false);
    }
  };

  const handleToggleCanceled = async (merchantKey: string) => {
    setTogglingKey(merchantKey);
    try {
      await api.toggleCanceledMerchant(merchantKey);
      await load();
      onScheduleChanged?.();
    } finally {
      setTogglingKey(null);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asOfDate, statusFilter]);

  if (loading) return <LoadingPanel label="Running cadence & calendar alignment detector..." />;
  if (error) return <ErrorPanel message={error} onRetry={load} />;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          warm
          title="Household Bills (Monthly Eq.)"
          value={formatINR(data.counts.active_consumption_monthly_inr)}
          subtitle="Active household consumption bills"
          badge="Household Consumption"
          badgeTone="orange"
          icon={<CalendarClock className="h-4 w-4" />}
        />
        <StatCard
          title="SIPs & Investments (Monthly Eq.)"
          value={formatINR(data.counts.active_commitments_monthly_inr)}
          subtitle="Active financial commitments"
          badge="Financial Commitments"
          badgeTone="sky"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <StatCard
          title="Active Schedules"
          value={String(data.counts.active)}
          subtitle={`Combined ${formatINR(data.counts.active_monthly_equivalent_inr)}/mo`}
          badge={showModelDetails ? 'Strong / Moderate' : 'Active'}
          badgeTone="emerald"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <StatCard
          title="Historical / Stopped"
          value={String(data.counts.historical)}
          subtitle={
            data.counts.canceled_count > 0
              ? `${data.counts.canceled_count} marked canceled in session`
              : 'Past fixed-tenure or ended'
          }
          badge={showModelDetails ? '2-Cycle Guard' : 'Separated'}
          badgeTone="neutral"
          icon={<PauseCircle className="h-4 w-4" />}
        />
      </div>

      <SurfaceCard>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-5">
          <div>
            <h2 className="text-lg font-semibold text-white">Recurring Payments, Subscriptions &amp; SIPs</h2>
            <p className="text-xs text-zinc-400">
              {showModelDetails
                ? 'Scored by cadence fit (30), circular calendar regularity (20), amount CV (25), cycle support (15), and context (10)'
                : 'Auto-detected recurring bills and SIP commitments separated by spending scope'}
            </p>
          </div>
          <div className="inline-flex flex-wrap rounded-xl border border-white/10 bg-black/40 p-1">
            {[
              { id: 'active', label: 'Active' },
              { id: 'historical', label: 'Historical' },
              { id: 'recurring', label: 'All Recurring' },
              { id: 'all', label: 'All Entities' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setStatusFilter(tab.id as any)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                  statusFilter === tab.id ? 'bg-orange-600 text-white' : 'text-zinc-400 hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-zinc-400">
                <th className="py-2.5 pr-4 font-medium">Merchant / Obligation</th>
                <th className="py-2.5 pr-4 font-medium">Scope</th>
                <th className="py-2.5 pr-4 font-medium">Frequency</th>
                <th className="py-2.5 pr-4 font-medium">Status</th>
                <th className="py-2.5 pr-4 font-medium">Next Due</th>
                {showModelDetails && <th className="py-2.5 pr-4 font-medium">Evidence</th>}
                <th className="py-2.5 pr-4 text-right font-medium">Next Amount</th>
                <th className="py-2.5 pr-4 text-right font-medium">Monthly Eq.</th>
                <th className="py-2.5 text-right font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {data.items.map((r: any) => (
                <tr key={r.merchant_key} className="hover:bg-white/[0.02]">
                  <td className="py-3 pr-4">
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="font-semibold text-white">{r.merchant_name}</p>
                      <StatusPill
                        label={r.schedule_source ?? 'Estimated'}
                        tone={r.schedule_source === 'Confirmed' ? 'emerald' : 'neutral'}
                      />
                    </div>
                    <p className="text-[11px] text-zinc-500 max-w-sm truncate">{r.explanation}</p>
                  </td>
                  <td className="py-3 pr-4 whitespace-nowrap">
                    <StatusPill
                      label={r.scope === 'Household Consumption' ? 'Household Bill' : 'SIP / Commitment'}
                      tone={r.scope === 'Household Consumption' ? 'orange' : 'sky'}
                    />
                  </td>
                  <td className="py-3 pr-4 text-zinc-300 whitespace-nowrap">
                    {r.frequency} ({r.unique_date_count}x)
                  </td>
                  <td className="py-3 pr-4 whitespace-nowrap">
                    <StatusPill
                      label={r.status}
                      tone={
                        r.is_canceled
                          ? 'rose'
                          : r.status === 'Active'
                            ? 'emerald'
                            : r.status.includes('Stopped')
                              ? 'amber'
                              : 'neutral'
                      }
                    />
                  </td>
                  <td className="py-3 pr-4 text-zinc-300 fs-tabular whitespace-nowrap">
                    {r.expected_next_date ?? '—'}
                    {r.days_until_next !== null && r.status === 'Active' && (
                      <span className="ml-1.5 text-[11px] text-zinc-500">({r.days_until_next}d)</span>
                    )}
                  </td>
                  {showModelDetails && (
                    <td className="py-3 pr-4 whitespace-nowrap">
                      <span className="text-zinc-200 font-medium fs-tabular">{r.evidence_score}/100</span>
                      <span className="ml-1.5 text-zinc-500">({formatPct(r.cadence_fit_ratio)} fit)</span>
                    </td>
                  )}
                  <td className="py-3 pr-4 text-right font-semibold text-white fs-tabular whitespace-nowrap">
                    {formatINR(r.expected_next_amount_inr)}
                  </td>
                  <td className="py-3 pr-4 text-right text-orange-300 font-medium fs-tabular whitespace-nowrap">
                    {formatINR(r.monthly_equivalent_inr)}
                  </td>
                  <td className="py-3 text-right whitespace-nowrap">
                    {(r.status === 'Active' || r.is_canceled) ? (
                      <button
                        type="button"
                        disabled={togglingKey === r.merchant_key}
                        onClick={() => handleToggleCanceled(r.merchant_key)}
                        className="rounded-lg border border-white/15 bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-white/[0.1] disabled:opacity-40 cursor-pointer"
                      >
                        {r.is_canceled ? 'Restore Active' : 'Mark Canceled / Stopped'}
                      </button>
                    ) : (
                      <span className="text-[11px] text-zinc-600">—</span>
                    )}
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
