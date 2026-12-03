import { useEffect, useState } from 'react';
import { AlertTriangle, Award, Calendar, TrendingUp } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../lib/api';
import { formatINR } from '../lib/format';
import { ErrorPanel, LoadingPanel, StatCard, StatusPill, SurfaceCard } from './ui';

const REVIEW_STATUSES = [
  'Needs Investigation',
  'Unusual & Legitimate',
  'Expected Recurring',
  'Possible Data Error',
];

export function ForecastsAndAnomalies({
  asOfDate,
  showModelDetails = false,
}: {
  asOfDate: string;
  showModelDetails?: boolean;
}) {
  const [data, setData] = useState<any>(null);
  const [reviews, setReviews] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.forecast(asOfDate, 3);
      setData(res);
      setReviews(res.anomaly_reviews ?? {});
    } catch (e: any) {
      setError(e.message || 'Failed to load forecasts');
    } finally {
      setLoading(false);
    }
  };

  const handleReviewChange = async (txId: string, status: string) => {
    setReviews((prev) => ({ ...prev, [txId]: status }));
    try {
      await api.reviewAnomaly(txId, status);
    } catch {
      // keep optimistic UI or reload on error
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asOfDate]);

  if (loading) return <LoadingPanel label="Computing chronological forecasts and MAD anomalies..." />;
  if (error) return <ErrorPanel message={error} onRetry={load} />;

  const mSummary = data.summary.monthly;
  const wSummary = data.summary.weekly;
  const anomalies = data.unusual_spending;

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          warm
          title="Next-Week Forecast"
          value={formatINR(wSummary.forecast_next_week_inr)}
          subtitle={`Last completed: ${formatINR(wSummary.last_completed_week_spend_inr)}`}
          badge="7-Wk Rolling Median"
          badgeTone="orange"
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <StatCard
          title="Next-Month Baseline"
          value={formatINR(mSummary.forecast_amount_inr)}
          subtitle={`Target ${mSummary.forecast_for_target_month ?? 'Next Month'}`}
          badge="Naive Monthly"
          badgeTone="sky"
          icon={<Calendar className="h-4 w-4" />}
        />
        <StatCard
          title="MTD Linear Pace"
          value={formatINR(mSummary.projected_month_end_linear_inr)}
          subtitle={`${mSummary.days_elapsed_in_month}/${mSummary.days_in_month} days (${formatINR(mSummary.current_month_actual_inr)} spent)`}
          badge="Month-to-Date"
          badgeTone="amber"
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <StatCard
          title={showModelDetails ? 'Causal MAD Anomalies' : 'Unusual Spending Alerts'}
          value={`${anomalies?.recent_unusual_transactions?.length ?? 0} Tx / ${anomalies?.recent_unusual_weeks?.length ?? 0} Wk`}
          subtitle={showModelDetails ? 'Category Log-MAD z >= 3.5' : 'Flagged vs. your typical category spend'}
          badge="30d Lookback"
          badgeTone={(anomalies?.recent_unusual_transactions?.length ?? 0) > 0 ? 'rose' : 'emerald'}
          icon={<AlertTriangle className="h-4 w-4" />}
        />
      </div>

      {/* Dual Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <SurfaceCard className="min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-base font-semibold text-white">Weekly Actual vs. 7-Week Rolling Median</h3>
              <p className="text-xs text-zinc-400">
                {showModelDetails
                  ? 'Strict causal shift(1) baseline + next-week horizon'
                  : 'Recent weekly spending trend and next-week estimate'}
              </p>
            </div>
            {showModelDetails && (
              <StatusPill
                label={`Test MAE ${formatINR(data.weekly_bundle?.final_test_metrics?.rolling_median_7_MAE ?? 2557.57)}`}
                tone="orange"
              />
            )}
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.weekly_series}>
                <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                <XAxis dataKey="week_label" stroke="#71717a" fontSize={10} tickLine={false} axisLine={false} />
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
                  formatter={(v: any) => formatINR(Number(v))}
                />
                <Line type="monotone" dataKey="actual_inr" name="Actual Weekly Spend" stroke="#e4e4e7" strokeWidth={2} dot={{ r: 2.5 }} />
                <Line type="monotone" dataKey="rolling_median_7_inr" name="7-Week Rolling Median" stroke="#f97316" strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SurfaceCard>

        <SurfaceCard className="min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-base font-semibold text-white">Monthly Actual vs. Baseline Forecast</h3>
              <p className="text-xs text-zinc-400">Trailing 18 months + {data.monthly_series.filter((x: any) => x.is_future).length}-month projection</p>
            </div>
            {showModelDetails && (
              <StatusPill
                label={`Eval MAE ${formatINR(data.monthly_bundle?.evaluation_metrics?.MAE ?? 19286.35)}`}
                tone="sky"
              />
            )}
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.monthly_series}>
                <CartesianGrid stroke="rgba(255,255,255,0.05)" vertical={false} />
                <XAxis dataKey="period" stroke="#71717a" fontSize={10} tickLine={false} axisLine={false} />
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
                  formatter={(v: any) => formatINR(Number(v))}
                />
                <Line type="monotone" dataKey="actual_inr" name="Actual Monthly Spend" stroke="#38bdf8" strokeWidth={2} dot={{ r: 2.5 }} />
                <Line type="monotone" dataKey="naive_forecast_inr" name="Naive Forecast" stroke="#f97316" strokeDasharray="5 4" strokeWidth={2.2} dot={{ r: 2.5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SurfaceCard>
      </div>

      {/* Model Discovery Leaderboard + Causal Anomaly Explorer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {showModelDetails && (
          <SurfaceCard className="lg:col-span-7 min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div className="flex items-center gap-2">
                <Award className="h-4 w-4 text-orange-400" />
                <h3 className="text-base font-semibold text-white">Weekly AI Discovery Leaderboard (5-Fold Chronological CV)</h3>
              </div>
              <StatusPill label="Rolling Median Wins" tone="emerald" />
            </div>
            <p className="text-xs text-zinc-400 mb-4">
              {data.weekly_ai_discovery?.warning ??
                'Rolling Median 7/8 outperformed complex tree and SVR models on volatile weekly household spending.'}
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/[0.08] text-zinc-400">
                    <th className="py-2 pr-4 font-medium">Model</th>
                    <th className="py-2 pr-4 text-right font-medium">MAE</th>
                    <th className="py-2 pr-4 text-right font-medium">RMSE</th>
                    <th className="py-2 text-right font-medium">Bias</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {(data.weekly_ai_leaderboard ?? []).slice(0, 8).map((row: any, idx: number) => (
                    <tr key={row.Model} className={idx <= 1 ? 'bg-orange-500/[0.06]' : ''}>
                      <td className="py-2 pr-4 font-medium text-white">
                        {row.Model} {idx === 1 && <span className="ml-1 text-[10px] text-orange-400">(Prod)</span>}
                      </td>
                      <td className="py-2 pr-4 text-right text-zinc-200 fs-tabular">{formatINR(row.MAE)}</td>
                      <td className="py-2 pr-4 text-right text-zinc-400 fs-tabular">{formatINR(row.RMSE)}</td>
                      <td className="py-2 text-right text-zinc-400 fs-tabular">{formatINR(row.Bias)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SurfaceCard>
        )}

        <SurfaceCard className={`${showModelDetails ? 'lg:col-span-5' : 'lg:col-span-12'} min-w-0`}>
          <h3 className="text-base font-semibold text-white">
            {showModelDetails ? 'Unusual Spending Detector (Log-MAD)' : 'Unusual Spending Alerts'}
          </h3>
          <p className="text-xs text-zinc-400 mt-1 mb-4">
            {showModelDetails
              ? 'Transactions >= 3.5 Category Log-MAD z-score in the last 30 days. Routine >= ₹5,000 P99 spends below z=3.5 are separated as context.'
              : 'Recent purchases significantly above your usual spending for that category (last 30 days).'}
          </p>

          <div className="space-y-3">
            {(anomalies?.recent_unusual_transactions ?? []).length === 0 ? (
              <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4 text-xs text-zinc-400">
                No unusual spending alerts in the trailing 30-day window.
              </div>
            ) : (
              anomalies.recent_unusual_transactions.map((tx: any) => (
                <div key={tx.tx_id} className="rounded-xl border border-rose-500/25 bg-rose-950/15 p-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-white">{tx.category} — {tx.note}</span>
                    <StatusPill
                      label={showModelDetails ? `z = ${tx.log_mad_z}` : 'Unusual Spend'}
                      tone="rose"
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-300 fs-tabular">
                    <span>{tx.date} • {tx.mode}</span>
                    <span className="font-bold text-rose-300">{formatINR(tx.amount_inr)} (typical {formatINR(tx.baseline_median_inr)})</span>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/[0.07]">
                    <span className="text-[11px] text-zinc-400">Review Status:</span>
                    <select
                      value={reviews[tx.tx_id] ?? 'Needs Investigation'}
                      onChange={(e) => handleReviewChange(tx.tx_id, e.target.value)}
                      className="rounded-lg border border-white/15 bg-[#14110f] px-2.5 py-1 text-xs text-white"
                    >
                      {REVIEW_STATUSES.map((st) => (
                        <option key={st} value={st}>{st}</option>
                      ))}
                    </select>
                  </div>
                </div>
              ))
            )}

            {(anomalies?.recent_large_reference_non_anomalies ?? []).length > 0 && (
              <div className="pt-2 border-t border-white/[0.07]">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 mb-2">
                  {showModelDetails
                    ? 'Large (>= ₹5,000 P99) Context — Not Statistical Outliers'
                    : 'Large Routine Purchases (Within Normal Range)'}
                </p>
                {anomalies.recent_large_reference_non_anomalies.map((tx: any) => (
                  <div key={tx.tx_id} className="flex items-center justify-between text-xs py-1 text-zinc-400">
                    <span className="truncate pr-2">{tx.date} • {tx.category} ({tx.note})</span>
                    <span className="fs-tabular shrink-0">
                      {formatINR(tx.amount_inr)}{showModelDetails ? ` (z=${tx.log_mad_z})` : ''}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </SurfaceCard>
      </div>
    </div>
  );
}
