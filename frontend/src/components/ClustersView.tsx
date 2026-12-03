import React, { useEffect, useState } from 'react';
import { Layers, Sparkles } from 'lucide-react';
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { api } from '../lib/api';
import { formatINR, formatPct } from '../lib/format';
import { ErrorPanel, LoadingPanel, StatCard, StatusPill, SurfaceCard } from './ui';

export function ClustersView({
  asOfDate,
  showModelDetails = false,
}: {
  asOfDate: string;
  showModelDetails?: boolean;
}) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Custom profiler state
  const [spend, setSpend] = useState('22000');
  const [txCount, setTxCount] = useState('45');
  const [wkndPct, setWkndPct] = useState('28');
  const [predCluster, setPredCluster] = useState<any>(null);

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.clusters(asOfDate);
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load clusters');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asOfDate]);

  const handlePredictCluster = async (e: React.FormEvent) => {
    e.preventDefault();
    const pctVal = Number(wkndPct);
    const ratio = Number.isFinite(pctVal) ? Math.min(1, Math.max(0, pctVal / 100)) : 0.25;
    const res = await api.predictCluster({
      total_spending_inr: Math.max(0, Number(spend) || 0),
      tx_count: Math.max(1, Number(txCount) || 1),
      weekend_ratio: ratio,
    });
    setPredCluster(res);
  };

  if (loading) return <LoadingPanel label="Analyzing K-Means behavioural profiles..." />;
  if (error) return <ErrorPanel message={error} onRetry={load} />;

  const mProfiles = Object.entries(data.summary?.monthly?.all_cluster_profiles ?? {});
  const wProfiles = Object.entries(data.summary?.weekly?.all_cluster_profiles ?? {});

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          warm
          title="Latest Month Segment"
          value={data.summary?.monthly?.cluster_label ?? '—'}
          subtitle={`Month ${data.summary?.monthly?.evaluated_month ?? ''}`}
          badge={showModelDetails ? `Silhouette ${data.monthly_metadata?.test_silhouette ?? '0.41'}` : 'Monthly Style'}
          badgeTone="orange"
          icon={<Layers className="h-4 w-4" />}
        />
        <StatCard
          title="Latest Week Segment"
          value={data.summary?.weekly?.latest_completed_week?.cluster_label ?? '—'}
          subtitle={`Week ${data.summary?.weekly?.latest_completed_week?.week ?? ''}`}
          badge={showModelDetails ? `Silhouette ${data.weekly_metadata?.test_silhouette ?? '0.77'}` : 'Weekly Mix'}
          badgeTone="emerald"
          icon={<Layers className="h-4 w-4" />}
        />
        <StatCard
          title="Monthly Observations"
          value={`${data.monthly_points?.length ?? 0} Months`}
          subtitle={showModelDetails ? 'A1 Intensity Features (StandardScaler)' : 'Spending intensity history'}
          badge={showModelDetails ? 'K = 2' : 'Monthly'}
          badgeTone="sky"
        />
        <StatCard
          title="Weekly Observations"
          value={`${data.weekly_points?.length ?? 0} Recent Weeks`}
          subtitle={showModelDetails ? 'A2 Category Composition (RobustScaler)' : 'Weekly category mix history'}
          badge={showModelDetails ? 'K = 2' : 'Weekly'}
          badgeTone="neutral"
        />
      </div>

      {/* Cluster Profiles & Interactive Classifier */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SurfaceCard className="lg:col-span-7 min-w-0">
          <h3 className="text-base font-semibold text-white">Monthly Spending Pattern (Spend vs. Tx Count)</h3>
          <p className="text-xs text-zinc-400 mt-0.5 mb-4">
            {showModelDetails
              ? 'K-Means clustering on log1p-transformed monthly Total Spending, Tx Count, Average Tx, and Weekend Ratio'
              : 'Each month grouped by total spending, number of purchases, and weekend activity'}
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 4 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                <XAxis
                  type="number"
                  dataKey="tx_count"
                  name="Tx Count"
                  stroke="#71717a"
                  fontSize={11}
                  tickLine={false}
                />
                <YAxis
                  type="number"
                  dataKey="total_spending_inr"
                  name="Total Spend"
                  stroke="#71717a"
                  fontSize={11}
                  tickLine={false}
                  tickFormatter={(v) => `₹${Math.round(v / 1000)}k`}
                />
                <ZAxis type="number" dataKey="avg_tx_inr" range={[55, 220]} name="Avg Tx" />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{
                    backgroundColor: '#111216',
                    borderColor: 'rgba(255,255,255,0.12)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                  formatter={(val: any, name: any) =>
                    name === 'Total Spend' || name === 'Avg Tx' ? formatINR(Number(val)) : val
                  }
                />
                <Scatter data={data.monthly_points} name="Months">
                  {(data.monthly_points ?? []).map((pt: any, idx: number) => (
                    <Cell
                      key={idx}
                      fill={pt.cluster_label.includes('High') ? '#f97316' : '#38bdf8'}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 flex flex-wrap gap-4 text-xs text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Modest-Intensity Month
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> High-Intensity Month
            </span>
          </div>
        </SurfaceCard>

        {/* Interactive Profile Assigner */}
        <SurfaceCard warm tilt3d className="lg:col-span-5 min-w-0 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-white/10">
              <div>
                <h3 className="text-base font-semibold text-white">Monthly Habit Simulator</h3>
                <p className="text-xs text-zinc-300">
                  Enter a sample month to check if it looks like a normal or heavy-spending month
                </p>
              </div>
              <Sparkles className="h-4 w-4 text-orange-400 shrink-0" />
            </div>

            <form onSubmit={handlePredictCluster} className="mt-4 space-y-3.5">
              <div>
                <label className="block text-xs text-zinc-300 mb-1">Monthly Total Spend (INR)</label>
                <input
                  type="number"
                  min="0"
                  value={spend}
                  onChange={(e) => setSpend(e.target.value)}
                  className="w-full rounded-xl border border-white/15 bg-black/45 px-3 py-2 text-sm text-white fs-tabular"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Transaction Count</label>
                  <input
                    type="number"
                    min="1"
                    value={txCount}
                    onChange={(e) => setTxCount(e.target.value)}
                    className="w-full rounded-xl border border-white/15 bg-black/45 px-3 py-2 text-sm text-white fs-tabular"
                  />
                </div>
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Weekend Spending (%)</label>
                  <input
                    type="number"
                    step="1"
                    min="0"
                    max="100"
                    value={wkndPct}
                    onChange={(e) => setWkndPct(e.target.value)}
                    className="w-full rounded-xl border border-white/15 bg-black/45 px-3 py-2 text-sm text-white fs-tabular"
                  />
                </div>
              </div>
              <button
                type="submit"
                className="w-full rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 py-2.5 text-sm font-semibold text-white hover:brightness-110 cursor-pointer"
              >
                Check Spending Style
              </button>
            </form>
          </div>

          {predCluster && (
            <div className="mt-4 rounded-xl border border-white/10 bg-black/45 p-3.5">
              <div className="flex items-center justify-between">
                <span className="text-xs text-zinc-400">Assigned Style</span>
                <StatusPill label={predCluster.cluster_label} tone="orange" />
              </div>
              <p className="mt-1.5 text-xs text-zinc-300 fs-tabular">
                Implied Avg Tx: {formatINR(predCluster.computed_avg_tx_inr)} • Typical Spend:{' '}
                {formatINR(predCluster.profile.centroid_total_spending_inr)}
              </p>
            </div>
          )}
        </SurfaceCard>
      </div>

      {/* Centroid Descriptions */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <SurfaceCard>
          <h3 className="text-base font-semibold text-white mb-4">Typical Monthly Profiles</h3>
          <div className="space-y-3">
            {mProfiles.map(([cid, p]: [string, any]) => (
              <div key={cid} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-white">{p.label}</span>
                  {showModelDetails && <StatusPill label={`Cluster #${cid}`} tone="orange" />}
                </div>
                <div className="mt-3 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div>
                    <p className="text-zinc-500">Total Spend</p>
                    <p className="font-semibold text-zinc-100 fs-tabular">{formatINR(p.centroid_total_spending_inr)}</p>
                  </div>
                  <div>
                    <p className="text-zinc-500">Tx Count</p>
                    <p className="font-semibold text-zinc-100 fs-tabular">{p.centroid_tx_count}</p>
                  </div>
                  <div>
                    <p className="text-zinc-500">Avg Tx</p>
                    <p className="font-semibold text-zinc-100 fs-tabular">{formatINR(p.centroid_avg_tx_inr)}</p>
                  </div>
                  <div>
                    <p className="text-zinc-500">Weekend %</p>
                    <p className="font-semibold text-zinc-100 fs-tabular">{formatPct(p.centroid_weekend_ratio)}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </SurfaceCard>

        <SurfaceCard>
          <h3 className="text-base font-semibold text-white mb-4">Typical Weekly Profiles</h3>
          <div className="space-y-3">
            {wProfiles.map(([cid, p]: [string, any]) => (
              <div key={cid} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-white">{p.label}</span>
                  {showModelDetails && <StatusPill label={`Cluster #${cid}`} tone="emerald" />}
                </div>
                <p className="mt-1.5 text-xs text-zinc-400">
                  Dominant Category: <span className="text-zinc-200 font-medium">{p.dominant_category}</span> ({formatPct(p.dominant_share)})
                </p>
                <div className="mt-3 flex flex-wrap gap-2">
                  {Object.entries(p.top_category_shares ?? {}).map(([cat, sh]: [string, any]) => (
                    <StatusPill key={cat} label={`${cat}: ${formatPct(sh)}`} tone="neutral" />
                  ))}
                </div>
              </div>
            ))}
          </div>
        </SurfaceCard>
      </div>
    </div>
  );
}
