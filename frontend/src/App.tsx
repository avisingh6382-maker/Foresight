import React, { useEffect, useState } from 'react';
import {
  BellRing,
  CalendarClock,
  Home,
  Layers,
  LayoutDashboard,
  Menu,
  ReceiptText,
  SlidersHorizontal,
  TrendingUp,
  Upload,
  X,
} from 'lucide-react';
import { api, type OverviewResponse } from './lib/api';
import { CashflowPlannerView } from './components/CashflowPlannerView';
import { ClustersView } from './components/ClustersView';
import { CsvImportModal } from './components/CsvImportModal';
import { ForecastsAndAnomalies } from './components/ForecastsAndAnomalies';
import { LandingShowcase, type WorkspaceTab } from './components/LandingShowcase';
import { NudgesView } from './components/NudgesView';
import { RecurringView } from './components/RecurringView';
import { TransactionsAndClassifier } from './components/TransactionsAndClassifier';
import { BrandMark, ErrorPanel, LoadingPanel, StatusPill } from './components/ui';
import { CursorAura } from './components/CursorAura';
import { WorkspaceOverview } from './components/WorkspaceOverview';

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string; icon: React.ReactNode }> = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: 'transactions', label: 'Transactions', icon: <ReceiptText className="h-4 w-4" /> },
  { id: 'forecasts', label: 'Forecasts & Alerts', icon: <TrendingUp className="h-4 w-4" /> },
  { id: 'clusters', label: 'Spending Habits', icon: <Layers className="h-4 w-4" /> },
  { id: 'recurring', label: 'Recurring & SIPs', icon: <CalendarClock className="h-4 w-4" /> },
  { id: 'nudges', label: 'Smart Tips', icon: <BellRing className="h-4 w-4" /> },
  { id: 'planner', label: 'Cash-Flow & What-If', icon: <SlidersHorizontal className="h-4 w-4" /> },
];

export function App() {
  const [mode, setMode] = useState<'showcase' | 'workspace'>('showcase');
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('overview');
  const [asOfDate, setAsOfDate] = useState<string>('2018-09-20');
  const [showModelDetails, setShowModelDetails] = useState(false);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [importOpen, setImportOpen] = useState(false);

  const loadOverview = async (targetDate?: string) => {
    setLoading(true);
    setError('');
    try {
      const res = await api.overview(targetDate);
      setOverview(res);
      if (!targetDate && res.as_of_date) {
        setAsOfDate(res.as_of_date);
      }
    } catch (err: any) {
      setError(err.message || 'Unable to connect to FORESIGHT FastAPI backend');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadOverview();
  }, []);

  const handleAsOfChange = (nextDate: string) => {
    setAsOfDate(nextDate);
    loadOverview(nextDate);
  };

  const enterWorkspace = (tab: WorkspaceTab = 'overview') => {
    setActiveTab(tab);
    setMode('workspace');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  if (mode === 'showcase') {
    return (
      <div className="relative min-h-screen bg-[#060608] text-zinc-100">
        <CursorAura />
        <div className="relative z-10">
          <LandingShowcase
            overview={overview}
            onEnterWorkspace={enterWorkspace}
            onOpenImport={() => setImportOpen(true)}
          />
        </div>
        <CsvImportModal
          open={importOpen}
          onClose={() => setImportOpen(false)}
          onImported={() => loadOverview()}
        />
      </div>
    );
  }

  return (
    <div className="relative min-h-screen bg-[#060608] text-zinc-100 flex">
      <CursorAura />
      {/* Desktop Sticky Sidebar */}
      <aside className="relative z-20 hidden lg:flex w-64 shrink-0 flex-col justify-between border-r border-white/[0.08] bg-[#090a0e]/70 backdrop-blur-2xl px-4 py-5 sticky top-0 h-screen shadow-[8px_0_40px_-20px_rgba(0,0,0,0.9)]">
        <div>
          <div className="flex items-center justify-between pb-5 border-b border-white/[0.06]">
            <button type="button" onClick={() => setMode('showcase')} className="cursor-pointer">
              <BrandMark />
            </button>
          </div>

          <p className="mt-5 px-2.5 text-[10px] font-semibold uppercase tracking-widest text-zinc-400">
            Analytics Workspace
          </p>

          <nav className="mt-2.5 space-y-1">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-xs font-medium transition-all duration-200 cursor-pointer ${
                    active
                      ? 'bg-gradient-to-r from-orange-500/22 via-amber-500/10 to-transparent text-orange-200 border border-orange-500/35 shadow-[0_8px_22px_-10px_rgba(249,115,22,0.55),inset_0_1px_0_rgba(255,255,255,0.12)]'
                      : 'text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100 hover:translate-x-0.5 border border-transparent hover:border-white/[0.08]'
                  }`}
                >
                  <span className={active ? 'text-orange-400' : 'text-zinc-500'}>{item.icon}</span>
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="space-y-3">
          <div className="rounded-xl border border-white/[0.09] bg-white/[0.03] backdrop-blur-md p-3.5 text-xs shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-zinc-200">ML Runtime</span>
              <StatusPill label={overview ? 'Online' : 'Offline'} tone={overview ? 'emerald' : 'rose'} />
            </div>
            <p className="mt-1.5 text-[11px] text-zinc-400">
              {overview
                ? `${overview.audit.rows_used_total.toLocaleString()} rows • ${overview.date_bounds.min_date} → ${overview.date_bounds.max_date}`
                : 'Connecting to backend...'}
            </p>
          </div>

          <button
            type="button"
            onClick={() => setMode('showcase')}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/12 bg-white/[0.04] backdrop-blur-md py-2 text-xs font-medium text-zinc-200 transition-all hover:bg-white/[0.09] hover:border-white/25 cursor-pointer"
          >
            <Home className="h-3.5 w-3.5" />
            Executive Overview Page
          </button>
        </div>
      </aside>

      {/* Mobile Slide-Over Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/75 backdrop-blur-sm" onClick={() => setMobileMenuOpen(false)} />
          <div className="relative z-10 flex w-72 max-w-[85vw] flex-col justify-between bg-[#0b0c0f] border-r border-white/10 p-5">
            <div>
              <div className="flex items-center justify-between pb-4 border-b border-white/[0.07]">
                <BrandMark />
                <button
                  type="button"
                  onClick={() => setMobileMenuOpen(false)}
                  className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <nav className="mt-4 space-y-1">
                {NAV_ITEMS.map((item) => {
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setActiveTab(item.id);
                        setMobileMenuOpen(false);
                      }}
                      className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-xs font-medium ${
                        active
                          ? 'bg-orange-500/15 text-orange-300 border border-orange-500/25'
                          : 'text-zinc-300 hover:bg-white/5'
                      }`}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </nav>
            </div>
            <button
              type="button"
              onClick={() => {
                setMobileMenuOpen(false);
                setMode('showcase');
              }}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/10 py-2 text-xs text-zinc-300"
            >
              <Home className="h-3.5 w-3.5" /> Executive Showcase
            </button>
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="relative z-10 flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#08090c]/65 backdrop-blur-2xl px-4 py-3 sm:px-6 lg:px-8 shadow-[0_8px_32px_-16px_rgba(0,0,0,0.85)]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                className="lg:hidden rounded-xl border border-white/12 bg-white/[0.04] p-2 text-zinc-200"
                aria-label="Open menu"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="min-w-0">
                <h1 className="text-base sm:text-lg font-semibold text-white truncate">
                  {NAV_ITEMS.find((i) => i.id === activeTab)?.label}
                </h1>
                <p className="text-[11px] text-zinc-400 truncate">
                  Causal cutoff active — all signals computed strictly &le; {asOfDate}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <label className="inline-flex items-center gap-2 rounded-xl border border-white/12 bg-white/[0.04] px-3 py-1.5 text-xs text-zinc-300 cursor-pointer select-none hover:bg-white/[0.07]">
                <input
                  type="checkbox"
                  checked={showModelDetails}
                  onChange={(e) => setShowModelDetails(e.target.checked)}
                  className="accent-orange-500 h-3.5 w-3.5"
                />
                <span>Show Model Details</span>
              </label>

              <div className="flex items-center gap-2 rounded-xl border border-white/12 bg-white/[0.04] px-3 py-1.5">
                <span className="text-[11px] text-zinc-400 hidden sm:inline">As-of Date:</span>
                <input
                  type="date"
                  value={asOfDate}
                  min={overview?.date_bounds?.min_date}
                  max={overview?.date_bounds?.max_date}
                  onChange={(e) => e.target.value && handleAsOfChange(e.target.value)}
                  className="bg-transparent text-xs font-medium text-white focus:outline-none fs-tabular"
                />
              </div>

              <button
                type="button"
                onClick={() => setImportOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-3.5 py-2 text-xs font-semibold text-white hover:brightness-110 cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Import CSV</span>
              </button>
            </div>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8 max-w-[1440px] w-full mx-auto">
          {loading && !overview ? (
            <LoadingPanel />
          ) : error && !overview ? (
            <ErrorPanel message={error} onRetry={() => loadOverview(asOfDate)} />
          ) : (
            <>
              {activeTab === 'overview' && overview && (
                <WorkspaceOverview
                  overview={overview}
                  onNavigate={setActiveTab}
                  showModelDetails={showModelDetails}
                />
              )}
              {activeTab === 'transactions' && (
                <TransactionsAndClassifier
                  asOfDate={asOfDate}
                  onOpenImport={() => setImportOpen(true)}
                  onDatasetChanged={() => loadOverview()}
                  showModelDetails={showModelDetails}
                  svmLoaded={Boolean(overview?.models?.expense_classifier?.loaded)}
                />
              )}
              {activeTab === 'forecasts' && (
                <ForecastsAndAnomalies
                  asOfDate={asOfDate}
                  showModelDetails={showModelDetails}
                />
              )}
              {activeTab === 'clusters' && (
                <ClustersView
                  asOfDate={asOfDate}
                  showModelDetails={showModelDetails}
                />
              )}
              {activeTab === 'recurring' && (
                <RecurringView
                  asOfDate={asOfDate}
                  showModelDetails={showModelDetails}
                  onScheduleChanged={() => loadOverview(asOfDate)}
                />
              )}
              {activeTab === 'nudges' && (
                <NudgesView
                  asOfDate={asOfDate}
                  showModelDetails={showModelDetails}
                />
              )}
              {activeTab === 'planner' && (
                <CashflowPlannerView
                  asOfDate={asOfDate}
                  showModelDetails={showModelDetails}
                />
              )}
            </>
          )}
        </main>
      </div>

      <CsvImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        onImported={() => loadOverview()}
      />
    </div>
  );
}

export default App;
