import React, { useEffect, useState } from 'react';
import { BrainCircuit, Check, ChevronLeft, ChevronRight, Plus, RotateCcw, Search, Sparkles, Upload, X } from 'lucide-react';
import { api } from '../lib/api';
import { formatINR } from '../lib/format';
import { ErrorPanel, LoadingPanel, StatusPill, SurfaceCard } from './ui';

export function TransactionsAndClassifier({
  asOfDate,
  onOpenImport,
  onDatasetChanged,
  showModelDetails = false,
  svmLoaded = false,
}: {
  asOfDate: string;
  onOpenImport: () => void;
  onDatasetChanged: () => void;
  showModelDetails?: boolean;
  svmLoaded?: boolean;
}) {
  // Ledger state
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [scope, setScope] = useState('all');
  const [category, setCategory] = useState('all');
  const [mode, setMode] = useState('all');
  const [page, setPage] = useState(1);

  // Add Transaction modal state
  const [addOpen, setAddOpen] = useState(false);
  const [addDate, setAddDate] = useState(asOfDate || '2018-09-20');
  const [addAmount, setAddAmount] = useState('250');
  const [addNote, setAddNote] = useState('');
  const [addMode, setAddMode] = useState('Cash');
  const [addType, setAddType] = useState('Expense');
  const [addCategory, setAddCategory] = useState('Food');
  const [addSaving, setAddSaving] = useState(false);
  const [addSuggesting, setAddSuggesting] = useState(false);
  const [addError, setAddError] = useState('');

  // Classifier state
  const [note, setNote] = useState('Metro card smart recharge & auto ride');
  const [amount, setAmount] = useState('350');
  const [txMode, setTxMode] = useState('Saving Bank account 1');
  const [txDate, setTxDate] = useState(asOfDate || '2018-09-20');
  const [clfLoading, setClfLoading] = useState(false);
  const [clfResult, setClfResult] = useState<any>(null);
  const [clfError, setClfError] = useState('');
  const [correctedCat, setCorrectedCat] = useState('');
  const [feedbackSaved, setFeedbackSaved] = useState(false);

  const loadLedger = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.transactions({
        search,
        scope,
        category,
        mode,
        end_date: asOfDate,
        page,
        page_size: 20,
      });
      setData(res);
    } catch (e: any) {
      setError(e.message || 'Failed to load transactions');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadLedger();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scope, category, mode, page, asOfDate]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    loadLedger();
  };

  const handleClassify = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!note.trim()) return;
    setClfLoading(true);
    setClfError('');
    setFeedbackSaved(false);
    try {
      const res = await api.classify([
        {
          note: note.trim(),
          amount: Math.max(1, Number(amount) || 100),
          mode: txMode,
          date: txDate,
        },
      ]);
      setClfResult(res);
      setCorrectedCat(res.predictions[0].predicted_category);
    } catch (err: any) {
      setClfError(err.message || 'Classification failed');
    } finally {
      setClfLoading(false);
    }
  };

  const handleSaveFeedback = async () => {
    if (!clfResult || !correctedCat) return;
    const p = clfResult.predictions[0];
    try {
      await api.feedback({
        note: p.input.Note,
        amount: p.input.Amount,
        mode: p.input.Mode,
        day_of_week: p.input.DayOfWeek,
        month: p.input.Month,
        predicted_category: p.predicted_category,
        corrected_category: correctedCat,
      });
      setFeedbackSaved(true);
    } catch {
      // ignore
    }
  };

  const handleReset = async () => {
    await api.resetDataset();
    onDatasetChanged();
    setPage(1);
    loadLedger();
  };

  const handleAutoSuggestAdd = async () => {
    if (!addNote.trim()) return;
    setAddSuggesting(true);
    try {
      const res = await api.classify([
        {
          note: addNote.trim(),
          amount: Math.max(1, Number(addAmount) || 100),
          mode: addMode,
          date: addDate,
        },
      ]);
      if (res?.predictions?.[0]?.predicted_category) {
        setAddCategory(res.predictions[0].predicted_category);
      }
    } catch {
      // ignore
    } finally {
      setAddSuggesting(false);
    }
  };

  const handleAddTransaction = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!addNote.trim()) {
      setAddError('Please enter a note or description.');
      return;
    }
    setAddSaving(true);
    setAddError('');
    try {
      await api.addTransaction({
        date: addDate,
        amount: Math.max(1, Number(addAmount) || 0),
        note: addNote.trim(),
        category: addCategory,
        mode: addMode,
        type: addType,
      });
      setAddOpen(false);
      setAddNote('');
      onDatasetChanged();
      setPage(1);
      loadLedger();
    } catch (err: any) {
      setAddError(err.message || 'Failed to add transaction');
    } finally {
      setAddSaving(false);
    }
  };

  const categoriesList: string[] = data?.facets?.categories ?? [
    'Food', 'Transportation', 'Household', 'Health', 'Apparel', 'subscription', 'Other',
  ];

  return (
    <div className="space-y-6">
      {/* Live AI Expense Classifier Studio */}
      <SurfaceCard warm>
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-white/10">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-orange-500/20 text-orange-300 border border-orange-500/30">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-semibold text-white">AI Expense Classification Studio</h2>
              <p className="text-xs text-zinc-300">
                {showModelDetails
                  ? 'LinearSVC + Word & Character TF-IDF (81.89% test accuracy, 0.8357 weighted-F1 across 22 categories)'
                  : 'Predict the expense category from a purchase description, payment mode, and amount'}
              </p>
            </div>
          </div>
          <StatusPill
            label={svmLoaded ? 'Live SVM Active' : 'Fallback Active'}
            tone={svmLoaded ? 'emerald' : 'amber'}
          />
        </div>

        <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6">
          <form onSubmit={handleClassify} className="lg:col-span-6 space-y-4">
            <div>
              <label className="block text-xs font-medium text-zinc-300 mb-1.5">Transaction Note</label>
              <input
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Describe expense (e.g. Uber airport drop, BigBasket grocery)"
                className="w-full rounded-xl border border-white/15 bg-black/45 px-3.5 py-2.5 text-sm text-white placeholder:text-zinc-500 focus:border-orange-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">Amount (INR)</label>
                <input
                  type="number"
                  min="1"
                  value={amount}
                  onChange={(e) => setAmount(e.target.value)}
                  className="w-full rounded-xl border border-white/15 bg-black/45 px-3.5 py-2.5 text-sm text-white fs-tabular focus:border-orange-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">Mode</label>
                <select
                  value={txMode}
                  onChange={(e) => setTxMode(e.target.value)}
                  className="w-full rounded-xl border border-white/15 bg-[#14110f] px-3 py-2.5 text-sm text-white focus:border-orange-500 focus:outline-none"
                >
                  {(data?.facets?.modes ?? ['Cash', 'Saving Bank account 1', 'Credit Card', 'Debit Card']).map((m: string) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-zinc-300 mb-1.5">Date</label>
                <input
                  type="date"
                  value={txDate}
                  onChange={(e) => setTxDate(e.target.value)}
                  className="w-full rounded-xl border border-white/15 bg-black/45 px-3 py-2.5 text-sm text-white focus:border-orange-500 focus:outline-none"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={clfLoading}
              className="rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-5 py-2.5 text-sm font-semibold text-white hover:brightness-110 transition cursor-pointer disabled:opacity-50"
            >
              {clfLoading ? 'Classifying...' : 'Run Expense Classifier'}
            </button>
            {clfError && <p className="text-xs text-rose-400">{clfError}</p>}
          </form>

          <div className="lg:col-span-6 rounded-2xl border border-white/10 bg-black/40 p-4 sm:p-5 flex flex-col justify-between">
            {clfResult ? (
              <>
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-zinc-400">Predicted Category</span>
                    <StatusPill label={clfResult.predictions[0].predicted_category} tone="orange" />
                  </div>

                  <div className="mt-4 space-y-2.5">
                    {clfResult.predictions[0].top_candidates.map((cand: any) => (
                      <div key={cand.category} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-zinc-200 font-medium">{cand.category}</span>
                          <span className="text-zinc-400 fs-tabular">
                            {showModelDetails
                              ? `margin ${cand.decision_margin.toFixed(3)} (${cand.relative_score_pct}%)`
                              : `${cand.relative_score_pct}% match`}
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-orange-500 to-amber-400"
                            style={{ width: `${Math.max(5, Math.min(100, cand.relative_score_pct))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Human Feedback Loop */}
                <div className="mt-5 pt-4 border-t border-white/10 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-zinc-400">Correct Category:</span>
                    <select
                      value={correctedCat}
                      onChange={(e) => {
                        setCorrectedCat(e.target.value);
                        setFeedbackSaved(false);
                      }}
                      className="rounded-lg border border-white/15 bg-[#14110f] px-2.5 py-1 text-xs text-white"
                    >
                      {categoriesList.map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                  </div>
                  <button
                    type="button"
                    onClick={handleSaveFeedback}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.06] px-3 py-1.5 text-xs font-medium text-white hover:bg-white/[0.12] cursor-pointer"
                  >
                    {feedbackSaved ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : null}
                    {feedbackSaved ? 'Feedback Saved' : 'Save Feedback'}
                  </button>
                </div>
              </>
            ) : (
              <div className="flex h-full min-h-[160px] flex-col items-center justify-center text-center text-xs text-zinc-400">
                <p>
                  {showModelDetails
                    ? 'Enter any transaction note and amount on the left to inspect live LinearSVC hyperplane margins.'
                    : 'Enter a transaction note and amount on the left to predict its category.'}
                </p>
              </div>
            )}
          </div>
        </div>
      </SurfaceCard>

      {/* Searchable & Filterable Ledger */}
      <SurfaceCard>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-5">
          <div>
            <h3 className="text-lg font-semibold text-white">Transaction Ledger</h3>
            <p className="text-xs text-zinc-400">
              {data ? `${data.total.toLocaleString()} matching records • Filtered total ${formatINR(data.filtered_total_inr)}` : 'Loading ledger...'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                setAddDate(asOfDate || '2018-09-20');
                setAddError('');
                setAddOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-3.5 py-2 text-xs font-semibold text-white hover:brightness-110 cursor-pointer"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Transaction
            </button>
            <button
              type="button"
              onClick={onOpenImport}
              className="inline-flex items-center gap-2 rounded-xl border border-orange-500/35 bg-orange-500/10 px-3.5 py-2 text-xs font-semibold text-orange-300 hover:bg-orange-500/20 cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" />
              Import CSV
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/12 bg-white/[0.04] px-3 py-2 text-xs font-medium text-zinc-300 hover:bg-white/[0.09] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Default
            </button>
          </div>
        </div>

        {/* Filters */}
        <form onSubmit={handleSearchSubmit} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-12 gap-3 mb-5">
          <div className="lg:col-span-5 relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-zinc-500" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search notes, categories, merchants..."
              className="w-full rounded-xl border border-white/12 bg-black/40 pl-9 pr-3.5 py-2 text-xs text-white placeholder:text-zinc-500 focus:border-orange-500 focus:outline-none"
            />
          </div>
          <select
            value={scope}
            onChange={(e) => { setScope(e.target.value); setPage(1); }}
            className="lg:col-span-2 rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
          >
            <option value="all">All Scopes</option>
            {(data?.facets?.scopes ?? []).map((s: string) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          <select
            value={category}
            onChange={(e) => { setCategory(e.target.value); setPage(1); }}
            className="lg:col-span-2 rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
          >
            <option value="all">All Categories</option>
            {categoriesList.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
          <select
            value={mode}
            onChange={(e) => { setMode(e.target.value); setPage(1); }}
            className="lg:col-span-2 rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
          >
            <option value="all">All Modes</option>
            {(data?.facets?.modes ?? []).map((m: string) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
          <button
            type="submit"
            className="lg:col-span-1 rounded-xl bg-white text-zinc-950 font-semibold text-xs py-2 px-3 hover:bg-zinc-200 cursor-pointer"
          >
            Filter
          </button>
        </form>

        {loading ? (
          <LoadingPanel label="Loading verified transactions..." />
        ) : error ? (
          <ErrorPanel message={error} onRetry={loadLedger} />
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/[0.08] text-zinc-400">
                    <th className="py-2.5 pr-4 font-medium">ID</th>
                    <th className="py-2.5 pr-4 font-medium">Date</th>
                    <th className="py-2.5 pr-4 font-medium">Category</th>
                    <th className="py-2.5 pr-4 font-medium">Subcategory</th>
                    <th className="py-2.5 pr-4 font-medium">Note</th>
                    <th className="py-2.5 pr-4 font-medium">Mode</th>
                    <th className="py-2.5 pr-4 font-medium">Scope</th>
                    <th className="py-2.5 text-right font-medium">Amount</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {data.items.map((tx: any) => (
                    <tr key={tx.tx_id} className="hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-4 text-zinc-500 fs-tabular whitespace-nowrap">{tx.tx_id}</td>
                      <td className="py-2.5 pr-4 text-zinc-300 fs-tabular whitespace-nowrap">{tx.date}</td>
                      <td className="py-2.5 pr-4 font-medium text-white whitespace-nowrap">{tx.category}</td>
                      <td className="py-2.5 pr-4 text-zinc-400 whitespace-nowrap">{tx.subcategory}</td>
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

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-white/[0.06] text-xs text-zinc-400">
              <span>
                Page {data.page} of {data.total_pages}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/10 px-3 py-1.5 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Prev
                </button>
                <button
                  type="button"
                  disabled={page >= data.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/10 px-3 py-1.5 hover:bg-white/5 disabled:opacity-40 cursor-pointer"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </>
        )}
      </SurfaceCard>

      {addOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="fs-surface w-full max-w-lg rounded-2xl p-6">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-4">
              <div>
                <h3 className="text-base font-semibold text-white">Add Transaction</h3>
                <p className="text-xs text-zinc-400">Adds a verified entry to your active session ledger</p>
              </div>
              <button
                type="button"
                onClick={() => setAddOpen(false)}
                className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleAddTransaction} className="mt-4 space-y-3.5">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Date</label>
                  <input
                    type="date"
                    value={addDate}
                    onChange={(e) => setAddDate(e.target.value)}
                    className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white fs-tabular"
                    required
                  />
                </div>
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Amount (INR)</label>
                  <input
                    type="number"
                    min="1"
                    step="0.01"
                    value={addAmount}
                    onChange={(e) => setAddAmount(e.target.value)}
                    className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white fs-tabular"
                    required
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs text-zinc-300 mb-1">Note / Description</label>
                <input
                  value={addNote}
                  onChange={(e) => setAddNote(e.target.value)}
                  placeholder="e.g. Grocery vegetables, Auto fare, Monthly salary"
                  className="w-full rounded-xl border border-white/12 bg-black/40 px-3 py-2 text-xs text-white placeholder:text-zinc-500"
                  required
                />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Payment Mode</label>
                  <select
                    value={addMode}
                    onChange={(e) => setAddMode(e.target.value)}
                    className="w-full rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
                  >
                    {(data?.facets?.modes ?? ['Cash', 'Saving Bank account 1', 'Credit Card', 'Debit Card']).map((m: string) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-zinc-300 mb-1">Type</label>
                  <select
                    value={addType}
                    onChange={(e) => setAddType(e.target.value)}
                    className="w-full rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
                  >
                    <option value="Expense">Expense</option>
                    <option value="Income">Income</option>
                    <option value="Transfer-Out">Transfer-Out</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-xs text-zinc-300">Category</label>
                  {svmLoaded && addType === 'Expense' && (
                    <button
                      type="button"
                      onClick={handleAutoSuggestAdd}
                      disabled={addSuggesting || !addNote.trim()}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold text-orange-400 hover:text-orange-300 disabled:opacity-40 cursor-pointer"
                    >
                      <Sparkles className="h-3 w-3" />
                      {addSuggesting ? 'Suggesting...' : 'Auto-Suggest Category'}
                    </button>
                  )}
                </div>
                <select
                  value={addCategory}
                  onChange={(e) => setAddCategory(e.target.value)}
                  className="w-full rounded-xl border border-white/12 bg-[#121316] px-3 py-2 text-xs text-white"
                >
                  {categoriesList.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              {addError && <p className="text-xs text-rose-400">{addError}</p>}

              <div className="flex justify-end gap-2.5 pt-2">
                <button
                  type="button"
                  onClick={() => setAddOpen(false)}
                  className="rounded-xl border border-white/12 px-4 py-2 text-xs font-medium text-zinc-300 hover:bg-white/5 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={addSaving}
                  className="rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-5 py-2 text-xs font-semibold text-white disabled:opacity-40 cursor-pointer"
                >
                  {addSaving ? 'Saving...' : 'Add to Session'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
