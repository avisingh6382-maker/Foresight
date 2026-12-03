import React, { useState } from 'react';
import { CheckCircle2, FileSpreadsheet, Upload, X } from 'lucide-react';
import { api } from '../lib/api';

export function CsvImportModal({
  open,
  onClose,
  onImported,
}: {
  open: boolean;
  onClose: () => void;
  onImported: () => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState('');

  if (!open) return null;

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const res = await api.importCsv(file);
      setResult(res);
      onImported();
    } catch (err: any) {
      setError(err.message || 'CSV upload failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="fs-surface w-full max-w-lg rounded-2xl p-6">
        <div className="flex items-center justify-between border-b border-white/[0.08] pb-4">
          <div className="flex items-center gap-2.5">
            <FileSpreadsheet className="h-5 w-5 text-orange-400" />
            <div>
              <h2 className="text-base font-semibold text-white">Import Transaction CSV</h2>
              <p className="text-xs text-zinc-400">
                Validated with dayfirst=True &amp; auto-classified via LinearSVC when Category is blank
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleUpload} className="mt-5 space-y-4">
          <label className="flex flex-col items-center justify-center gap-2 rounded-2xl border border-dashed border-white/20 bg-white/[0.02] p-6 text-center hover:border-orange-500/50 cursor-pointer">
            <Upload className="h-6 w-6 text-orange-400" />
            <span className="text-sm font-medium text-white">
              {file ? file.name : 'Select a CSV file (Date, Amount, Mode, Note, Category, Income/Expense)'}
            </span>
            <span className="text-xs text-zinc-500">Maximum schema &amp; duplicate safety checks applied automatically</span>
            <input
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </label>

          {error && (
            <div className="rounded-xl border border-rose-500/30 bg-rose-950/25 p-3 text-xs text-rose-300">
              {error}
            </div>
          )}

          {result && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5 text-xs text-emerald-200 space-y-1">
              <div className="flex items-center gap-2 font-semibold">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                <span>CSV Imported &amp; Activated</span>
              </div>
              <p>
                Clean rows: {result.audit.clean_rows} • Duplicates removed: {result.audit.exact_duplicates_removed} • Auto-classified: {result.audit.auto_classified_rows}
              </p>
            </div>
          )}

          <div className="flex justify-end gap-2.5 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-white/12 px-4 py-2 text-xs font-medium text-zinc-300 hover:bg-white/5 cursor-pointer"
            >
              Close
            </button>
            <button
              type="submit"
              disabled={!file || loading}
              className="rounded-xl bg-gradient-to-r from-orange-600 to-amber-500 px-5 py-2 text-xs font-semibold text-white disabled:opacity-40 cursor-pointer"
            >
              {loading ? 'Importing...' : 'Validate & Activate CSV'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
