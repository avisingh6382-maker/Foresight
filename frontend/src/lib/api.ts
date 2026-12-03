const API_BASE = '/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch {
      // keep status
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export interface OverviewResponse {
  as_of_date: string;
  date_bounds: { min_date: string; max_date: string };
  audit: {
    rows_used_total: number;
    rows_used_consumption: number;
    rows_used_commitments: number;
    rows_used_income: number;
    future_rows_excluded: number;
    max_tx_date_used: string;
    warnings: string[];
  };
  scope_totals: {
    household_consumption_inr: number;
    financial_commitments_inr: number;
    income_inr: number;
    commitment_to_total_outflow_ratio: number;
    commitment_to_income_ratio: number | null;
  };
  forecasts: {
    monthly: {
      method: string;
      current_month: string;
      days_elapsed_in_month: number;
      days_in_month: number;
      current_month_actual_inr: number;
      projected_month_end_linear_inr: number;
      last_completed_month: string;
      last_completed_month_spend_inr: number;
      forecast_for_target_month: string;
      forecast_amount_inr: number | null;
      reference_mae_inr: number | null;
    };
    weekly: {
      method: string;
      window: number;
      current_week: string;
      current_week_actual_inr: number;
      last_completed_week: string;
      last_completed_week_spend_inr: number;
      forecast_next_week_inr: number | null;
      reference_test_mae_inr: number | null;
    };
  };
  historical_baselines: {
    completed_month_count: number;
    monthly_median_inr: number;
    monthly_mean_inr: number;
    monthly_p75_inr: number;
    monthly_p90_inr: number;
    tx_p95_inr: number;
    tx_p99_inr: number;
  };
  clustering: {
    monthly: {
      evaluated_month: string;
      cluster_id: number;
      cluster_label: string;
      observed_features: Record<string, number>;
      all_cluster_profiles: Record<string, any>;
      test_silhouette: number;
    } | null;
    weekly: {
      latest_completed_week: Record<string, any>;
      recent_4_weeks: Array<Record<string, any>>;
      all_cluster_profiles: Record<string, any>;
      test_silhouette: number;
    } | null;
  };
  payment_modes: {
    total_tx: number;
    total_inr: number;
    cash_share_inr: number;
    digital_share_inr: number;
    by_mode: Record<string, { tx_count: number; total_inr: number; share_inr: number }>;
  };
  monthly_series: Array<{
    month: string;
    consumption_inr: number;
    income_inr: number;
    commitments_inr: number;
    net_inr: number;
  }>;
  top_categories: Array<{
    category: string;
    tx_count: number;
    total_inr: number;
    median_inr: number;
    share_pct: number;
  }>;
  recent_transactions: Array<{
    tx_id: string;
    date: string;
    category: string;
    subcategory: string;
    note: string;
    mode: string;
    amount_inr: number;
    scope: string;
  }>;
  recurring_summary: {
    active_count: number;
    historical_count: number;
    total_active_monthly_equivalent_inr: number;
    by_scope: Record<string, number>;
    upcoming: Array<Record<string, any>>;
  };
  nudges_summary: {
    total: number;
    by_priority: Record<string, number>;
    top_nudges: Array<any>;
  };
  zbd_preview: {
    starting_balance_inr: number;
    risk_level: string;
    zero_balance_day: string | null;
    days_of_runway: number;
    min_projected_balance_inr: number;
    ending_balance_inr: number;
    status_message: string;
  };
  models: Record<string, any>;
  validation_highlights: {
    classifier_accuracy: number | null;
    classifier_weighted_f1: number | null;
    weekly_median_7_mae: number | null;
    monthly_naive_mae: number | null;
    monthly_cluster_silhouette: number | null;
    weekly_cluster_silhouette: number | null;
    nudge_precision: number | null;
    zbd_protocol_a_f1: number | null;
  };
}

export const api = {
  health: () => request<any>('/health'),
  overview: (asOfDate?: string, months = 18) =>
    request<OverviewResponse>(`/overview?months=${months}${asOfDate ? `&as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  transactions: (params: Record<string, string | number | undefined>) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') q.set(k, String(v));
    });
    return request<any>(`/transactions?${q.toString()}`);
  },
  classify: (items: Array<{ note: string; amount: number; mode: string; date?: string }>) =>
    request<any>('/transactions/classify', { method: 'POST', body: JSON.stringify({ items }) }),
  feedback: (payload: any) =>
    request<any>('/transactions/feedback', { method: 'POST', body: JSON.stringify(payload) }),
  importCsv: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return request<any>('/transactions/import?activate=true', { method: 'POST', body: fd });
  },
  addTransaction: (payload: {
    date: string;
    amount: number;
    note: string;
    category: string;
    subcategory?: string;
    mode: string;
    type: string;
  }) => request<any>('/transactions/add', { method: 'POST', body: JSON.stringify(payload) }),
  resetDataset: () => request<any>('/transactions/reset', { method: 'POST' }),
  reviewAnomaly: (tx_id: string, status: string) =>
    request<any>('/anomalies/review', { method: 'POST', body: JSON.stringify({ tx_id, status }) }),
  toggleCanceledMerchant: (merchant_key: string) =>
    request<any>('/recurring/toggle-canceled', { method: 'POST', body: JSON.stringify({ merchant_key }) }),
  dismissNudge: (nudge_id: string) =>
    request<any>('/nudges/dismiss', { method: 'POST', body: JSON.stringify({ nudge_id }) }),
  resetDismissedNudges: () => request<any>('/nudges/reset-dismissed', { method: 'POST' }),
  analyticsSummary: (asOfDate?: string) =>
    request<any>(`/analytics/summary${asOfDate ? `?as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  forecast: (asOfDate?: string, horizonMonths = 3) =>
    request<any>(`/forecast?horizon_months=${horizonMonths}${asOfDate ? `&as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  clusters: (asOfDate?: string) =>
    request<any>(`/clusters/analyse${asOfDate ? `?as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  predictCluster: (payload: { total_spending_inr: number; tx_count: number; weekend_ratio: number }) =>
    request<any>('/clusters/predict', { method: 'POST', body: JSON.stringify(payload) }),
  recurring: (asOfDate?: string, status = 'all') =>
    request<any>(`/recurring?status=${status}${asOfDate ? `&as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  nudges: (asOfDate?: string, minEvidence = 'Weak', monthlyBudgetInr?: number) => {
    const q = new URLSearchParams({ min_evidence: minEvidence });
    if (asOfDate) q.set('as_of_date', asOfDate);
    if (monthlyBudgetInr && monthlyBudgetInr > 0) q.set('monthly_budget_inr', String(monthlyBudgetInr));
    return request<any>(`/nudges?${q.toString()}`);
  },
  zeroBalance: (payload: any) =>
    request<any>('/cashflow/zero-balance', { method: 'POST', body: JSON.stringify(payload) }),
  plannerBaselines: (asOfDate?: string) =>
    request<any>(`/planner/baselines${asOfDate ? `?as_of_date=${encodeURIComponent(asOfDate)}` : ''}`),
  whatIf: (payload: any) =>
    request<any>('/planner/what-if', { method: 'POST', body: JSON.stringify(payload) }),
  goalSolve: (payload: any) =>
    request<any>('/planner/goal-solve', { method: 'POST', body: JSON.stringify(payload) }),
};
