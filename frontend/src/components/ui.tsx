import React from 'react';
import { ArrowUpRight, Sparkles } from 'lucide-react';

export function BrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <div className="group flex items-center gap-2.5 select-none">
      <div className="relative flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-orange-400 via-orange-500 to-amber-600 shadow-[0_0_24px_rgba(249,115,22,0.5),inset_0_1px_0_rgba(255,255,255,0.35)] transition-transform duration-200 group-hover:scale-105">
        <svg viewBox="0 0 24 24" className="h-4 w-4 text-white drop-shadow" fill="none" stroke="currentColor" strokeWidth="2.4">
          <path d="M4 17L10 11L14 14L20 7" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M15 7H20V12" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      {!compact && (
        <div className="flex flex-col leading-none">
          <span className="font-[var(--font-display)] text-sm font-bold tracking-[0.15em] text-white">
            FORESIGHT
          </span>
          <span className="text-[10px] font-semibold tracking-[0.12em] text-zinc-400">
            FINANCE INTELLIGENCE
          </span>
        </div>
      )}
    </div>
  );
}

export function SectionPill({
  label,
  icon,
}: {
  label: string;
  icon?: React.ReactNode;
}) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.05] px-3.5 py-1 text-xs font-medium text-zinc-200 backdrop-blur-md shadow-[inset_0_1px_0_rgba(255,255,255,0.1)]">
      {icon ?? <span className="h-1.5 w-1.5 rounded-full bg-orange-400 shadow-[0_0_10px_#f97316]" />}
      <span>{label}</span>
    </span>
  );
}

export function PillButton({
  children,
  variant = 'primary',
  onClick,
  type = 'button',
  disabled = false,
  className = '',
}: {
  children: React.ReactNode;
  variant?: 'primary' | 'secondary' | 'accent';
  onClick?: () => void;
  type?: 'button' | 'submit';
  disabled?: boolean;
  className?: string;
}) {
  const base =
    'group inline-flex items-center justify-between gap-2.5 sm:gap-3 rounded-full pl-4 sm:pl-5 pr-1.5 py-1.5 text-xs sm:text-sm font-semibold whitespace-nowrap shrink-0 transition-all duration-200 cursor-pointer hover:-translate-y-0.5 active:translate-y-0 active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:translate-y-0';

  const variants = {
    primary:
      'bg-gradient-to-b from-white to-zinc-200 text-zinc-950 hover:from-white hover:to-white shadow-[0_14px_32px_-10px_rgba(255,255,255,0.45),inset_0_1px_0_rgba(255,255,255,0.9)]',
    secondary:
      'border border-white/15 bg-white/[0.05] text-zinc-100 backdrop-blur-md hover:bg-white/[0.11] hover:border-orange-400/40 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_10px_26px_-14px_rgba(0,0,0,0.85)]',
    accent:
      'bg-gradient-to-r from-orange-600 via-orange-500 to-amber-500 text-white hover:brightness-110 shadow-[0_14px_34px_-8px_rgba(234,88,12,0.65),inset_0_1px_0_rgba(255,255,255,0.3)]',
  };

  const badgeVariants = {
    primary: 'bg-zinc-950 text-white group-hover:bg-orange-600 group-hover:translate-x-0.5 group-hover:-translate-y-0.5',
    secondary: 'bg-white/10 text-zinc-200 group-hover:bg-orange-500 group-hover:text-white',
    accent: 'bg-black/25 text-white group-hover:translate-x-0.5 group-hover:-translate-y-0.5',
  };

  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`${base} ${variants[variant]} ${className}`}
    >
      <span>{children}</span>
      <span
        className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full transition-all duration-200 ${badgeVariants[variant]}`}
      >
        <ArrowUpRight className="h-3.5 w-3.5" />
      </span>
    </button>
  );
}

export function SurfaceCard({
  children,
  warm = false,
  tilt3d = false,
  className = '',
}: {
  children: React.ReactNode;
  warm?: boolean;
  tilt3d?: boolean;
  className?: string;
}) {
  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    const rect = el.getBoundingClientRect();
    const px = (e.clientX - rect.left) / Math.max(rect.width, 1);
    const py = (e.clientY - rect.top) / Math.max(rect.height, 1);

    el.style.setProperty('--mx', `${Math.round(px * 100)}%`);
    el.style.setProperty('--my', `${Math.round(py * 100)}%`);

    if (tilt3d) {
      const rx = (0.5 - py) * 5.2;
      const ry = (px - 0.5) * 6.0;
      el.style.setProperty('--rx', `${rx.toFixed(2)}deg`);
      el.style.setProperty('--ry', `${ry.toFixed(2)}deg`);
      el.style.setProperty('--tz', '-4px');
    }
  };

  const handleLeave = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    if (tilt3d) {
      el.style.setProperty('--rx', '0deg');
      el.style.setProperty('--ry', '0deg');
      el.style.setProperty('--tz', '0px');
    }
  };

  return (
    <div
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
      className={`${warm ? 'fs-surface-warm' : 'fs-surface'} ${tilt3d ? 'fs-card-3d' : ''} rounded-2xl p-5 sm:p-6 ${className}`}
    >
      {children}
    </div>
  );
}

export function StatCard({
  title,
  value,
  subtitle,
  badge,
  badgeTone = 'neutral',
  icon,
  sparkline,
  warm = false,
}: {
  title: string;
  value: string;
  subtitle: string;
  badge?: string;
  badgeTone?: 'orange' | 'emerald' | 'rose' | 'amber' | 'sky' | 'neutral';
  icon?: React.ReactNode;
  sparkline?: number[];
  warm?: boolean;
}) {
  const toneCls = {
    orange: 'border-orange-500/35 bg-orange-500/12 text-orange-200 shadow-[0_0_16px_-6px_rgba(249,115,22,0.5)]',
    emerald: 'border-emerald-500/35 bg-emerald-500/12 text-emerald-200 shadow-[0_0_16px_-6px_rgba(16,185,129,0.45)]',
    rose: 'border-rose-500/35 bg-rose-500/12 text-rose-200 shadow-[0_0_16px_-6px_rgba(244,63,94,0.45)]',
    amber: 'border-amber-500/35 bg-amber-500/12 text-amber-200 shadow-[0_0_16px_-6px_rgba(245,158,11,0.45)]',
    sky: 'border-sky-500/35 bg-sky-500/12 text-sky-200 shadow-[0_0_16px_-6px_rgba(56,189,248,0.45)]',
    neutral: 'border-white/12 bg-white/[0.06] text-zinc-200',
  }[badgeTone];

  const maxVal = sparkline && sparkline.length > 0 ? Math.max(...sparkline, 1) : 1;

  return (
    <SurfaceCard warm={warm} tilt3d className="group flex flex-col justify-between gap-4 min-w-0">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-zinc-400">{title}</p>
          <p className="mt-2 text-xl xl:text-[22px] 2xl:text-[25px] font-bold tracking-tight text-white fs-tabular leading-snug break-words">
            {value}
          </p>
        </div>
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-white/15 bg-white/[0.06] text-orange-400 shadow-[inset_0_1px_0_rgba(255,255,255,0.12)] transition-transform duration-200 group-hover:scale-110 group-hover:border-orange-500/40">
          {icon ?? <Sparkles className="h-4 w-4" />}
        </div>
      </div>

      <div className="flex items-end justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {badge && (
            <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${toneCls}`}>
              {badge}
            </span>
          )}
          <span className="text-xs text-zinc-300/90 leading-snug">{subtitle}</span>
        </div>

        {sparkline && sparkline.length > 1 && (
          <div className="flex h-7 items-end gap-0.5 shrink-0" aria-hidden="true">
            {sparkline.slice(-10).map((v, idx) => {
              const h = Math.max(15, Math.round((Math.max(0, v) / maxVal) * 100));
              return (
                <span
                  key={idx}
                  style={{ height: `${h}%` }}
                  className={`w-1 rounded-full transition-all duration-300 ${
                    idx === sparkline.slice(-10).length - 1
                      ? 'bg-gradient-to-t from-orange-600 to-amber-400 shadow-[0_0_8px_rgba(249,115,22,0.6)]'
                      : 'bg-white/18 group-hover:bg-white/28'
                  }`}
                />
              );
            })}
          </div>
        )}
      </div>
    </SurfaceCard>
  );
}

export function StatusPill({
  label,
  tone = 'neutral',
}: {
  label: string;
  tone?: 'orange' | 'emerald' | 'rose' | 'amber' | 'sky' | 'neutral';
}) {
  const cls = {
    orange: 'border-orange-500/35 bg-orange-500/14 text-orange-200 shadow-[0_0_14px_-6px_rgba(249,115,22,0.5)]',
    emerald: 'border-emerald-500/35 bg-emerald-500/14 text-emerald-200 shadow-[0_0_14px_-6px_rgba(16,185,129,0.45)]',
    rose: 'border-rose-500/35 bg-rose-500/14 text-rose-200 shadow-[0_0_14px_-6px_rgba(244,63,94,0.45)]',
    amber: 'border-amber-500/35 bg-amber-500/14 text-amber-200 shadow-[0_0_14px_-6px_rgba(245,158,11,0.45)]',
    sky: 'border-sky-500/35 bg-sky-500/14 text-sky-200 shadow-[0_0_14px_-6px_rgba(56,189,248,0.45)]',
    neutral: 'border-white/12 bg-white/[0.06] text-zinc-200',
  }[tone];

  return (
    <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap backdrop-blur-sm ${cls}`}>
      {label}
    </span>
  );
}

export function LoadingPanel({ label = 'Loading ForeSight intelligence...' }: { label?: string }) {
  return (
    <SurfaceCard className="flex flex-col items-center justify-center gap-3 py-16 text-center">
      <div className="h-8 w-8 animate-spin rounded-full border-2 border-orange-500/30 border-t-orange-500 shadow-[0_0_16px_rgba(249,115,22,0.45)]" />
      <p className="text-sm text-zinc-300">{label}</p>
    </SurfaceCard>
  );
}

export function ErrorPanel({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <SurfaceCard className="border-rose-500/35 bg-rose-950/25 py-10 text-center">
      <p className="text-sm font-semibold text-rose-200">Unable to load ForeSight data</p>
      <p className="mt-1 text-xs text-zinc-300">{message}</p>
      {onRetry && (
        <div className="mt-4 flex justify-center">
          <PillButton variant="secondary" onClick={onRetry}>
            Retry Request
          </PillButton>
        </div>
      )}
    </SurfaceCard>
  );
}
