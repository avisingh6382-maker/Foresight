import { useEffect } from 'react';

/**
 * Updates CSS custom properties `--cursor-x` and `--cursor-y` at 60fps via rAF
 * without triggering React re-renders, driving the interactive ambient spotlight
 * and masked architectural dot-matrix grid behind the glassmorphic UI.
 */
export function CursorAura() {
  useEffect(() => {
    let rafId = 0;
    let nextX = window.innerWidth * 0.5;
    let nextY = window.innerHeight * 0.25;

    const commit = () => {
      rafId = 0;
      document.documentElement.style.setProperty('--cursor-x', `${nextX}px`);
      document.documentElement.style.setProperty('--cursor-y', `${nextY}px`);
    };

    const handleMove = (e: PointerEvent) => {
      nextX = e.clientX;
      nextY = e.clientY;
      if (!rafId) {
        rafId = window.requestAnimationFrame(commit);
      }
    };

    window.addEventListener('pointermove', handleMove, { passive: true });
    return () => {
      window.removeEventListener('pointermove', handleMove);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden" aria-hidden="true">
      <div className="fs-cursor-aura absolute inset-0" />
      <div className="fs-cursor-grid absolute inset-0 opacity-75" />
    </div>
  );
}
