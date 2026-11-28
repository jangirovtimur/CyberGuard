/**
 * main.js — CyberGuard
 * Shared utilities used across all pages.
 */

/* ── Shared error helpers ─────────────────────────────────────────────────── */
function showInlineError(container, message) {
  container.innerHTML = `
    <div class="alert alert--error" style="margin-top:12px;">
      <span class="alert__icon">✕</span>
      <span>${escapeHtml(message)}</span>
    </div>`;
}

/* ── HTML escaping (security: never inject raw user input) ───────────────── */
function escapeHtml(str) {
  const div = document.createElement('div');
  div.appendChild(document.createTextNode(String(str)));
  return div.innerHTML;
}

/* ── Animate counter on page load ────────────────────────────────────────── */
function animateCounter(el, target, duration = 800) {
  if (!el) return;
  const start = performance.now();
  const from = 0;
  function step(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);  // ease-out cubic
    el.textContent = Math.round(from + (target - from) * eased);
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

/* ── Animate all .kpi-card__value counters on page load ─────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.kpi-card__value').forEach(el => {
    const val = parseFloat(el.textContent.replace('%', ''));
    if (!isNaN(val) && val > 0 && !el.textContent.includes('%')) {
      animateCounter(el, val, 700);
    }
  });
});
