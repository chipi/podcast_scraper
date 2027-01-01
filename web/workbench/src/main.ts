import { createPinia } from 'pinia'
import * as Sentry from '@sentry/vue'
import { createApp } from 'vue'
/**
 * Self-hosted webfonts (#1619). These used to be `<link>`s to fonts.googleapis.com in
 * `index.html`, which made the app depend on a third-party CDN at runtime: with no internet there
 * were no fonts, every operator's browser announced itself to Google on each load, and the render
 * was blocked on a cross-origin round trip. In the offline e2e suite a slow CDN surfaced as
 * `downloadable font: download failed` on the console, failing every handoff row that asserts zero
 * console errors.
 *
 * Bundled via @fontsource, so the woff2 files ship with the app and the exact font version is
 * pinned in the lockfile — Google republishing a face cannot silently change our typography.
 * Latin subsets only, and only the weights `style.css` asks for, matching the old query string:
 * Inter 400/500/600/700 and JetBrains Mono 400/500. Both are OFL, so redistribution is fine.
 */
import '@fontsource/inter/latin-400.css'
import '@fontsource/inter/latin-500.css'
import '@fontsource/inter/latin-600.css'
import '@fontsource/inter/latin-700.css'
import '@fontsource/jetbrains-mono/latin-400.css'
import '@fontsource/jetbrains-mono/latin-500.css'
import './style.css'
import './knowledge/register'
import './modules/risks'
import './modules/assets'
import App from './App.vue'
import { applyPreset } from './theme/theme'
import { initAnalytics } from './lib/analytics'

applyPreset()

const app = createApp(App)

// Sentry init for the viewer — gated on a DSN, so the default behaviour (no DSN) stays a true
// no-op for dev / CI / any image whose container sets none. The deployed viewer takes its DSN at
// container start: nginx injects ``window.__PODCAST_SENTRY_DSN_VIEWER__`` from the container's
// ``PODCAST_SENTRY_DSN_VIEWER`` (see docker/workbench/default.conf.template), so one image serves
// every deployment and no DSN is baked by CI. ``VITE_SENTRY_DSN_VIEWER`` (a build-arg) still
// works for a local build that runs without that nginx.
//
// ``environment`` is RUNTIME-injected via nginx ``sub_filter`` (Item 1 /
// RFC-082 (not in this repository) follow-up) so ONE viewer image serves prod + preprod with the
// right Sentry env tag. nginx rewrites the served index.html on its way
// out, prepending a ``<script>`` that sets ``window.__PODCAST_ENV__``,
// ``window.__PODCAST_RELEASE__``, and optionally
// ``window.__PODCAST_DEFAULT_CORPUS_PATH__``. See
// docker/workbench/default.conf.template.
//
// See RFC-081 (not in this repository) §Layer 2 + issue #681. Pairs with the Python-side init
// in ``src/podcast_scraper/utils/sentry_init.py`` so api / pipeline /
// viewer all stream into separate Sentry projects with
// ``component=`` tags on each event.
//
// NO LITERAL DSN (operator, 2026-10-03) — the same fix the player's main.ts and the server's
// sentry_init.py got. This used to fall back, in ``vite dev``, to a hardcoded ``operator-dev`` DSN
// at the tailnet host ``homelab``, which does not resolve from every machine and is refused on the
// homelab box itself. The DSN now comes from the environment only: the container's
// ``PODCAST_SENTRY_DSN_VIEWER`` when deployed (above) and ``VITE_SENTRY_DSN_VIEWER_DEV`` for the
// dev rung (a local .env).
// With neither set, error reporting is a true no-op. ``VITE_ANALYTICS_OFF=1`` (vitest +
// playwright) still keeps the dev rung off in tests.
const devSentryDsn =
  import.meta.env.DEV && import.meta.env.VITE_ANALYTICS_OFF !== '1'
    ? (import.meta.env.VITE_SENTRY_DSN_VIEWER_DEV as string | undefined) || undefined
    : undefined
const runtimeEnv = window as Window & {
  __PODCAST_ENV__?: string
  __PODCAST_RELEASE__?: string
  __PODCAST_SENTRY_DSN_VIEWER__?: string
}
const SENTRY_DSN_VIEWER =
  runtimeEnv.__PODCAST_SENTRY_DSN_VIEWER__ ||
  (import.meta.env.VITE_SENTRY_DSN_VIEWER as string | undefined) ||
  devSentryDsn
if (SENTRY_DSN_VIEWER) {
  const w = runtimeEnv
  const sentryEnvironment = w.__PODCAST_ENV__ || (import.meta.env.DEV ? 'dev' : 'prod')
  // Dev events name the branch they came from (the dev telemetry contract); prod events never do.
  const worktreeTag =
    sentryEnvironment === 'dev' && __VIEWER_WORKTREE__ ? { worktree: __VIEWER_WORKTREE__ } : {}
  Sentry.init({
    app,
    dsn: SENTRY_DSN_VIEWER,
    environment: sentryEnvironment,
    release: w.__PODCAST_RELEASE__ || (import.meta.env.VITE_PODCAST_RELEASE as string) || undefined,
    // Keep PII off by default.
    sendDefaultPii: false,
    // Conservative tracing rate — viewer is bursty (graph re-renders,
    // explore queries) and the free tier has 10k transactions/mo.
    tracesSampleRate: 0.1,
    // Tag every event so the api / pipeline / viewer streams stay
    // separable in the Sentry UI.
    initialScope: {
      tags: { component: 'viewer', ...worktreeTag },
    },
  })
}

app.use(createPinia())

// USERPREFS-1 — kick off cross-device preference hydration before mount so
// stores that check `useUserPreferencesStore().get(...)` at init time see
// the server-supplied values (falls through to localStorage / local defaults
// silently when the user isn't authenticated or the network is unavailable).
// Fire-and-forget: mount doesn't wait on the hydrate to avoid delaying first
// paint; consuming stores react when the promise resolves.
void (async () => {
  const { useUserPreferencesStore } = await import('./stores/userPreferences')
  await useUserPreferencesStore().hydrate()
})()

// Umami analytics — cookieless page + custom-event tracking (replaces PostHog
// Cloud, 2026-07-24). Injects the tracking script once when enabled; a no-op
// for fork / non-dev builds with no env. Vue errors are captured by the
// @sentry/vue integration installed by Sentry.init({ app }) above, so no
// custom errorHandler wrapper is needed anymore.
initAnalytics()

app.mount('#app')
