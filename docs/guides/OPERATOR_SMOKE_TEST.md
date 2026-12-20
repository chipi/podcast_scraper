# Run the operator host's post-deploy smoke test

This page shows how to run the live smoke test against a deployed operator host (the Workbench
served with `PODCAST_SERVE_OPERATOR_PUBLIC`) and how to wire it into a deploy. It is for whoever
deploys that host. The specs are in this repository; the deploy pipeline that runs them is not.

## What the smoke checks

Two Playwright specs under `web/workbench/e2e/live/`, run by `playwright.live.config.ts` on
desktop Chromium against `LIVE_BASE_URL`:

| Spec | Signed in as | Checks |
| --- | --- | --- |
| `smoke.live.spec.ts` | nobody | the coming-soon gate holds for the public; a preview user reaches the login wall; the sign-in entry point answers 307 to Google with the HTTPS operator callback; `/api/health` is green |
| `account.live.spec.ts` | a creator | `/api/app/me` returns 200 with role `creator` or `admin`; a slice of the creator read routes returns 200 (`/api/app/me`, `/api/corpus/digest`, `/api/corpus/coverage`, `/api/corpus/stats`, `/api/index/stats`, `/api/corpus/persons/top`); `/api/app/admin/users` returns 403 for the creator; a creator session boots the viewer, not the login wall |

The operator surface is read-only on this posture, so the smoke asserts reads and the role
boundary, not writes. `index_rebuild` and `ops` are not mounted on it.

**No admin session is minted.** A CI secret that can read the user-management plane
(`/api/app/admin/users` returns user emails) adds risk for no gain: a creator token already
proves the surface works and that the admin boundary holds. Coverage of the admin screens
belongs in the stack test, with the mock login provider.

## Who can read what

Roles are totally ordered, `listener < creator < admin` (`server/app_roles.py`):

- `listener`: the listener app only; 403 on operator routes.
- `creator`: the Workbench's digest, library and graph.
- `admin`: everything a creator has, plus the dashboard, operations, configuration and user
  management.

On the operator posture the read routes (`_OPERATOR_PUBLIC_READ_ROUTES`) are mounted with
`require_viewer_access`, so they need at least `creator`.

## Set up the test account (once per deployment)

The authed spec mints its own session token with the deployment's session secret, the same way
the server signs one (`app_sessions.sign`), so it needs one real creator account.

1. Create a dedicated Google account alias for the smoke, sign in with it once, and have an
   admin grant it `creator` in user management.
2. Find the account's stored user id: the opaque `u_…` value `/api/app/me` returns while signed in
   as it. Use the stored id, never the email.
3. Set it as a repository variable of the deploy pipeline, for example
   `gh variable set OPERATOR_SMOKE_CREATOR_USER_ID --body '<the u_ id>'`.

The operator host must sign sessions with the same secret the smoke uses
(`PLAYER_APP_SESSION_SECRET`, set as the host's `APP_SESSION_SECRET`).

## Run it

From `web/workbench`:

```bash
npm ci
npx playwright install --with-deps chromium
LIVE_BASE_URL=https://<operator host> \
OPERATOR_PREVIEW_USER=<gate user> OPERATOR_PREVIEW_PASS=<gate password> \
PLAYER_APP_SESSION_SECRET=<session secret> \
OPERATOR_SMOKE_CREATOR_USER_ID=<the u_ id> \
npm run test:e2e:live
```

| Variable | Needed by | Meaning |
| --- | --- | --- |
| `LIVE_BASE_URL` | both specs | the operator host's origin |
| `OPERATOR_PREVIEW_USER`, `OPERATOR_PREVIEW_PASS` | both specs | the coming-soon gate's basic-auth user and password; `PLAYER_PREVIEW_PASS` is accepted in place of the password |
| `PLAYER_APP_SESSION_SECRET` | `account.live.spec.ts` | the secret that signs sessions |
| `OPERATOR_SMOKE_CREATOR_USER_ID` | `account.live.spec.ts` | the stored id of the creator account |

A spec whose variables are missing is skipped, not failed. Set every variable in a deploy, or
the authed half never runs.

## Wire it into a deploy

Run the smoke as a gating step after a successful deploy of the operator host:

- the commands under [Run it](#run-it), with the variables from the deploy's secrets and variables;
- alert on failure and keep the Playwright report as an artifact;
- treat a red smoke as a failed deploy.

Run it on every path that deploys the operator host, including a deploy started from a wider
release, not only a standalone one.

## Not covered

- **Writes:** the posture is read-only, so no write round-trip is tested.
- **Admin screens:** no admin session is minted (above).
- **Heavy routes:** binary, media and search routes are left out to keep the smoke fast.
- **A desktop or mobile app shell:** the operator surface is a web page only.
