# ADR-189: An account's plan is separate from its role

- **Status**: Accepted (the operator, 2026-12-24); batch 5, not yet deployed
- **Date**: 2026-12-24
- **Authors**: Marko Dragoljevic
- **Related RFCs**: Player RFC-142 (free and premium plans; the origin of this decision)
- **Related PRDs**: Player PRD-050
- **Related ADRs**: [ADR-169](ADR-169-the-database-is-the-source-of-truth.md),
  [ADR-172](ADR-172-module-migration-histories-and-readiness.md),
  [ADR-176](ADR-176-extension-seams-for-the-split.md)

## Context & Problem Statement

An account had only a role: `listener`, `creator` or `admin` (`server/app_roles.py`). The Player
needs free and premium listeners. The operator must be able to switch one account, and to choose
which features a free account gets.

## Decision

1. **The plan is its own column, `users.plan`: `free` or `premium`.** It is not a fourth role. The
   role answers "what may this account administer". The plan answers "what does this account get".
2. **Only an admin is always premium** (`app_plans.effective_plan`). A creator has the plan stored
   on it. No sign-in path changes the plan of an existing account.
3. **A missing plan reads premium.** The column is `NOT NULL DEFAULT 'premium'`, so every existing
   row is premium with no data fix, and code that does not write the column gets premium. A file
   profile with no plan, or an unknown one, is imported as premium.
4. **What a free account gets is one row per plane, `plan_policy`:** `free_features` and
   `default_plan`. A new account takes `default_plan`. With no row, the free plan has nothing and
   new accounts are premium. The row is read per request and never cached.
5. **A granted feature id applies only if the running process knows it.** The installed extensions
   declare the features (`Extension.plan_features`: id, label, requires). A free account has a
   feature when it is in that catalogue, the row grants it, and everything it requires is granted
   too. A mistyped grant applies nowhere. The row keeps an id it does not know. A failed read
   gives a free account nothing.
6. **The controls are on the Player side.** Listener accounts are on the Player plane. Studio's
   admin runs on the operator plane and cannot reach them. So the controls are a command and the
   Player-side admin API, not Studio UI:
   - `python -m podcast_scraper.server.app_users_cli --data-dir <dir>` with
     `set-plan <user_id> free|premium`, or `plan-policy show|grant|revoke|default`.
   - `PATCH /api/app/admin/users/{id}` with `plan`.
   - `GET` and `PUT /api/app/admin/plan-policy`.
7. **Concurrent grants, revokes and default changes all land.** `grant`, `revoke` and `default`
   change the row under a lock in one transaction. `PUT` replaces the whole policy, so there the
   later write wins.
8. **Changes are audited** (`admin.user.plan`, `admin.plan_policy.replace`). A policy entry records
   the policy before and after. An account plan entry records the new plan, and is written only
   when the plan changes. `admin.user.create` records the plan the account got.

## Rationale

- Authorisation and entitlement change for different reasons. A paying listener gains no access to
  the admin tools, and a creator's access says nothing about what the creator pays for.
- A premium default makes the column additive: nobody loses a feature until someone says so.
- The catalogue check gives one answer across processes. A process without the Player's extension
  does not know what a feature requires, so it must not allow what the API process refuses.

## Alternatives Considered

1. **A `free` role beside `listener`, `creator` and `admin`**: rejected. It mixes authorisation
   with entitlement. Roles are ranked, and every role check would have to learn the new one.
2. **Per-user feature flags only**: rejected. There is no single switch for "the free plan", and
   no default for new accounts.
3. **The plan in the identity provider or in token claims**: rejected. A plan change would wait for
   the token to expire, and one account has several sign-in tokens.

## Consequences

- **Positive:** one account can be switched without touching its role. A change to the policy
  applies on the next request.
- **Negative:**
  - Deleting an account and signing up again gives the default plan.
  - The same address through another sign-in provider is a separate account, with the default plan.
  - An address on the admin list (`APP_ADMIN_EMAILS`) is made admin when it signs in, and from then
    on reads premium.
  - If the policy cannot be read when an account is created, the account gets premium and an ERROR
    is logged. This direction has to be decided again before `free` is the default for open sign-up.
  - Downgrading the migration drops plans set by hand.
- **Neutral:**
  - Enforcement is not part of this change. The Player server and apps enforce their features, and
    Common gates connected agents. No code in `src/` calls `plan_off` or `plan_allows` outside
    `app_plans.py`.
  - Which features the free plan holds is not decided here. The default is none.
  - Migration `0004_plans` must be applied before code that reads the column is deployed.

A review found one fault, now fixed: creating an account record again for an existing identity
wrote the new default over its stored plan. `app_user_store.create_user` now leaves the plan out of
the update. The test is `test_create_user_again_leaves_the_plan_alone` in
`tests/unit/podcast_scraper/server/test_app_user_store.py`.

## Implementation Notes

- **Migration:** `src/podcast_scraper/db/migrations/versions/0004_plans.py` (`users.plan`,
  `plan_policy`).
- **Modules:** `server/app_plans.py` (effective plan, feature check), `server/app_plan_store.py`
  (the policy row), `server/app_user_store.py`, `server/app_users_cli.py`,
  `server/routes/app_admin.py`. `GET /api/app/me` returns the effective plan
  (`server/routes/app_auth.py`).
- **Tests:** `tests/unit/podcast_scraper/db/test_db_plans.py`,
  `tests/unit/podcast_scraper/server/test_app_plans.py`, `test_app_plan_store.py` and
  `test_app_users_cli.py`; `tests/integration/server/test_app_plan_api.py` and
  `test_app_admin_plan_policy.py`.

## References

- Player RFC-142 and PRD-050
- [HTTP API](../api/HTTP_API.md)
