"""The settings of reference knowledge a person may change, as data in the database.

A setting has a name, a kind (a number, a whole number, yes or no, or a text), the bounds it must
stay in, and a default. ``knowledge_settings.yaml`` beside this module declares the platform's own,
and a module declares its own in a file it names: together they are the seed. The database
(``knowledge_settings``) holds each with its value, which is what the platform reads
(:func:`value`). A person sets a value by command; what a person set stays through a fill,
and ``reset`` gives it back to the default. Only the settings declared here exist: code reads each
by its name.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from sqlalchemy import func, insert, select, update
from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

PLATFORM = "the platform"
KINDS = ("number", "whole", "yes_no", "text")
Value = Union[int, float, bool, str]


class SettingError(ValueError):
    """A setting or a value for one is not usable, and why."""


@dataclass(frozen=True)
class Setting:
    """One setting as it is declared."""

    name: str
    kind: str
    default: Value
    about: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None

    def checked(self, value: Any) -> Value:
        """``value`` as this setting takes it; refused where it is not of its kind or out of its
        bounds. A text as a command gives it is read as the kind says."""
        if isinstance(value, str) and self.kind != "text":
            said = value.strip().lower()
            try:
                if self.kind == "yes_no":
                    value = {"yes": True, "true": True, "no": False, "false": False}[said]
                else:
                    value = int(said) if self.kind == "whole" else float(said)
            except (KeyError, ValueError) as exc:
                raise SettingError(
                    f"{self.name} takes a {_WORDS[self.kind]}, not {value!r}"
                ) from exc
        right = {
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "whole": isinstance(value, int) and not isinstance(value, bool),
            "yes_no": isinstance(value, bool),
            "text": isinstance(value, str),
        }[self.kind]
        if not right:
            raise SettingError(f"{self.name} takes a {_WORDS[self.kind]}, not {value!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise SettingError(f"{self.name} takes a {_WORDS[self.kind]}, not {value!r}")
            low, high = self.minimum, self.maximum
            if (low is not None and value < low) or (high is not None and value > high):
                raise SettingError(f"{self.name} is between {low} and {high}, not {value}")
        return value  # type: ignore[no-any-return]


_WORDS = {"number": "number", "whole": "whole number", "yes_no": "yes or no", "text": "text"}
#: The extensions the settings were read for, held themselves, and the settings.
_declared: Optional[tuple[tuple[Any, ...], dict[str, Setting]]] = None


def declared() -> dict[str, Setting]:
    """Every setting there is, by name: the platform's own, and those the installed modules
    declare."""
    global _declared
    from podcast_scraper.extensions import load_extensions

    installed = tuple(load_extensions())
    kept = _declared
    if (
        kept is not None
        and len(kept[0]) == len(installed)
        and all(a is b for a, b in zip(kept[0], installed))
    ):
        return kept[1]
    own = resources.files("podcast_scraper").joinpath("knowledge_settings.yaml")
    texts = [own.read_text("utf-8")]
    for extension in sorted(installed, key=lambda e: e.name):
        texts += [Path(p).read_text("utf-8") for p in getattr(extension, "settings", ())]
    found: dict[str, Setting] = {}
    for text in texts:
        for row in yaml.safe_load(text)["settings"]:
            one = Setting(**row)
            if one.kind not in KINDS or one.name in found:
                raise SettingError(f"setting {one.name!r} is declared twice or has no kind")
            one.checked(one.default)
            found[one.name] = one
    _declared = (installed, found)
    return found


def _of(name: str) -> Setting:
    found = declared().get(name)
    if found is None:
        raise SettingError(
            f"no setting is named {name!r}: there are {', '.join(sorted(declared()))}"
        )
    return found


# --- In the database: what the platform reads. ---

KEEP_SECONDS = 30.0
#: When they were read, the values by name, and whether the database gave them.
_kept: Optional[tuple[float, dict[str, Value], bool]] = None


def stored(conn: Connection) -> dict[str, tuple[Value, str]]:
    """``name -> (value, who set it)`` of every setting the database holds."""
    from podcast_scraper.db.schema import knowledge_settings as t

    return {n: (v, by) for n, v, by in conn.execute(select(t.c.name, t.c.value, t.c.set_by))}


def _alone(conn: Connection) -> None:
    from podcast_scraper.db import knowledge_store

    knowledge_store.lock_writes(conn)


def ensure(conn: Connection) -> list[str]:
    """Fill the database from the declared settings: the names that were written. One the
    database lacks gets its default; one the platform set follows a default that a build
    changed; what a person set stays, unless it no longer fits the setting's bounds, and then it
    goes back to the default and is named."""
    from podcast_scraper.db.schema import knowledge_settings as t

    def todo() -> list[tuple[str, Setting, str]]:
        have, out = stored(conn), []
        for name, setting in declared().items():
            held = have.get(name)
            if held is None:
                out.append((name, setting, "insert"))
            elif held[1] == PLATFORM and held[0] != setting.default:
                out.append((name, setting, "update"))
            elif held[1] != PLATFORM:
                try:
                    setting.checked(held[0])
                except SettingError:
                    out.append((name, setting, "update"))
        return out

    if not todo():
        return []
    # Looked at again once nobody else writes: a person may have set one meanwhile.
    _alone(conn)
    work = todo()
    for name, setting, how in work:
        values = {"value": setting.default, "about": setting.about, "set_by": PLATFORM}
        if how == "insert":
            conn.execute(insert(t).values(name=name, **values))
        else:
            conn.execute(update(t).where(t.c.name == name).values(**values, set_at=func.now()))
    forget()
    return [name for name, _s, _h in work]


def set_value(conn: Connection, name: str, value: Any, *, by: str) -> Value:
    """A person sets a setting; the value as it was taken. It stays through a fill."""
    from podcast_scraper.db.schema import knowledge_settings as t

    setting = _of(name)
    taken = setting.checked(value)
    _alone(conn)
    done = conn.execute(
        update(t).where(t.c.name == name).values(value=taken, set_by=by, set_at=func.now())
    )
    if not done.rowcount:
        conn.execute(insert(t).values(name=name, value=taken, about=setting.about, set_by=by))
    forget()
    return taken


def reset(conn: Connection, name: str) -> Value:
    """Give a setting back to its default, which it follows from then on; the default."""
    from podcast_scraper.db.schema import knowledge_settings as t

    setting = _of(name)
    _alone(conn)
    done = conn.execute(
        update(t)
        .where(t.c.name == name)
        .values(value=setting.default, set_by=PLATFORM, set_at=func.now())
    )
    if not done.rowcount:
        conn.execute(
            insert(t).values(name=name, value=setting.default, about=setting.about, set_by=PLATFORM)
        )
    forget()
    return setting.default


def forget() -> None:
    """Read the settings again at the next question: after a change, and between tests."""
    global _kept
    _kept = None


def _from_database() -> Optional[dict[str, Value]]:
    from podcast_scraper.db import engines

    for opened in (engines.corpus_ro_engine, engines.pipeline_rw_engine):
        try:
            engine = opened()
        except engines.DatabaseNotConfigured:
            continue
        with engines.read_connection(engine) as conn:
            found = {name: held[0] for name, held in stored(conn).items()}
        return found or None
    return None


def value(name: str) -> Value:
    """What the setting is: as the database holds it; for a process with no database, an
    installation that was not filled yet, or a value that no longer fits its setting, the
    default. A database that is there and cannot be read keeps the values it gave last."""
    global _kept
    setting = _of(name)
    now = time.monotonic()
    had = _kept
    if had is None or now - had[0] >= KEEP_SECONDS:
        try:
            found = _from_database()
        except Exception as exc:  # noqa: BLE001 - a reader goes on with what it has
            why = (str(exc) or type(exc).__name__).splitlines()[0]
            logger.warning("settings: not read from the database (%s)", why)
            found = had[1] if had is not None and had[2] else None
            had = (now, found or {}, bool(found))
        else:
            had = (now, found or {}, found is not None)
        _kept = had
    held = had[1].get(name)
    if held is None:
        return setting.default
    try:
        return setting.checked(held)
    except SettingError:
        return setting.default
