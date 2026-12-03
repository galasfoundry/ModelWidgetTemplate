"""Placeholder bottom-up tree for the Videos page.

The lanes view stays the default. ``/videos?view=tree`` reads
``config/video_tree_preview.json`` and overlays the real downloaded state
for the live roots (Fundamentals 001–004) from the same episode cards the lanes use
(:func:`firstbook.branches.list_episodes`). Watched state uses the same
ids the lanes store in the browser (``watch_id``). Pass those ids into
:func:`build_tree` when you have them; the page itself learns them from
``localStorage`` because the server never sees that list.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote, urlencode

from firstbook import branches
from firstbook.library import VIDEOS_CATALOG_PATH

TREE_PATH = VIDEOS_CATALOG_PATH.parent / "video_tree_preview.json"
PLANNED_LABEL = "Placeholder \u2013 not filmed yet"
PLACEHOLDER_DURATION = "~2 min"

_PAPER = "#f3efe6"
_INK = "#1e1a16"
_GREEN = "#1f6b4a"
_WASH = "#e5f2eb"
_WATER = "#7aa0b8"
_OCHRE = "#c4a15a"
_CLAY = "#b5523a"
_NIGHT = "#2c3338"
_CARD = "#fffdf8"


def _svg(inner: str) -> str:
    """One flat-vector still in the paper / ink / accent palette."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 90" aria-hidden="true">'
        f'<rect width="160" height="90" fill="{_PAPER}"/>'
        f'<rect y="64" width="160" height="26" fill="{_WASH}"/>'
        f"{inner}</svg>"
    )


# Placeholder thumbnails. They are drawings, not frames from a film.
MOTIFS: dict[str, str] = {
    "stream": _svg(
        f'<path d="M16 66 L52 36 L86 66 Z" fill="{_GREEN}"/>'
        f'<path d="M70 66 L112 30 L150 66 Z" fill="{_GREEN}" opacity="0.8"/>'
        f'<path d="M8 70 C36 60 48 76 74 64 C100 52 118 74 152 58" fill="none" stroke="{_WATER}" stroke-width="4" stroke-linecap="round"/>'
        f'<circle cx="28" cy="24" r="8" fill="{_OCHRE}"/>'
    ),
    "watts": _svg(
        f'<rect x="28" y="28" width="18" height="32" rx="2" fill="{_OCHRE}"/>'
        f'<rect x="54" y="18" width="18" height="42" rx="2" fill="{_GREEN}"/>'
        f'<rect x="80" y="36" width="18" height="24" rx="2" fill="{_WATER}"/>'
        f'<path d="M112 50 a16 16 0 1 0 -8 -14" fill="none" stroke="{_INK}" stroke-width="3" stroke-linecap="round"/>'
        f'<path d="M108 28 v10 h8" fill="none" stroke="{_INK}" stroke-width="3" stroke-linecap="round"/>'
    ),
    "ohms": _svg(
        f'<path d="M18 48 H48 L58 34 L70 62 L82 34 L94 62 L104 48 H142" fill="none" stroke="{_INK}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="36" cy="48" r="5" fill="{_CLAY}"/>'
        f'<circle cx="124" cy="48" r="5" fill="{_GREEN}"/>'
    ),
    "fire": _svg(
        f'<path d="M80 70 L36 70 L58 28 Z" fill="none" stroke="{_CLAY}" stroke-width="3"/>'
        f'<path d="M80 62 C80 62 68 50 72 40 C74 48 78 46 80 36 C84 46 88 44 86 52 C94 48 90 62 80 62 Z" fill="{_OCHRE}"/>'
        f'<path d="M80 62 C80 62 74 54 78 48 C82 54 84 52 80 62 Z" fill="{_CLAY}"/>'
    ),
    "heat": _svg(
        f'<path d="M46 66 V40 H114 V66" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M40 40 L80 22 L120 40" fill="none" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M58 58 H70 M90 58 H102 M58 50 H70" stroke="{_OCHRE}" stroke-width="3" stroke-linecap="round"/>'
    ),
    "water": _svg(
        f'<path d="M80 16 C80 16 52 46 52 60 a28 28 0 0 0 56 0 C108 46 80 16 80 16 Z" fill="{_WATER}"/>'
        f'<path d="M70 58 a12 16 0 0 0 16 8" fill="none" stroke="{_CARD}" stroke-width="3" stroke-linecap="round"/>'
    ),
    "power": _svg(
        f'<rect x="24" y="32" width="36" height="24" rx="3" fill="{_NIGHT}"/>'
        f'<rect x="60" y="40" width="8" height="8" fill="{_OCHRE}"/>'
        f'<path d="M68 44 H96" stroke="{_GREEN}" stroke-width="3"/>'
        f'<path d="M104 66 V38 H136 V66" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M98 38 L120 24 L142 38" fill="none" stroke="{_INK}" stroke-width="2"/>'
    ),
    "food": _svg(
        f'<path d="M36 48 h40 a20 14 0 0 1 0 16 H36 a8 8 0 0 1 0 -16 Z" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M48 48 C50 36 62 36 64 48" fill="none" stroke="{_GREEN}" stroke-width="3"/>'
        f'<path d="M108 66 V34" stroke="{_OCHRE}" stroke-width="3"/>'
        f'<circle cx="108" cy="28" r="8" fill="{_OCHRE}"/>'
        f'<path d="M108 18 V14" stroke="{_CLAY}" stroke-width="2"/>'
    ),
    "pipe": _svg(
        f'<path d="M18 28 H70 L118 58 H146" fill="none" stroke="{_WATER}" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<path d="M18 28 H70 L118 58 H146" fill="none" stroke="{_INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="28" cy="28" r="4" fill="{_OCHRE}"/>'
    ),
    "battery": _svg(
        f'<rect x="40" y="28" width="70" height="36" rx="4" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<rect x="110" y="38" width="8" height="16" rx="1" fill="{_INK}"/>'
        f'<rect x="48" y="34" width="28" height="24" fill="{_GREEN}"/>'
        f'<path d="M86 46 H100 M93 39 V53" stroke="{_INK}" stroke-width="2"/>'
    ),
    "stove": _svg(
        f'<rect x="48" y="34" width="64" height="32" rx="2" fill="{_NIGHT}"/>'
        f'<rect x="70" y="22" width="12" height="14" fill="{_INK}"/>'
        f'<circle cx="68" cy="50" r="4" fill="{_OCHRE}"/>'
        f'<path d="M92 44 h12" stroke="{_CLAY}" stroke-width="3" stroke-linecap="round"/>'
    ),
    "filter": _svg(
        f'<path d="M48 22 H112 L96 70 H64 Z" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M54 36 H106" stroke="{_WATER}" stroke-width="6"/>'
        f'<path d="M58 48 H102" stroke="{_OCHRE}" stroke-width="6"/>'
        f'<path d="M62 60 H98" stroke="{_NIGHT}" stroke-width="6"/>'
    ),
    "stator": _svg(
        f'<circle cx="80" cy="46" r="26" fill="none" stroke="{_INK}" stroke-width="3"/>'
        f'<circle cx="80" cy="46" r="8" fill="{_OCHRE}"/>'
        f'<rect x="74" y="18" width="12" height="10" rx="1" fill="{_CLAY}"/>'
        f'<rect x="74" y="64" width="12" height="10" rx="1" fill="{_CLAY}"/>'
        f'<rect x="50" y="40" width="10" height="12" rx="1" fill="{_GREEN}"/>'
        f'<rect x="100" y="40" width="10" height="12" rx="1" fill="{_GREEN}"/>'
    ),
    "dish": _svg(
        f'<ellipse cx="78" cy="48" rx="36" ry="14" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<ellipse cx="78" cy="48" rx="14" ry="5" fill="{_WATER}"/>'
        f'<path d="M78 34 V22" stroke="{_INK}" stroke-width="2"/>'
        f'<circle cx="78" cy="20" r="3" fill="{_OCHRE}"/>'
        f'<path d="M118 70 H136" stroke="{_GREEN}" stroke-width="3" stroke-linecap="round"/>'
    ),
    "coil": _svg(
        f'<ellipse cx="80" cy="48" rx="34" ry="34" fill="none" stroke="{_OCHRE}" stroke-width="4"/>'
        f'<ellipse cx="80" cy="48" rx="22" ry="22" fill="none" stroke="{_CLAY}" stroke-width="4"/>'
        f'<ellipse cx="80" cy="48" rx="10" ry="10" fill="none" stroke="{_GREEN}" stroke-width="4"/>'
    ),
    "lamp": _svg(
        f'<path d="M80 66 V48" stroke="{_INK}" stroke-width="3"/>'
        f'<path d="M64 66 H96" stroke="{_INK}" stroke-width="3" stroke-linecap="round"/>'
        f'<circle cx="80" cy="34" r="14" fill="{_OCHRE}"/>'
        f'<path d="M80 16 V12 M64 22 L60 16 M96 22 L100 16" stroke="{_OCHRE}" stroke-width="2" stroke-linecap="round"/>'
    ),
    "salvage": _svg(
        f'<rect x="36" y="36" width="44" height="30" rx="2" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M48 36 V28 H68 V36" fill="none" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M96 58 l22 -22" stroke="{_NIGHT}" stroke-width="4" stroke-linecap="round"/>'
        f'<circle cx="122" cy="32" r="6" fill="{_OCHRE}"/>'
    ),
    "wire": _svg(
        f'<path d="M28 60 C48 28 60 28 80 48 C100 68 112 28 136 36" fill="none" stroke="{_OCHRE}" stroke-width="4" stroke-linecap="round"/>'
        f'<rect x="22" y="28" width="28" height="20" rx="2" fill="{_NIGHT}"/>'
    ),
    "magnet": _svg(
        f'<path d="M48 28 h18 v28 a14 14 0 0 0 28 0 V28 h18 v28 a32 32 0 0 1 -64 0 Z" fill="{_CLAY}"/>'
        f'<rect x="48" y="24" width="18" height="10" fill="{_NIGHT}"/>'
        f'<rect x="94" y="24" width="18" height="10" fill="{_GREEN}"/>'
    ),
    "pump": _svg(
        f'<circle cx="70" cy="46" r="22" fill="{_CARD}" stroke="{_WATER}" stroke-width="4"/>'
        f'<path d="M70 46 L84 34" stroke="{_INK}" stroke-width="3" stroke-linecap="round"/>'
        f'<rect x="92" y="38" width="36" height="12" rx="2" fill="{_GREEN}"/>'
    ),
    "buck": _svg(
        f'<rect x="28" y="32" width="40" height="28" rx="3" fill="{_NIGHT}"/>'
        f'<rect x="92" y="36" width="40" height="20" rx="3" fill="{_GREEN}"/>'
        f'<path d="M68 46 H92" stroke="{_OCHRE}" stroke-width="3"/>'
        f'<path d="M84 40 l8 6 l-8 6" fill="none" stroke="{_OCHRE}" stroke-width="2"/>'
    ),
    "inverter": _svg(
        f'<rect x="36" y="28" width="88" height="36" rx="3" fill="{_CARD}" stroke="{_INK}" stroke-width="2"/>'
        f'<path d="M52 46 c6 -12 10 12 16 0 c6 -12 10 12 16 0 c6 -12 10 12 16 0" fill="none" stroke="{_GREEN}" stroke-width="2"/>'
    ),
    "cells": _svg(
        f'<rect x="40" y="30" width="16" height="34" rx="6" fill="{_WATER}"/>'
        f'<rect x="62" y="30" width="16" height="34" rx="6" fill="{_GREEN}"/>'
        f'<rect x="84" y="30" width="16" height="34" rx="6" fill="{_OCHRE}"/>'
        f'<rect x="106" y="30" width="16" height="34" rx="6" fill="{_CLAY}"/>'
        f'<path d="M44 30 h8 v-4 h-8 z M66 30 h8 v-4 h-8 z M88 30 h8 v-4 h-8 z M110 30 h8 v-4 h-8 z" fill="{_INK}"/>'
    ),
}


def _empty_preview() -> dict:
    return {"version": 0, "roots": [], "branches": [], "skills": [], "devices": [], "parts": []}


def load_preview(path: Path | None = None) -> dict:
    """The preview document. A missing or broken file gives an empty tree."""
    file = Path(path or TREE_PATH)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_preview()
    if not isinstance(data, dict):
        return _empty_preview()
    return data


def flag(value: object) -> bool:
    """True for the query values that turn a switch on."""
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _clock(seconds: object) -> str:
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return ""
    total = int(round(float(seconds)))
    if total < 0:
        return ""
    return f"{total // 60}:{total % 60:02d}"


def _href(
    q: str,
    topic: str,
    *,
    view: str = "tree",
    skills: bool = False,
    skill: str = "",
    sourcing: str = "",
    open_id: str = "",
) -> str:
    params: list[tuple[str, str]] = []
    if q:
        params.append(("q", q))
    if topic:
        params.append(("topic", topic))
    if view:
        params.append(("view", view))
    if skills:
        params.append(("skills", "1"))
    if skill:
        params.append(("skill", skill))
    if sourcing == "branch":
        params.append(("sourcing", "branch"))
    if open_id:
        params.append(("open", open_id))
    if not params:
        return "/videos"
    return "/videos?" + urlencode(params)


def view_links(q: str = "", topic: str = "") -> dict:
    """Lanes and tree URLs for the layout toggle. Search terms are kept."""
    q = str(q or "")
    topic = str(topic or "")
    return {
        "lanes": _href(q, topic, view=""),
        "tree": _href(q, topic, view="tree"),
    }


def _rows(value: object) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _skill_catalog(preview: dict) -> list[dict]:
    catalog = []
    seen: set[str] = set()
    for row in _rows(preview.get("skills")):
        sid = str(row.get("id") or "").strip().lower()
        label = str(row.get("label") or "").strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        catalog.append({"id": sid, "label": label or sid})
    return catalog


def _skills_for(raw: object, by_id: dict[str, dict]) -> list[dict]:
    if not isinstance(raw, list):
        return []
    found = []
    seen: set[str] = set()
    for item in raw:
        sid = str(item or "").strip().lower()
        if not sid or sid in seen or sid not in by_id:
            continue
        seen.add(sid)
        found.append({"id": sid, "label": by_id[sid]["label"]})
    return found


def _join_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + ", and " + names[-1]


def _index_episodes(episodes: list[dict] | None) -> tuple[dict[str, dict], dict[str, dict]]:
    by_episode: dict[str, dict] = {}
    by_file: dict[str, dict] = {}
    for ep in episodes or []:
        if not isinstance(ep, dict):
            continue
        number = str(ep.get("episode") or "").strip()
        if number and number not in by_episode:
            by_episode[number] = ep
        file = str(ep.get("file") or "").strip()
        if file and file not in by_file:
            by_file[file] = ep
    return by_episode, by_file


def _blank_node(
    *,
    node_id: str,
    number: str,
    title: str,
    short: str,
    summary: str,
    branch_id: str,
    branch_title: str,
    kicker: str,
    motif: str,
    skills: list[dict],
    live: bool,
) -> dict:
    kind = "live" if live else "planned"
    return {
        "id": node_id,
        "number": number,
        "title": title or short or node_id,
        "short": short or title or node_id,
        "summary": summary,
        "branch_id": branch_id,
        "branch_title": branch_title,
        "kicker": kicker,
        "motif": motif if motif in MOTIFS else "salvage",
        "skills": skills,
        "skill_labels": [item["label"] for item in skills],
        "kind": kind,
        "live": live,
        "locked": not live,
        "downloaded": False,
        "watched": False,
        "watch_id": "",
        "watch_url": "",
        "file": "",
        "manifest_id": "",
        "duration_s": None if live else 120,
        "duration_label": "" if live else PLACEHOLDER_DURATION,
        "state_label": "" if live else PLANNED_LABEL,
        "parts": [],
        "sourcing_blurb": "",
        "prev_id": None,
        "next_id": None,
        "dim": False,
        "classes": "",
        "href": "",
    }


def _apply_live(node: dict, live: dict | None, watched: set[str]) -> None:
    """Copy downloaded / watched fields from one lanes episode card."""
    node["kind"] = "live"
    node["live"] = True
    node["locked"] = False
    if live is None:
        node["downloaded"] = False
        node["watched"] = False
        node["state_label"] = "Not downloaded"
        return
    file = str(live.get("file") or node.get("file") or "").strip()
    title = str(live.get("title") or "").strip()
    if title:
        node["title"] = title
    description = str(live.get("description") or "").strip()
    if description:
        node["summary"] = description
    if file:
        node["file"] = file
        node["watch_url"] = "/videos/watch/" + quote(file, safe="/")
    watch_id = str(live.get("watch_id") or "").strip()
    if not watch_id and file:
        watch_id = Path(file).stem
    node["watch_id"] = watch_id
    node["manifest_id"] = str(live.get("manifest_id") or watch_id)
    node["downloaded"] = bool(live.get("downloaded"))
    node["watched"] = bool(watch_id and watch_id in watched)
    duration = live.get("duration_s")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool):
        node["duration_s"] = duration
        label = str(live.get("duration_label") or "").strip() or _clock(duration)
        if label:
            node["duration_label"] = label
    node["state_label"] = "Downloaded" if node["downloaded"] else "Not downloaded"


def _link(seq: list[dict]) -> None:
    for index, node in enumerate(seq):
        node["prev_id"] = seq[index - 1]["id"] if index else None
        node["next_id"] = seq[index + 1]["id"] if index + 1 < len(seq) else None


def _classes(node: dict, open_id: str) -> str:
    bits = ["vt-node", "is-live" if node["live"] else "is-locked"]
    if node["downloaded"]:
        bits.append("is-downloaded")
    if node["watched"]:
        bits.append("is-watched")
    if node["dim"]:
        bits.append("is-dim")
    if open_id and node["id"] == open_id:
        bits.append("is-open")
    return " ".join(bits)


def _client_node(node: dict) -> dict:
    keys = (
        "id", "number", "title", "short", "summary", "kicker", "branch_title",
        "motif", "skill_labels", "kind", "locked", "downloaded", "watched",
        "watch_id", "watch_url", "duration_label", "state_label", "parts",
        "sourcing_blurb", "prev_id", "next_id", "href",
    )
    return {key: node[key] for key in keys}


def build_tree(
    preview: dict,
    episodes: list[dict] | None = None,
    *,
    watched: list | set | tuple | None = None,
    q: str = "",
    topic: str = "",
    skills: bool = False,
    skill: str = "",
    sourcing: str = "",
    open_id: str = "",
) -> dict:
    """Turn the preview plus lanes episode cards into the page model.

    ``episodes`` is the list :func:`firstbook.branches.list_episodes` returns.
    ``watched`` is a set of ``watch_id`` values, the same ids the lanes view
    keeps under ``firstbook.watched``.
    """
    preview = preview if isinstance(preview, dict) else _empty_preview()
    q = str(q or "")
    topic = str(topic or "")
    skill = str(skill or "").strip().lower()
    sourcing = "branch" if str(sourcing or "").strip().lower() == "branch" else "twigs"
    open_id = str(open_id or "").strip()
    catalog = _skill_catalog(preview)
    by_skill = {item["id"]: item for item in catalog}
    if skill not in by_skill:
        skill = ""
    skills_on = bool(skills or skill)
    watched_ids = {str(item) for item in (watched or []) if str(item or "").strip()}
    by_episode, by_file = _index_episodes(episodes)

    roots: list[dict] = []
    for row in _rows(preview.get("roots")):
        number = str(row.get("episode") or row.get("id") or "").strip()
        node_id = str(row.get("id") or number).strip()
        if not node_id or not number:
            continue
        node = _blank_node(
            node_id=node_id,
            number=number,
            title=str(row.get("title") or ""),
            short=str(row.get("short") or ""),
            summary=str(row.get("summary") or ""),
            branch_id="fundamentals",
            branch_title="Fundamentals",
            kicker=f"{number} · Fundamentals",
            motif=str(row.get("motif") or "stream"),
            skills=_skills_for(row.get("skills"), by_skill),
            live=bool(row.get("live")),
        )
        node["file"] = str(row.get("file") or "")
        if node["live"]:
            live = by_episode.get(number) or by_file.get(node["file"])
            _apply_live(node, live, watched_ids)
        roots.append(node)
    _link(roots)
    roots_by_id = {node["id"]: node for node in roots}

    branch_models: list[dict] = []
    for row in _rows(preview.get("branches")):
        bid = str(row.get("id") or "").strip()
        parent = str(row.get("parent") or "").strip()
        if not bid or parent not in roots_by_id:
            continue
        title = str(row.get("title") or bid)
        label = str(row.get("label") or title).strip() or title
        raw_eps = _rows(row.get("episodes"))
        episodes_out: list[dict] = []
        total = len(raw_eps)
        for index, ep in enumerate(raw_eps, start=1):
            eid = str(ep.get("id") or f"{bid}-{index}").strip()
            if not eid:
                continue
            step = _blank_node(
                node_id=eid,
                number=str(index),
                title=str(ep.get("title") or ""),
                short=str(ep.get("short") or ""),
                summary=str(ep.get("summary") or ""),
                branch_id=bid,
                branch_title=title,
                kicker=f"Step {index} of {total} · {title}",
                motif=str(ep.get("motif") or "salvage"),
                skills=_skills_for(ep.get("skills"), by_skill),
                live=False,
            )
            episodes_out.append(step)
        if not episodes_out:
            continue
        _link(episodes_out)
        parent_node = roots_by_id[parent]
        branch_models.append({
            "id": bid,
            "title": title,
            "label": label,
            "summary": str(row.get("summary") or ""),
            "parent": parent,
            "from_label": f"Grows from {parent_node['number']} · {parent_node['short']}",
            "episodes": episodes_out,
            "twigs": [],
            "dim": False,
        })

    devices = []
    device_title: dict[str, str] = {}
    for row in _rows(preview.get("devices")):
        did = str(row.get("id") or "").strip()
        if not did:
            continue
        title = str(row.get("title") or did)
        device_title[did] = title
        devices.append({
            "id": did,
            "title": title,
            "summary": str(row.get("summary") or ""),
            "skills": _skills_for(row.get("skills"), by_skill),
            "motif": str(row.get("motif") or "salvage"),
            "parts": [],
        })
    known_devices = {item["id"] for item in devices}

    parts_by_branch: dict[str, list[dict]] = {branch["id"]: [] for branch in branch_models}
    for row in _rows(preview.get("parts")):
        device_id = str(row.get("device") or "").strip()
        part_name = str(row.get("part") or "").strip()
        if not part_name:
            continue
        price = str(row.get("price") or "").strip()
        detail = str(row.get("detail") or "").strip()
        label = device_title.get(device_id, device_id)
        line = " · ".join(bit for bit in (part_name, label, price) if bit)
        part = {
            "id": str(row.get("id") or part_name),
            "part": part_name,
            "device": label,
            "device_id": device_id,
            "price": price,
            "detail": detail,
            "line": line,
        }
        if device_id in known_devices:
            for device in devices:
                if device["id"] == device_id:
                    device["parts"].append(part)
                    break
        targets = row.get("branches") if isinstance(row.get("branches"), list) else []
        for bid in targets:
            if bid in parts_by_branch:
                parts_by_branch[bid].append(part)
    for branch in branch_models:
        branch["twigs"] = parts_by_branch.get(branch["id"], [])
        for ep in branch["episodes"]:
            ep["parts"] = list(branch["twigs"])

    children: dict[str, list[str]] = {node["id"]: [] for node in roots}
    for branch in branch_models:
        children.setdefault(branch["parent"], []).append(branch["title"])
    for node in roots:
        names = children.get(node["id"]) or []
        if names and not node["parts"]:
            node["sourcing_blurb"] = (
                "Parts for " + _join_names(names) + " are listed on those branch tips."
            )

    source_episodes: list[dict] = []
    total_devices = len(devices)
    for index, device in enumerate(devices, start=1):
        step = _blank_node(
            node_id=device["id"],
            number=str(index),
            title=device["title"],
            short=device["title"],
            summary=device["summary"],
            branch_id="source-it-locally",
            branch_title="Source it locally",
            kicker=f"Step {index} of {total_devices} · Source it locally",
            motif=device["motif"],
            skills=device["skills"],
            live=False,
        )
        step["parts"] = list(device["parts"])
        source_episodes.append(step)
    _link(source_episodes)

    nodes: dict[str, dict] = {}
    for node in roots:
        nodes[node["id"]] = node
    for branch in branch_models:
        for ep in branch["episodes"]:
            nodes[ep["id"]] = ep
    for ep in source_episodes:
        nodes[ep["id"]] = ep

    if open_id not in nodes:
        open_id = ""
    show_source = sourcing == "branch" or (open_id and nodes.get(open_id, {}).get("branch_id") == "source-it-locally")
    if show_source and sourcing != "branch":
        sourcing = "branch"

    for node in nodes.values():
        have = {item["id"] for item in node["skills"]}
        node["dim"] = bool(skill) and skill not in have
    for branch in branch_models:
        branch["dim"] = bool(skill) and all(ep["dim"] for ep in branch["episodes"])

    def paint(node: dict) -> None:
        node["href"] = _href(
            q, topic, skills=skills_on, skill=skill, sourcing=sourcing, open_id=node["id"],
        )
        node["skill_ids"] = " ".join(item["id"] for item in node["skills"])
        node["classes"] = _classes(node, open_id)

    for node in nodes.values():
        paint(node)

    columns = []
    for root in roots:
        columns.append({
            "root": root,
            "branches": [branch for branch in branch_models if branch["parent"] == root["id"]],
        })

    lanes = []
    for branch in branch_models:
        lanes.append({
            "id": branch["id"],
            "title": branch["title"],
            "from_label": branch["from_label"],
            "summary": branch["summary"],
            "kind": "branch",
            "episodes": branch["episodes"],
            "twigs": [] if show_source else branch["twigs"],
            "dim": branch["dim"],
        })
    source_lane = None
    source_column = None
    if show_source and source_episodes:
        source_lane = {
            "id": "source-it-locally",
            "title": "Source it locally",
            "from_label": "Grouped by the device you strip or buy",
            "summary": "One step per device. The parts on that device are listed in the episode card.",
            "kind": "source",
            "episodes": source_episodes,
            "twigs": [],
            "dim": bool(skill) and all(ep["dim"] for ep in source_episodes),
        }
        source_column = {
            "title": "Source it locally",
            "episodes": source_episodes,
            "dim": source_lane["dim"],
        }
        lanes.append(source_lane)

    skill_rows = []
    for item in catalog:
        skill_rows.append({
            **item,
            "current": item["id"] == skill,
            "href": _href(
                q, topic, skills=True, skill=item["id"], sourcing=sourcing, open_id=open_id,
            ),
        })

    open_node = nodes.get(open_id)
    return {
        "sourcing": "branch" if show_source else "twigs",
        "skills_on": skills_on,
        "skill": skill,
        "is_filtered": bool(skill),
        "skills": skill_rows,
        "skills_toggle_href": _href(
            q, topic,
            skills=not skills_on,
            skill="" if skills_on else skill,
            sourcing="branch" if show_source else "",
            open_id=open_id,
        ),
        "skill_clear_href": _href(
            q, topic, skills=True, sourcing="branch" if show_source else "", open_id=open_id,
        ),
        "twigs_href": _href(q, topic, skills=skills_on, skill=skill, sourcing="", open_id=open_id),
        "source_href": _href(
            q, topic, skills=skills_on, skill=skill, sourcing="branch", open_id=open_id,
        ),
        "close_href": _href(
            q, topic, skills=skills_on, skill=skill, sourcing="branch" if show_source else "",
        ),
        "columns": columns,
        "lanes": lanes,
        "roots": roots,
        "source_column": source_column,
        "open": open_node,
        "open_id": open_id,
        "nodes": nodes,
        "planned_label": PLANNED_LABEL,
        "client": {
            "nodes": {key: _client_node(node) for key, node in nodes.items()},
            "motifs": MOTIFS,
        },
    }


def for_page(videos_dir: Path, **kwargs) -> dict:
    """The tree for one videos folder, merged with the lanes episode list."""
    episodes = branches.list_episodes(Path(videos_dir))
    return build_tree(load_preview(), episodes, **kwargs)
