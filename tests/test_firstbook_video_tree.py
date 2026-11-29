"""Placeholder video tree: loader, live-library merge, and /videos?view=tree."""

from __future__ import annotations

import json
import re

from app import create_app
from firstbook import branches, video_tree
from tests.firstbook_helpers import image_settings, make_library


def _tags(html: str, node_id: str) -> list[str]:
    return re.findall(rf'<a\b[^>]*\bdata-id="{re.escape(node_id)}"[^>]*>', html)


def test_shipped_preview_covers_lanes_skills_and_salvage_parts():
    data = video_tree.load_preview()
    assert [row["episode"] for row in data["roots"]] == [f"{n:03d}" for n in range(1, 9)]
    assert all(row["live"] for row in data["roots"][:4])
    assert all(not row["live"] for row in data["roots"][4:])
    defs = {row["id"]: row for row in branches.load_branch_defs()}
    preview = {row["id"]: row for row in data["branches"]}
    assert "fundamentals" not in preview
    for bid in ("micro-hydro", "batteries-inverters", "fire"):
        assert preview[bid]["parent"] == defs[bid]["parent_episode"]
    assert preview["water-treatment"]["parent"] == "006"
    for bid in ("pico-mppt", "starlink-off-grid", "coil-winding", "lighting-12v"):
        assert bid in preview
    root_ids = {row["id"] for row in data["roots"]}
    for branch in data["branches"]:
        assert branch["parent"] in root_ids
        assert 3 <= len(branch["episodes"]) <= 5
    skill_ids = {row["id"] for row in data["skills"]}
    assert skill_ids == {
        "soldering",
        "measuring-voltage",
        "safe-mains",
        "coil-winding",
        "knots-woodcraft",
        "datasheet",
        "fire-safety",
    }
    blob = json.dumps(data, ensure_ascii=False)
    for snippet in (
        "£40\u201390",
        "£80\u2013180",
        "£21\u201365",
        "£112\u2013141",
        "~£20",
        "~£5 listed",
        "18650",
        "Grundfos",
        "Hall sensor",
        "microwave",
    ):
        assert snippet in blob
    built = video_tree.build_tree(data, [])
    assert [node["number"] for node in built["roots"]] == [f"{n:03d}" for n in range(1, 9)]
    assert built["nodes"]["005"]["locked"] is True
    assert built["nodes"]["005"]["state_label"] == video_tree.PLANNED_LABEL
    assert built["nodes"]["005"]["duration_label"] == "~2 min"
    assert built["nodes"]["micro-hydro-1"]["duration_s"] == 120
    assert built["sourcing"] == "twigs"
    sourced = video_tree.build_tree(data, [], sourcing="branch")
    assert sourced["sourcing"] == "branch"
    assert any(node["title"] == "Scrap motorbike" for node in sourced["nodes"].values())


def test_merge_overlays_downloaded_and_watched_from_lane_cards():
    preview = {
        "version": 1,
        "skills": [{"id": "soldering", "label": "Soldering"}],
        "roots": [
            {
                "id": "001", "episode": "001", "title": "Preview title", "short": "Head",
                "summary": "From the preview.", "live": True,
                "file": "originals/001-head-and-flow.mp4", "skills": [], "motif": "stream",
            },
            {
                "id": "004", "episode": "004", "title": "Fire", "short": "Fire", "live": True,
                "file": "originals/004-fire-triangle.mp4", "skills": ["soldering"], "motif": "fire",
            },
            {
                "id": "005", "episode": "005", "title": "Heat", "short": "Heat", "live": False,
                "skills": [], "motif": "heat",
            },
        ],
        "branches": [],
        "devices": [],
        "parts": [],
    }
    episodes = [{
        "episode": "001",
        "file": "originals/001-head-and-flow.mp4",
        "title": "Head and flow: how much power is in your stream?",
        "description": "Live description.",
        "downloaded": True,
        "watch_id": "001-head-and-flow",
        "manifest_id": "001-head-and-flow",
        "duration_s": 119.1,
        "duration_label": "1:59",
    }]
    built = video_tree.build_tree(preview, episodes, watched=["001-head-and-flow"])
    head = built["nodes"]["001"]
    assert head["title"] == "Head and flow: how much power is in your stream?"
    assert head["short"] == "Head"
    assert head["summary"] == "Live description."
    assert head["downloaded"] is True and head["watched"] is True
    assert head["locked"] is False
    assert head["state_label"] == "Downloaded"
    assert head["duration_label"] == "1:59"
    assert head["watch_id"] == "001-head-and-flow"
    assert head["watch_url"] == "/videos/watch/originals/001-head-and-flow.mp4"
    fire = built["nodes"]["004"]
    assert fire["downloaded"] is False and fire["watched"] is False and fire["watch_url"] == ""
    assert fire["locked"] is False and fire["state_label"] == "Not downloaded"
    heat = built["nodes"]["005"]
    assert heat["locked"] is True and heat["downloaded"] is False
    assert heat["state_label"] == video_tree.PLANNED_LABEL
    # The lanes list stores file stems, not episode numbers.
    again = video_tree.build_tree(preview, episodes, watched=["001"])
    assert again["nodes"]["001"]["watched"] is False
    assert again["nodes"]["001"]["downloaded"] is True


def test_for_page_uses_the_same_episode_list_as_the_lanes(tmp_path):
    lib = make_library(tmp_path)
    rel = "originals/001-head-and-flow.mp4"
    dest = lib.videos_dir / rel
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"not-a-real-video")
    (dest.parent / (dest.name + ".json")).write_text(json.dumps({
        "title": "Head and flow: how much power is in your stream?",
        "episode": "001",
        "branch": "fundamentals",
        "duration_s": 119.1,
    }), encoding="utf-8")
    page = video_tree.for_page(lib.videos_dir, open_id="001", watched=["001-head-and-flow"])
    cards = {ep["episode"]: ep for ep in branches.list_episodes(lib.videos_dir) if ep.get("episode")}
    for number in ("001", "002", "003", "004"):
        node = page["nodes"][number]
        card = cards.get(number)
        assert node["locked"] is False
        if card is None:
            assert node["downloaded"] is False
            assert node["watch_url"] == ""
        else:
            assert node["downloaded"] is bool(card["downloaded"])
            assert node["watch_id"] == card["watch_id"]
            assert node["title"] == card["title"]
    assert page["nodes"]["001"]["downloaded"] is True
    assert page["nodes"]["001"]["watched"] is True
    assert cards["001"]["downloaded"] is True
    assert page["nodes"]["005"]["state_label"] == video_tree.PLANNED_LABEL
    missing = video_tree.load_preview(tmp_path / "missing.json")
    assert video_tree.build_tree(missing, [])["nodes"] == {}


def test_tree_route_defaults_to_lanes_and_renders_the_preview(tmp_path):
    lib = make_library(tmp_path)
    rel = "originals/001-head-and-flow.mp4"
    dest = lib.videos_dir / rel
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"bytes")
    (dest.parent / (dest.name + ".json")).write_text(json.dumps({
        "title": "Head and flow: how much power is in your stream?",
        "episode": "001",
        "branch": "fundamentals",
        "duration_s": 119.1,
    }), encoding="utf-8")
    client = create_app(image_settings(tmp_path), library=lib).test_client()

    lanes = client.get("/videos").get_data(as_text=True)
    assert "Tree (preview)" in lanes
    assert 'id="video-tree"' not in lanes
    assert 'id="branch-tree"' in lanes
    assert 'href="/videos?view=tree"' in lanes

    tree = client.get("/videos?view=tree").get_data(as_text=True)
    assert 'id="video-tree"' in tree
    assert 'id="branch-tree"' not in tree
    assert 'data-sourcing="twigs"' in tree
    assert video_tree.PLANNED_LABEL in tree
    assert "Pico MPPT" in tree and "Starlink off-grid" in tree
    assert "Coil winding" in tree and "12 V lighting" in tree
    assert "£40\u201390 used" in tree
    head = _tags(tree, "001")
    assert head and all('data-downloaded="1"' in tag and "is-downloaded" in tag for tag in head)
    planned = _tags(tree, "005")
    assert planned and all('data-locked="1"' in tag for tag in planned)

    opened = client.get("/videos?view=tree&open=001").get_data(as_text=True)
    assert 'id="vt-panel"' in opened
    assert re.search(r'<aside id="vt-panel"[^>]*\bhidden\b', opened) is None
    assert "Head and flow: how much power is in your stream?" in opened
    assert ">Watch</a>" in opened
    assert f'href="/videos/watch/{rel}"' in opened
    assert "Next · Watts" in opened
    assert "Parts for" in opened
    assert "<svg" in opened and "#f3efe6" in opened and "#1f6b4a" in opened

    held = client.get("/videos?view=tree&open=005").get_data(as_text=True)
    assert "Heat: how a room loses it" in held
    assert video_tree.PLANNED_LABEL in held
    assert "~2 min" in held
    assert ">Watch</a>" not in held

    filtered = client.get("/videos?view=tree&skills=1&skill=soldering").get_data(as_text=True)
    assert 'data-skills="1"' in filtered and "is-filtered" in filtered
    assert "Soldering" in filtered
    dimmed = _tags(filtered, "fire-1")
    bright = _tags(filtered, "lighting-12v-2")
    assert dimmed and all("is-dim" in tag for tag in dimmed)
    assert bright and all("is-dim" not in tag for tag in bright)
    idle = client.get("/videos?view=tree&skills=1&skill=no-such-skill").get_data(as_text=True)
    assert "is-filtered" not in idle

    sourced = client.get("/videos?view=tree&sourcing=branch").get_data(as_text=True)
    assert 'data-sourcing="branch"' in sourced
    assert "Source it locally" in sourced
    assert "Scrap motorbike" in sourced
    assert "£40\u201390 used" in sourced
    assert 'class="vt-twig' not in sourced
    assert client.get("/videos?view=TREE").status_code == 200
    assert 'id="video-tree"' in client.get("/videos?view=TREE").get_data(as_text=True)
