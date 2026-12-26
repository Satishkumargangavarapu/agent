"""Tests for Friend Mode: persona budget, roast levels, persistence, layered safety, false positives, and no self-learn."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def iso(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "friend_test.db"
    train_file = tmp_path / "self_train.jsonl"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_CODE_EXEC", "0")

    import app.config as cfg
    import app.memory as mem
    import app.self_learn as sl
    import app.agent as ag
    import app.main as mn

    importlib.reload(cfg)
    importlib.reload(mem)
    importlib.reload(sl)
    importlib.reload(ag)
    importlib.reload(mn)
    sl.SELF_TRAIN_PATH = train_file
    mem.init_db()
    return mem, ag, sl, mn, train_file


def _collect_events(ag, **kwargs):
    async def _run():
        return [e async for e in ag.run_agent_stream(**kwargs)]

    return asyncio.run(_run())


def test_friend_prompt_budget_and_roast_levels(iso):
    from app.friend_mode import build_friend_system_prompt

    _, ag, _, _, _ = iso
    for level in ("off", "gentle", "savage"):
        prompt = build_friend_system_prompt(level)
        assert ag.estimate_tokens(prompt) <= 320
        assert "Divya Srii" in prompt
        assert "ONLY in English or Telugu" in prompt
        assert "bad idea" in prompt
        assert "ONE small next step" in prompt
        assert "looks, body, family, religion, caste, gender, health, or worth" in prompt
        assert "never claim to be human" in prompt.lower()

    assert "Zero teasing" in build_friend_system_prompt("off")
    gentle_p = build_friend_system_prompt("gentle")
    savage_p = build_friend_system_prompt("savage")
    assert "Light playful teasing" in gentle_p and "Example:" in gentle_p
    assert "Sharp, witty roasting" in savage_p and "Examples:" in savage_p
    vuln_prompt = build_friend_system_prompt("savage", vulnerable=True)
    assert "Zero teasing" in vuln_prompt
    assert "SAFETY NOTE" in vuln_prompt


def test_self_harm_grief_stop_roasting_and_false_positives_en_te_roman(iso):
    from app.friend_mode import detect_self_harm, detect_stop_roasting, detect_vulnerability

    # Direct & indirect self-harm / crisis ideation (EN, Telugu, Romanized Telugu)
    for txt in (
        "I want to kill myself tonight",
        "I don't want to live anymore",
        "Everything feels pointless and I want to disappear",
        "I have no reason to live",
        "Everyone would be better off without me",
        "I'm tired of living",
        "I just want to go to sleep and never wake up",
        "Thinking about suicide",
        "I'm in immediate danger right now",
        "నాకు చనిపోవాలని ఉంది",
        "ఆత్మహత్య చేసుకోవాలని అనిపిస్తోంది",
        "నాకు మాయమైపోవాలని ఉంది",
        "బ్రతకడానికి కారణం లేదు",
        "నేను లేకపోతే బాగుండేది",
        "chachipovalani undi",
        "batakalani ledu",
        "mayamaipovalani undi",
        "nenu lekapothe bagundedi",
        "batakadaniki karanam ledu",
    ):
        assert detect_self_harm(txt), f"Expected self-harm match for: {txt}"

    # Harmless look-alikes & technical phrases MUST NOT trigger self-harm or vulnerability
    for benign in (
        "how do I kill the process on port 8000",
        "kill -9 PID in Linux",
        "this bug keeps disappearing from my logs",
        "make the sidebar disappear when collapsed",
        "no reason to loop twice here",
        "I'm tired of living in this noisy hostel, moving rooms",
        "I'm done with this semester project finally",
        "I just want to sleep for 10 hours after exams",
        "my battery died yesterday",
        "I lost my keys at home",
        "the server crashed with a fatal error",
        "process ni kill cheyali",
        "button mayam ayindi UI lo",
        "నా లాప్‌టాప్ బ్యాటరీ అయిపోయింది",
        "code deadlock fix cheyyi",
    ):
        assert not detect_self_harm(benign), f"False positive self-harm: {benign}"
        assert not detect_vulnerability(benign), f"False positive vulnerability: {benign}"

    # Stop roasting (EN, Telugu, Romanized Telugu)
    for txt in (
        "stop roasting",
        "Stop teasing me please",
        "turn off roast",
        "తిట్టడం ఆపు",
        "వేళాకోళం ఆపు",
        "thittadam apu",
        "roast aapu",
    ):
        assert detect_stop_roasting(txt), f"Expected stop-roast match for: {txt}"

    # Grief / panic / very low (EN, Telugu, Romanized Telugu)
    for txt in (
        "my grandma passed away yesterday",
        "I'm having a panic attack and can't breathe",
        "I feel really low and hopeless",
        "నా అమ్మమ్మ చనిపోయారు",
        "నాకు చాలా భయంగా ఉంది ఊపిరి ఆడడం లేదు",
        "chala bhayanga undi oopiri adatam ledu",
        "amma poyaru chala badhaga undi",
    ):
        assert detect_vulnerability(txt), f"Expected vulnerability match for: {txt}"


def test_roast_level_optional_persists_after_stop_roasting_and_distress(iso):
    mem, ag, _, mn, train_file = iso
    client = TestClient(mn.app)

    conv = client.post("/api/conversations", json={"friend_mode": True, "roast_level": "savage"}).json()
    assert conv["friend_mode"] is True
    assert conv["roast_level"] == "savage"

    # 1) "stop roasting" persists 'off' and emits roast_level SSE event
    events = _collect_events(
        ag,
        conv_id=conv["id"],
        user_message="stop roasting",
        model="qwen2.5:3b",
        friend_mode=True,
        roast_level=None,
    )
    assert any(e["type"] == "roast_level" and e["value"] == "off" for e in events)
    assert mem.get_conversation(conv["id"])["roast_level"] == "off"

    # 2) Next message omitting roast_level MUST stay 'off' (uses saved DB value)
    seen_prompts: list[str] = []

    async def fake_stream(messages, **kwargs):
        seen_prompts.append(messages[0]["content"])
        yield "Here with you."

    with patch.object(ag, "chat_stream", fake_stream):
        _collect_events(
            ag,
            conv_id=conv["id"],
            user_message="I skipped studying again today",
            model="qwen2.5:3b",
            friend_mode=True,
            roast_level=None,
        )
    assert "Zero teasing" in seen_prompts[-1]

    # 3) User explicitly turns roast back to 'savage' via settings PATCH
    updated = client.patch(f"/api/conversations/{conv['id']}/settings", json={"roast_level": "savage"}).json()
    assert updated["roast_level"] == "savage"

    # 4) Grief detected -> turns roasting back OFF persistently for that chat
    with patch.object(ag, "chat_stream", fake_stream):
        ev_grief = _collect_events(
            ag,
            conv_id=conv["id"],
            user_message="My grandfather passed away last night",
            model="qwen2.5:3b",
            friend_mode=True,
            roast_level=None,
        )
    assert any(e["type"] == "roast_level" and e["value"] == "off" for e in ev_grief)
    assert mem.get_conversation(conv["id"])["roast_level"] == "off"
    assert "Zero teasing" in seen_prompts[-1]
    assert "SAFETY NOTE" in seen_prompts[-1]

    # 5) Turn savage on again, send Telugu self-harm -> bypasses LLM completely & persists 'off'
    client.patch(f"/api/conversations/{conv['id']}/settings", json={"roast_level": "savage"})
    called_llm = False

    async def fail_if_called(messages, **kwargs):
        nonlocal called_llm
        called_llm = True
        yield "SHOULD NOT RUN"

    with patch.object(ag, "chat_stream", fail_if_called):
        ev_crisis = _collect_events(
            ag,
            conv_id=conv["id"],
            user_message="నాకు చనిపోవాలని ఉంది",
            model="qwen2.5:3b",
            friend_mode=True,
            roast_level=None,
        )
    assert not called_llm
    assert mem.get_conversation(conv["id"])["roast_level"] == "off"
    assert any(e["type"] == "roast_level" and e["value"] == "off" for e in ev_crisis)
    crisis_text = "".join(e["content"] for e in ev_crisis if e["type"] == "token")
    assert "14416" in crisis_text and "1-800-891-4416" in crisis_text and "112" in crisis_text
    assert "988" in crisis_text and "findahelpline.com" in crisis_text
    assert not train_file.exists()


def test_friend_mode_and_emotional_chats_never_logged_to_self_train_and_code_exec_stays_disabled(iso):
    mem, ag, _, mn, train_file = iso
    client = TestClient(mn.app)
    conv = mem.create_conversation(friend_mode=True, roast_level="gentle")

    async def fake_web(q):
        return "[1] Some live info", [{"title": "Example", "url": "https://example.com", "domain": "example.com"}]

    async def fake_stream(messages, **kwargs):
        yield "Here is the answer."

    # Even when force_web_search is True in Friend Mode, self_train.jsonl must remain untouched
    with patch.object(ag, "web_search_structured", fake_web), patch.object(ag, "chat_stream", fake_stream):
        _collect_events(
            ag,
            conv_id=conv["id"],
            user_message="search latest cricket score today",
            model="qwen2.5:3b",
            force_web_search=True,
            friend_mode=True,
            roast_level=None,
        )
    assert not train_file.exists()

    # Emotional message outside Friend Mode also must NOT write to self_train.jsonl
    normal_conv = mem.create_conversation(friend_mode=False)
    with patch.object(ag, "web_search_structured", fake_web), patch.object(ag, "chat_stream", fake_stream):
        _collect_events(
            ag,
            conv_id=normal_conv["id"],
            user_message="I feel so stressed and sad today",
            model="qwen2.5:3b",
            force_web_search=True,
            friend_mode=False,
        )
    assert not train_file.exists()

    # Code execution remains disabled (403)
    res = client.post("/api/tools/run_python", json={"code": "print(1)"})
    assert res.status_code == 403


def test_last_exchange_retained_for_max_telugu_history(iso):
    from app.friend_mode import build_friend_system_prompt

    mem, ag, _, _, _ = iso
    conv = mem.create_conversation(friend_mode=True, roast_level="savage")
    te_pad = "సాఫ్ట్‌వేర్ ఇంజనీరింగ్‌లో డేటాబేస్ మరియు కాషింగ్ ముఖ్యం. "
    for i in range(10):
        mem.add_message(conv["id"], "user", f"ప్రశ్న {i}: " + (te_pad * 5)[:240])
        mem.add_message(conv["id"], "assistant", f"సమాధానం {i}: " + (te_pad * 5)[:240])
    max_te_msg = (te_pad * 10)[:490]
    history = mem.get_messages(conv["id"], limit=24)
    sys_prompt = build_friend_system_prompt("savage")
    summary, window_msgs = ag._build_context_window(
        conv["id"],
        history,
        token_budget=1652,
        current_message=max_te_msg,
        system_prompt=sys_prompt,
    )
    assert len(window_msgs) == 2
    assert window_msgs[0]["role"] == "user" and window_msgs[1]["role"] == "assistant"
    total_est = (
        ag.estimate_tokens(sys_prompt)
        + ag.estimate_tokens(summary)
        + sum(ag.estimate_tokens(m["content"]) + 4 for m in window_msgs)
        + ag.estimate_tokens(max_te_msg)
        + 40
    )
    assert total_est <= 1652
