from types import SimpleNamespace

import pytest

from l2skd_router.classifier import SmartClassifier
from l2skd_router.db import RouterDB
from l2skd_router.quota import QuotaScheduler


@pytest.mark.asyncio
async def test_deterministic_guards_route_tools_and_large_to_balanced():
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1234567890", label="k1")
    sched = QuotaScheduler(db)
    clf = SmartClassifier(sched)

    res_tools = await clf.classify(
        [{"role": "user", "content": "hi"}],
        est_tokens=10,
        require_tools=True,
        require_json=False,
        require_vision=False,
    )
    assert res_tools.tier == "balanced"
    assert res_tools.source == "rule"

    res_big = await clf.classify(
        [{"role": "user", "content": "x" * 100}],
        est_tokens=9000,
        require_tools=False,
        require_json=False,
        require_vision=False,
    )
    assert res_big.tier == "balanced"
    assert res_big.source == "rule"

    res_short = await clf.classify(
        [{"role": "user", "content": "hello there"}],
        est_tokens=10,
        require_tools=False,
        require_json=False,
        require_vision=False,
    )
    assert res_short.tier == "fast"
    assert res_short.source == "rule"
    db.close()


@pytest.mark.asyncio
async def test_decisions_api_classifier_and_cache():
    calls = {"n": 0}

    class FakeDecisions:
        def create(self, **kwargs):
            calls["n"] += 1
            return SimpleNamespace(
                answers={"route_tier": SimpleNamespace(choice="smart", confidence=0.92)}
            )

    class FakeClient:
        decisions = FakeDecisions()

    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1234567890", label="k1")
    sched = QuotaScheduler(db)
    clf = SmartClassifier(sched, client_factory=lambda _: FakeClient())

    msgs = [{"role": "user", "content": "Explain distributed consensus Raft vs Paxos in detail " * 10}]
    r1 = await clf.classify(
        msgs, est_tokens=200, require_tools=False, require_json=False, require_vision=False
    )
    assert r1.tier == "smart"
    assert r1.source == "decision-api"
    assert calls["n"] == 1

    r2 = await clf.classify(
        msgs, est_tokens=200, require_tools=False, require_json=False, require_vision=False
    )
    assert r2.tier == "smart"
    assert r2.source == "cache"
    assert calls["n"] == 1
    db.close()
