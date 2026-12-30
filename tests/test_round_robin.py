"""Tests for round-robin, weighted round-robin (SWWR), least-loaded, fill-first, and model RR."""

from __future__ import annotations

from l2skd_router.config import MODEL_CATALOG
from l2skd_router.db import RouterDB
from l2skd_router.quota import QuotaScheduler


def _make_scheduler() -> tuple[RouterDB, QuotaScheduler]:
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1111111111", label="k1", weight=1)
    db.add_key("AIzaKeyTwo2222222222", label="k2", weight=2)
    db.add_key("AIzaKeyThree33333333", label="k3", weight=1)
    return db, QuotaScheduler(db)


def test_round_robin_rotates_evenly():
    db, sched = _make_scheduler()
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        firsts = [
            sched.pick_candidates([spec], strategy="round_robin")[0].key.label
            for _ in range(6)
        ]
        assert firsts == ["k1", "k2", "k3", "k1", "k2", "k3"]
    finally:
        db.close()


def test_weighted_round_robin_honors_weights():
    db, sched = _make_scheduler()
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        picks = [
            sched.pick_candidates([spec], strategy="weighted_round_robin")[0].key.label
            for _ in range(8)
        ]
        # Total weight = 1 + 2 + 1 = 4 -> over 8 picks k2 gets 4, k1 gets 2, k3 gets 2
        assert picks.count("k2") == 4
        assert picks.count("k1") == 2
        assert picks.count("k3") == 2
    finally:
        db.close()


def test_fill_first_keeps_first_key():
    db, sched = _make_scheduler()
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        picks = [
            sched.pick_candidates([spec], strategy="fill_first")[0].key.label
            for _ in range(4)
        ]
        assert picks == ["k1", "k1", "k1", "k1"]
    finally:
        db.close()


def test_least_loaded_prefers_fresher_key_and_latency_tiebreak():
    db, sched = _make_scheduler()
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        keys = db.list_keys()
        db.record_usage(keys[0].id, spec.id, 1000)
        db.record_usage(keys[1].id, spec.id, 1000)
        pick = sched.pick_candidates([spec], strategy="least_loaded")[0].key.label
        assert pick == "k3"
    finally:
        db.close()


def test_degraded_key_is_deprioritized():
    db, sched = _make_scheduler()
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        keys = db.list_keys()
        for _ in range(3):
            db.bump_key_stats(keys[0].id, is_error=True, last_error="boom")
        picks = [
            sched.pick_candidates([spec], strategy="round_robin")[0].key.label
            for _ in range(4)
        ]
        assert "k1" not in picks
    finally:
        db.close()


def test_model_round_robin_inside_tier():
    db, sched = _make_scheduler()
    try:
        models = [
            MODEL_CATALOG["gemini-3.5-flash-lite"],
            MODEL_CATALOG["gemini-3.1-flash-lite"],
        ]
        first_models = [
            sched.pick_candidates(models, strategy="round_robin", model_round_robin=True)[0].model.id
            for _ in range(4)
        ]
        assert first_models == [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ]
    finally:
        db.close()


def test_round_robin_4_keys_2_models_visits_all_keys():
    db = RouterDB(":memory:")
    try:
        for i in range(1, 5):
            db.add_key(f"AIzaKeyFourTest{i}00000000", label=f"k{i}")
        sched = QuotaScheduler(db)
        models = [
            MODEL_CATALOG["gemini-3.5-flash-lite"],
            MODEL_CATALOG["gemini-3.1-flash-lite"],
        ]
        picks = [
            sched.pick_candidates(models, strategy="round_robin")[0].key.label
            for _ in range(4)
        ]
        assert picks == ["k1", "k2", "k3", "k4"]
    finally:
        db.close()
