import time

from l2skd_router.config import MODEL_CATALOG
from l2skd_router.db import RouterDB, current_pacific_day, next_pacific_midnight_ts
from l2skd_router.quota import QuotaScheduler, estimate_tokens


def test_gemma_soft_tpm_cap_and_rotation():
    db = RouterDB(":memory:")
    k1 = db.add_key("AIzaKeyOne1234567890", label="k1")
    k2 = db.add_key("AIzaKeyTwo1234567890", label="k2")
    sched = QuotaScheduler(db)
    models = [MODEL_CATALOG["gemma-4-31b-it"], MODEL_CATALOG["gemma-4-26b-a4b-it"]]

    now = time.time()
    # Consume 13,500 tokens on k1/gemma-4-31b-it (soft cap is 14,000)
    db.record_usage(k1.id, "gemma-4-31b-it", 13_500, now_ts=now)

    cands = sched.pick_candidates(models, est_tokens=1000, now_ts=now)
    pairs = [(c.key.label, c.model.id) for c in cands]
    # k1/gemma-4-31b-it must be skipped due to 14K soft TPM cap
    assert ("k1", "gemma-4-31b-it") not in pairs
    # k2/gemma-4-31b-it should come first
    assert pairs[0] == ("k2", "gemma-4-31b-it")
    db.close()


def test_rpd_cooldown_until_pacific_midnight():
    db = RouterDB(":memory:")
    k1 = db.add_key("AIzaKeyOne1234567890", label="k1")
    sched = QuotaScheduler(db)
    now = time.time()

    until_rpd = sched.mark_error(k1.id, "gemini-3.5-flash-lite", 429, "Quota exceeded: PerDay limit", now_ts=now)
    assert until_rpd == next_pacific_midnight_ts(now)
    cd = db.get_cooldown(k1.id, "gemini-3.5-flash-lite", now_ts=now)
    assert cd is not None and cd[0] == "rpd_exhausted"

    until_rpm = sched.mark_error(k1.id, "gemma-4-31b-it", 429, "Rate limit PerMinute", now_ts=now)
    assert 60.0 <= (until_rpm - now) <= 65.0
    db.close()


def test_pacific_day_string_format():
    day = current_pacific_day()
    assert len(day) == 10 and day[4] == "-" and day[7] == "-"


def test_estimate_tokens_handles_multimodal():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]}
    ]
    assert estimate_tokens(msgs) >= 512
