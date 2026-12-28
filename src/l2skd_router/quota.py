"""Quota scheduler, token estimator, and cooldown classification."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import MODEL_CATALOG, TIER_POOLS, ModelSpec
from .db import KeyRecord, RouterDB, next_pacific_midnight_ts


def estimate_tokens(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> int:
    """Fast heuristic token estimator (~3.5 chars/token + media allowance)."""
    chars = 0
    media_tokens = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype == "text":
                    chars += len(str(part.get("text", "")))
                elif ptype in ("image_url", "input_audio", "video_url", "file"):
                    media_tokens += 512
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            chars += len(json.dumps(tool_calls, ensure_ascii=False))
        chars += 12  # role / framing overhead

    if tools:
        chars += len(json.dumps(list(tools), ensure_ascii=False))

    return max(1, math.ceil(chars / 3.5) + media_tokens)


def inspect_request_requirements(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, bool, bool]:
    """Returns (require_tools, require_json_schema, require_vision)."""
    require_tools = bool(tools)
    require_json = False
    if isinstance(response_format, dict):
        rtype = response_format.get("type", "")
        if rtype in ("json_object", "json_schema"):
            require_json = True

    require_vision = False
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "input_audio",
                    "video_url",
                    "file",
                ):
                    require_vision = True
                    break
        if msg.get("tool_calls") or msg.get("role") == "tool":
            require_tools = True
    return require_tools, require_json, require_vision


@dataclass(frozen=True)
class CandidateSlot:
    key: KeyRecord
    model: ModelSpec
    rpm_used: int
    tpm_used: int
    rpd_used: int
    load_score: float


class QuotaScheduler:
    """Selects optimal (API key, model) slots respecting RPM/TPM/RPD & cooldowns."""

    def __init__(self, db: RouterDB) -> None:
        self.db = db

    def build_model_list(
        self,
        tiers_or_models: Sequence[str],
        *,
        allow_live: bool = True,
        explicit_model: Optional[str] = None,
    ) -> List[ModelSpec]:
        seen: set[str] = set()
        result: List[ModelSpec] = []

        if explicit_model and explicit_model in MODEL_CATALOG:
            spec = MODEL_CATALOG[explicit_model]
            if spec.transport != "live-ws" or allow_live:
                result.append(spec)
                seen.add(spec.id)

        for item in tiers_or_models:
            if item in TIER_POOLS:
                for mid in TIER_POOLS[item]:
                    if mid in seen:
                        continue
                    spec = MODEL_CATALOG[mid]
                    if spec.transport == "live-ws" and not allow_live:
                        continue
                    result.append(spec)
                    seen.add(mid)
            elif item in MODEL_CATALOG and item not in seen:
                spec = MODEL_CATALOG[item]
                if spec.transport == "live-ws" and not allow_live:
                    continue
                result.append(spec)
                seen.add(item)
        return result

    def pick_candidates(
        self,
        models: Sequence[ModelSpec],
        *,
        est_tokens: int = 1,
        require_tools: bool = False,
        require_json: bool = False,
        require_vision: bool = False,
        now_ts: Optional[float] = None,
        enforce_capabilities: bool = True,
    ) -> List[CandidateSlot]:
        ts = now_ts if now_ts is not None else time.time()
        keys = self.db.list_keys(enabled_only=True)
        if not keys:
            return []

        candidates: List[CandidateSlot] = []
        tier_rank: Dict[str, int] = {}
        for idx, spec in enumerate(models):
            tier_rank.setdefault(spec.tier, idx)

        for model_order, spec in enumerate(models):
            if enforce_capabilities:
                if require_tools and not spec.supports_tools:
                    continue
                if require_json and not spec.supports_json_schema:
                    continue
                if require_vision and not spec.supports_vision:
                    continue

            rpm_limit = spec.effective_rpm_limit()
            tpm_limit = spec.effective_tpm_limit()
            rpd_limit = spec.effective_rpd_limit()

            tier_slots: List[CandidateSlot] = []
            for key in keys:
                if self.db.get_cooldown(key.id, spec.id, now_ts=ts) is not None:
                    continue
                rpm_u, tpm_u, rpd_u, _ = self.db.get_slot_usage(key.id, spec.id, now_ts=ts)
                if rpm_limit is not None and rpm_u >= rpm_limit:
                    continue
                if rpd_limit is not None and rpd_u >= rpd_limit:
                    continue
                if tpm_limit is not None and (tpm_u + est_tokens) > tpm_limit:
                    continue

                # Normalized load score: lower is fresher
                rpm_ratio = (rpm_u / rpm_limit) if rpm_limit else 0.0
                tpm_ratio = ((tpm_u + est_tokens) / tpm_limit) if tpm_limit else 0.0
                rpd_ratio = (rpd_u / rpd_limit) if rpd_limit else 0.0
                load = max(rpm_ratio, tpm_ratio) * 0.65 + rpd_ratio * 0.35 + (model_order * 0.01)
                tier_slots.append(
                    CandidateSlot(
                        key=key,
                        model=spec,
                        rpm_used=rpm_u,
                        tpm_used=tpm_u,
                        rpd_used=rpd_u,
                        load_score=load,
                    )
                )

            tier_slots.sort(key=lambda s: s.load_score)
            candidates.extend(tier_slots)

        return candidates

    def mark_error(
        self,
        key_id: int,
        model_id: str,
        status_code: int,
        error_text: str,
        now_ts: Optional[float] = None,
    ) -> float:
        """Applies appropriate cooldown duration and returns until_ts."""
        ts = now_ts if now_ts is not None else time.time()
        lower = (error_text or "").lower()

        if status_code == 429 or "resource_exhausted" in lower or "quota" in lower:
            if (
                "perday" in lower
                or "per day" in lower
                or "rpd" in lower
                or "daily" in lower
            ):
                until = next_pacific_midnight_ts(ts)
                reason = "rpd_exhausted"
            else:
                until = ts + 62.0
                reason = "rpm_or_tpm_limited"
            self.db.set_cooldown(key_id, model_id, reason, until)
            return until

        if status_code in (401, 403) or "api_key_invalid" in lower or "api key not valid" in lower:
            until = ts + 1800.0
            self.db.set_cooldown(key_id, model_id, f"auth_{status_code}", until)
            return until

        if status_code == 404 or "not found" in lower or "is not supported" in lower:
            until = ts + 600.0
            self.db.set_cooldown(key_id, model_id, f"model_unavailable_{status_code}", until)
            return until

        # Transient 5xx / timeout: short cooldown so other slots take priority
        until = ts + 15.0
        self.db.set_cooldown(key_id, model_id, f"upstream_{status_code}", until)
        return until

    def status_snapshot(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        keys = self.db.list_keys(enabled_only=False)
        cooldowns = {
            (c["key_id"], c["model_id"]): c
            for c in self.db.list_active_cooldowns(now_ts=ts)
        }
        models_out: List[Dict[str, Any]] = []
        for spec in MODEL_CATALOG.values():
            slots = []
            for k in keys:
                rpm_u, tpm_u, rpd_u, tpd_u = self.db.get_slot_usage(k.id, spec.id, now_ts=ts)
                cd = cooldowns.get((k.id, spec.id))
                slots.append(
                    {
                        "key_id": k.id,
                        "key_label": k.label,
                        "enabled": k.enabled,
                        "rpm_used": rpm_u,
                        "tpm_used": tpm_u,
                        "rpd_used": rpd_u,
                        "tpd_used": tpd_u,
                        "cooldown": cd,
                    }
                )
            models_out.append(
                {
                    "id": spec.id,
                    "display_name": spec.display_name,
                    "tier": spec.tier,
                    "transport": spec.transport,
                    "rpm_limit": spec.rpm,
                    "tpm_limit": spec.tpm,
                    "tpm_soft_limit": spec.effective_tpm_limit(),
                    "rpd_limit": spec.rpd,
                    "supports_tools": spec.supports_tools,
                    "supports_json_schema": spec.supports_json_schema,
                    "supports_vision": spec.supports_vision,
                    "slots": slots,
                }
            )
        return {
            "timestamp": ts,
            "active_keys": sum(1 for k in keys if k.enabled),
            "total_keys": len(keys),
            "cooldowns": list(cooldowns.values()),
            "models": models_out,
        }
