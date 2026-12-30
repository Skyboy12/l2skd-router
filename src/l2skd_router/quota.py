"""Quota scheduler with round-robin, weighted round-robin, least-loaded, and fill-first strategies."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import MODEL_CATALOG, TIER_POOLS, ModelSpec
from .db import KeyRecord, RouterDB, current_pacific_day, next_pacific_midnight_ts

VALID_STRATEGIES = ("round_robin", "weighted_round_robin", "least_loaded", "fill_first")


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
    functions: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[bool, bool, bool]:
    """Returns (require_tools, require_json_schema, require_vision)."""
    require_tools = bool(tools) or bool(functions)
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


def _extract_cached_content_id(request_body: Dict[str, Any]) -> Optional[str]:
    eb = request_body.get("extra_body")
    if isinstance(eb, dict):
        g = eb.get("google")
        if isinstance(g, dict) and isinstance(g.get("cached_content"), str) and g["cached_content"].strip():
            return g["cached_content"].strip()
        eb_inner = eb.get("extra_body")
        if isinstance(eb_inner, dict):
            g2 = eb_inner.get("google")
            if isinstance(g2, dict) and isinstance(g2.get("cached_content"), str) and g2["cached_content"].strip():
                return g2["cached_content"].strip()
        if isinstance(eb.get("cached_content"), str) and eb["cached_content"].strip():
            return eb["cached_content"].strip()
    g_top = request_body.get("google")
    if isinstance(g_top, dict) and isinstance(g_top.get("cached_content"), str) and g_top["cached_content"].strip():
        return g_top["cached_content"].strip()
    cc_top = request_body.get("cached_content")
    if isinstance(cc_top, str) and cc_top.strip():
        return cc_top.strip()
    return None


def _summarize_content_for_hash(content: Any) -> str:
    if isinstance(content, str):
        return content[:4096]
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type", ""))
            if ptype == "text":
                parts.append(f"t:{str(part.get('text', ''))[:2048]}")
            elif ptype == "image_url":
                img = part.get("image_url")
                url = str(img.get("url", "")) if isinstance(img, dict) else str(img or "")
                parts.append(f"img:{len(url)}:{url[:128]}")
            else:
                parts.append(f"{ptype}:{len(str(part))}")
        return "|".join(parts)[:4096]
    return str(content or "")[:4096]


def compute_affinity_key(
    requested_model: str,
    request_body: Dict[str, Any],
    est_tokens: int = 0,
    *,
    always_pin: bool = False,
) -> Optional[str]:
    """Computes a stable prefix-affinity key for implicit/explicit cache sticking."""
    cc = _extract_cached_content_id(request_body)
    if cc:
        return f"cc:{cc}"

    pck = request_body.get("prompt_cache_key")
    if isinstance(pck, str) and pck.strip():
        return f"pck:{requested_model}:{pck.strip()}"

    messages = request_body.get("messages") or []
    tools = request_body.get("tools") or []
    system_texts: List[str] = []
    non_system: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        if role in ("system", "developer"):
            system_texts.append(_summarize_content_for_hash(msg.get("content")))
        else:
            non_system.append(msg)

    should_pin = (
        always_pin
        or len(non_system) >= 2
        or bool(system_texts)
        or bool(tools)
        or est_tokens >= 1024
    )
    if not should_pin:
        return None

    first_user_prefix = ""
    for msg in non_system:
        if str(msg.get("role", "")) == "user":
            first_user_prefix = _summarize_content_for_hash(msg.get("content"))
            break

    tools_json = json.dumps(tools, sort_keys=True, ensure_ascii=False) if tools else ""
    material = json.dumps(
        [requested_model, system_texts, tools_json, first_user_prefix],
        ensure_ascii=False,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]
    return f"pfx:{requested_model}:{digest}"


@dataclass(frozen=True)
class CandidateSlot:
    key: KeyRecord
    model: ModelSpec
    rpm_used: int
    tpm_used: int
    rpd_used: int
    load_score: float


class QuotaScheduler:
    """Selects optimal (API key, model) slots respecting strategy, RPM/TPM/RPD & cooldowns."""

    def __init__(self, db: RouterDB) -> None:
        self.db = db
        self._rr_lock = threading.Lock()
        self._key_rr_cursors: Dict[str, int] = {}
        self._model_rr_cursors: Dict[str, int] = {}
        # Nginx smooth weighted round-robin state: scope -> {key_id: current_weight}
        self._swrr_state: Dict[str, Dict[int, int]] = {}
        # Prefix-sticky cache affinity: affinity_key -> (key_id, model_id, expires_ts)
        self._affinity: Dict[str, Tuple[int, str, float]] = {}

    def get_affinity(
        self, affinity_key: str, now_ts: Optional[float] = None
    ) -> Optional[Tuple[int, str]]:
        if not affinity_key:
            return None
        ts = now_ts if now_ts is not None else time.time()
        with self._rr_lock:
            entry = self._affinity.get(affinity_key)
            if not entry:
                return None
            key_id, model_id, expires_ts = entry
            if expires_ts <= ts:
                self._affinity.pop(affinity_key, None)
                return None
            return key_id, model_id

    def set_affinity(
        self,
        affinity_key: str,
        key_id: int,
        model_id: str,
        ttl_seconds: int = 600,
        now_ts: Optional[float] = None,
    ) -> None:
        if not affinity_key:
            return
        ts = now_ts if now_ts is not None else time.time()
        expires = ts + max(10, int(ttl_seconds))
        with self._rr_lock:
            if len(self._affinity) >= 2048:
                expired = [k for k, v in self._affinity.items() if v[2] <= ts]
                for k in expired:
                    self._affinity.pop(k, None)
                while len(self._affinity) >= 2048:
                    oldest_key = min(self._affinity.items(), key=lambda kv: kv[1][2])[0]
                    self._affinity.pop(oldest_key, None)
            self._affinity[affinity_key] = (key_id, model_id, expires)

    def clear_affinity(self, affinity_key: Optional[str] = None) -> None:
        with self._rr_lock:
            if affinity_key is not None:
                self._affinity.pop(affinity_key, None)
            else:
                self._affinity.clear()

    def affinity_count(self, now_ts: Optional[float] = None) -> int:
        ts = now_ts if now_ts is not None else time.time()
        with self._rr_lock:
            expired = [k for k, v in self._affinity.items() if v[2] <= ts]
            for k in expired:
                self._affinity.pop(k, None)
            return len(self._affinity)

    def _rotate_list(self, items: List[Any], cursor_map: Dict[str, int], scope: str) -> List[Any]:
        if len(items) <= 1:
            return items
        with self._rr_lock:
            idx = cursor_map.get(scope, 0) % len(items)
            cursor_map[scope] = idx + 1
        return items[idx:] + items[:idx]

    def _order_swrr(self, slots: List[CandidateSlot], scope: str) -> List[CandidateSlot]:
        """Nginx smooth weighted round-robin ordering across healthy candidate keys."""
        if len(slots) <= 1:
            return slots
        with self._rr_lock:
            state = self._swrr_state.setdefault(scope, {})
            active_ids = {s.key.id for s in slots}
            # Remove deleted/unavailable keys from state
            for stale_id in list(state.keys()):
                if stale_id not in active_ids:
                    state.pop(stale_id, None)

            total_weight = sum(max(1, s.key.weight) for s in slots)
            best_slot: Optional[CandidateSlot] = None
            best_cw = -10**9
            for s in slots:
                w = max(1, s.key.weight)
                cw = state.get(s.key.id, 0) + w
                state[s.key.id] = cw
                if cw > best_cw:
                    best_cw = cw
                    best_slot = s
            if best_slot is not None:
                state[best_slot.key.id] -= total_weight

            # Return best_slot first, then the rest ordered by descending current weight
            rest = [s for s in slots if s is not best_slot]
            rest.sort(key=lambda s: state.get(s.key.id, 0), reverse=True)
            return ([best_slot] + rest) if best_slot is not None else slots

    def _order_tier_models(
        self,
        models: Sequence[ModelSpec],
        *,
        model_round_robin: bool,
        strategy: str,
    ) -> List[ModelSpec]:
        if not model_round_robin or strategy == "fill_first":
            return list(models)
        # Group contiguous models by tier and rotate inside each tier
        ordered: List[ModelSpec] = []
        idx = 0
        while idx < len(models):
            tier = models[idx].tier
            group: List[ModelSpec] = []
            while idx < len(models) and models[idx].tier == tier:
                group.append(models[idx])
                idx += 1
            ordered.extend(self._rotate_list(group, self._model_rr_cursors, f"tier:{tier}"))
        return ordered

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
        strategy: str = "round_robin",
        model_round_robin: bool = False,
        affinity_key: Optional[str] = None,
    ) -> List[CandidateSlot]:
        ts = now_ts if now_ts is not None else time.time()
        keys = self.db.list_keys(enabled_only=True)
        if not keys:
            return []

        norm_strategy = strategy if strategy in VALID_STRATEGIES else "round_robin"

        # Fast-path: check prefix-sticky affinity BEFORE advancing RR cursors so affinity hits
        # do not perturb round-robin distribution for unrelated concurrent sessions.
        pinned_slot_first: Optional[CandidateSlot] = None
        if affinity_key:
            pinned = self.get_affinity(affinity_key, now_ts=ts)
            if pinned is not None:
                pinned_key_id, pinned_model_id = pinned
                key_map = {k.id: k for k in keys}
                pk = key_map.get(pinned_key_id)
                pm = next((m for m in models if m.id == pinned_model_id), None)
                if pk is not None and pm is not None and pk.consecutive_errors < 3:
                    caps_ok = (
                        not enforce_capabilities
                        or (
                            (not require_tools or pm.supports_tools)
                            and (not require_json or pm.supports_json_schema)
                            and (not require_vision or pm.supports_vision)
                        )
                    )
                    if caps_ok and self.db.get_cooldown(pk.id, pm.id, now_ts=ts) is None:
                        rpm_u, tpm_u, rpd_u, _ = self.db.get_slot_usage(pk.id, pm.id, now_ts=ts)
                        rpm_lim = pm.effective_rpm_limit()
                        tpm_lim = pm.effective_tpm_limit()
                        rpd_lim = pm.effective_rpd_limit()
                        if (
                            (rpm_lim is None or rpm_u < rpm_lim)
                            and (rpd_lim is None or rpd_u < rpd_lim)
                            and (tpm_lim is None or (tpm_u + est_tokens) <= tpm_lim)
                        ):
                            rpm_ratio = (rpm_u / rpm_lim) if rpm_lim else 0.0
                            tpm_ratio = ((tpm_u + est_tokens) / tpm_lim) if tpm_lim else 0.0
                            rpd_ratio = (rpd_u / rpd_lim) if rpd_lim else 0.0
                            pinned_slot_first = CandidateSlot(
                                key=pk,
                                model=pm,
                                rpm_used=rpm_u,
                                tpm_used=tpm_u,
                                rpd_used=rpd_u,
                                load_score=max(rpm_ratio, tpm_ratio) * 0.65 + rpd_ratio * 0.35,
                            )

        ordered_models = self._order_tier_models(
            models,
            model_round_robin=model_round_robin and pinned_slot_first is None,
            strategy=norm_strategy,
        )

        candidates: List[CandidateSlot] = []
        if pinned_slot_first is not None:
            candidates.append(pinned_slot_first)

        for model_order, spec in enumerate(ordered_models):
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
                if (
                    pinned_slot_first is not None
                    and key.id == pinned_slot_first.key.id
                    and spec.id == pinned_slot_first.model.id
                ):
                    continue
                if self.db.get_cooldown(key.id, spec.id, now_ts=ts) is not None:
                    continue
                rpm_u, tpm_u, rpd_u, _ = self.db.get_slot_usage(key.id, spec.id, now_ts=ts)
                if rpm_limit is not None and rpm_u >= rpm_limit:
                    continue
                if rpd_limit is not None and rpd_u >= rpd_limit:
                    continue
                if tpm_limit is not None and (tpm_u + est_tokens) > tpm_limit:
                    continue

                rpm_ratio = (rpm_u / rpm_limit) if rpm_limit else 0.0
                tpm_ratio = ((tpm_u + est_tokens) / tpm_limit) if tpm_limit else 0.0
                rpd_ratio = (rpd_u / rpd_limit) if rpd_limit else 0.0
                err_penalty = 0.5 if key.consecutive_errors >= 3 else 0.0
                load = (
                    max(rpm_ratio, tpm_ratio) * 0.65
                    + rpd_ratio * 0.35
                    + err_penalty
                    + (model_order * 0.01)
                )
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

            if not tier_slots:
                continue

            # Split healthy keys from degraded keys (>=3 consecutive errors)
            healthy = [s for s in tier_slots if s.key.consecutive_errors < 3]
            degraded = [s for s in tier_slots if s.key.consecutive_errors >= 3]

            def _apply_strategy(group: List[CandidateSlot], scope_suffix: str) -> List[CandidateSlot]:
                if len(group) <= 1 or pinned_slot_first is not None:
                    return group
                if norm_strategy == "fill_first":
                    return sorted(group, key=lambda s: s.key.id)
                if norm_strategy == "least_loaded":
                    return sorted(group, key=lambda s: (s.load_score, s.key.avg_latency_ms))
                if norm_strategy == "weighted_round_robin":
                    return self._order_swrr(group, f"swrr:{spec.id}:{scope_suffix}")
                # Default: round_robin
                return self._rotate_list(group, self._key_rr_cursors, f"rr:{spec.id}:{scope_suffix}")

            candidates.extend(_apply_strategy(healthy, "h"))
            candidates.extend(_apply_strategy(degraded, "d"))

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
            "pacific_day": current_pacific_day(ts),
            "next_pacific_reset_ts": next_pacific_midnight_ts(ts),
            "active_keys": sum(1 for k in keys if k.enabled),
            "total_keys": len(keys),
            "cooldowns": list(cooldowns.values()),
            "models": models_out,
        }
