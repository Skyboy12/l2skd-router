"""OpenAI-compatible /v1 API endpoints (Chat, Responses, Completions/FIM, Embeddings, Audio STT/TTS, Decisions)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from google import genai

from ..adapters.base import UpstreamError
from ..auth import ClientAuthContext, require_client_auth
from ..config import MODEL_CATALOG, VIRTUAL_MODELS
from ..router import GeminiRouter
from ..schemas import (
    ChatCompletionRequest,
    DecisionRequest,
    EmbeddingRequest,
    ResponsesRequest,
    SpeechRequest,
    TextCompletionRequest,
    openai_error_body,
)

router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible API"])


def _get_router(request: Request) -> GeminiRouter:
    return request.app.state.router


async def _run_cancellable(request: Request, coro):
    """Runs an upstream coroutine and cancels it promptly if the HTTP client disconnects."""
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=0.25)
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
                raise UpstreamError(
                    "Client disconnected before response completed.",
                    status_code=499,
                    retryable=False,
                    error_type="client_closed_request",
                )
        return task.result()
    except asyncio.CancelledError:
        task.cancel()
        raise


def _list_model_entries() -> List[Dict[str, Any]]:
    now = int(time.time())
    data: List[Dict[str, Any]] = []
    for vid, meta in VIRTUAL_MODELS.items():
        data.append(
            {
                "id": vid,
                "object": "model",
                "created": now,
                "owned_by": meta["owned_by"],
                "description": meta["description"],
            }
        )
    for alias_id, desc in (
        ("whisper-1", "Alias for Gemini audio transcription pool."),
        ("tts-1", "Alias for Gemini 3.8 Flash-Lite TTS."),
        ("tts-1-hd", "Alias for Gemini 3.8 Flash TTS."),
        ("text-embedding-ada-002", "Alias for gemini-embedding-2."),
        ("text-embedding-3-small", "Alias for gemini-embedding-2."),
        ("text-embedding-3-large", "Alias for gemini-embedding-2."),
    ):
        data.append(
            {
                "id": alias_id,
                "object": "model",
                "created": now,
                "owned_by": "l2skd-router",
                "description": desc,
            }
        )
    for spec in MODEL_CATALOG.values():
        data.append(
            {
                "id": spec.id,
                "object": "model",
                "created": now,
                "owned_by": spec.owned_by,
                "tier": spec.tier,
                "transport": spec.transport,
                "limits": {
                    "rpm": spec.rpm,
                    "tpm": spec.tpm,
                    "rpd": spec.rpd,
                },
            }
        )
    return data


@router.get("/models")
async def list_models(_: ClientAuthContext = Depends(require_client_auth)) -> Dict[str, Any]:
    return {"object": "list", "data": _list_model_entries()}


@router.get("/models/{model_id}")
async def get_model(
    model_id: str, _: ClientAuthContext = Depends(require_client_auth)
) -> JSONResponse:
    for entry in _list_model_entries():
        if entry["id"] == model_id:
            return JSONResponse(entry)
    return JSONResponse(
        status_code=404,
        content=openai_error_body(
            f"The model '{model_id}' does not exist.",
            error_type="invalid_request_error",
            param="model",
            code="model_not_found",
        ),
    )


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    cache_ctrl = (request.headers.get("cache-control") or "").lower()
    bypass_cache = "no-cache" in cache_ctrl or "no-store" in cache_ctrl
    force_chat_cache = (request.headers.get("x-router-response-cache") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    req_dict = body.model_dump(exclude_none=True)
    try:
        coro = gw.route_chat_completion(
            req_dict,
            client_auth=client_auth,
            bypass_response_cache=bypass_cache,
            force_chat_cache=force_chat_cache,
        )
        res = await (coro if body.stream else _run_cancellable(request, coro))
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(
                exc.message,
                error_type=exc.error_type,
                code=f"http_{exc.status_code}",
            ),
        )

    if res.stream is not None:
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **res.headers,
        }
        return StreamingResponse(
            res.stream,
            media_type="text/event-stream",
            headers=headers,
        )

    return JSONResponse(
        content=res.completion.payload if res.completion else {},
        headers=res.headers,
    )


# --- Legacy /v1/completions & FIM Autocomplete ---


@router.post("/completions")
async def text_completions(
    body: TextCompletionRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    raw_prompt = body.prompt if isinstance(body.prompt, str) else "\n".join(str(p) for p in body.prompt)
    if body.suffix is not None:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a Fill-in-the-Middle (FIM) code completion engine. "
                    "Output ONLY the exact code/text that belongs between <PREFIX> and <SUFFIX>. "
                    "Do not repeat the prefix or suffix, and do not wrap output in markdown fences."
                ),
            },
            {
                "role": "user",
                "content": f"<PREFIX>{raw_prompt}<SUFFIX>{body.suffix}<MIDDLE>",
            },
        ]
    else:
        messages = [{"role": "user", "content": raw_prompt}]

    chat_req: Dict[str, Any] = {
        "model": body.model,
        "messages": messages,
        "stream": bool(body.stream),
        "stream_options": body.stream_options,
    }
    for k in ("max_tokens", "temperature", "top_p", "n", "stop", "presence_penalty", "frequency_penalty", "seed", "user"):
        val = getattr(body, k, None)
        if val is not None:
            chat_req[k] = val

    try:
        coro = gw.route_chat_completion(chat_req, client_auth=client_auth)
        res = await (coro if body.stream else _run_cancellable(request, coro))
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type, code=f"http_{exc.status_code}"),
        )

    cmpl_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if res.stream is not None:
        async def _convert_sse() -> AsyncIterator[str]:
            if body.echo and raw_prompt:
                ev = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": body.model,
                    "choices": [{"text": raw_prompt, "index": 0, "logprobs": None, "finish_reason": None}],
                }
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            async for line in res.stream:
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    yield "data: [DONE]\n\n"
                    return
                try:
                    chunk = json.loads(raw)
                except Exception:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    if chunk.get("usage"):
                        ev = {
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": body.model,
                            "choices": [],
                            "usage": chunk["usage"],
                        }
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    continue
                c0 = choices[0]
                delta_text = (c0.get("delta") or {}).get("content") or ""
                finish = c0.get("finish_reason")
                if delta_text or finish:
                    ev = {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": body.model,
                        "choices": [{"text": delta_text, "index": 0, "logprobs": None, "finish_reason": finish}],
                    }
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _convert_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no", **res.headers},
        )

    payload = res.completion.payload if res.completion else {}
    choices_out = []
    for ch in payload.get("choices") or []:
        text = ((ch.get("message") or {}).get("content")) or ""
        if body.echo:
            text = raw_prompt + text
        choices_out.append(
            {
                "text": text,
                "index": ch.get("index", 0),
                "logprobs": None,
                "finish_reason": ch.get("finish_reason") or "stop",
            }
        )
    return JSONResponse(
        content={
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": body.model,
            "choices": choices_out,
            "usage": payload.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        },
        headers=res.headers,
    )


# --- OpenAI Responses API (/v1/responses) ---


def _responses_input_to_messages(
    inp: Any,
    instructions: Optional[str],
    history_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if history_messages:
        messages.extend(dict(m) for m in history_messages)
    if instructions and instructions.strip():
        messages.insert(0, {"role": "system", "content": instructions.strip()})

    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
        return messages

    if isinstance(inp, list):
        pending_tool_calls: List[Dict[str, Any]] = []
        for item in inp:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:16]}"
                pending_tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": (
                                item.get("arguments")
                                if isinstance(item.get("arguments"), str)
                                else json.dumps(item.get("arguments") or {})
                            ),
                        },
                    }
                )
                continue
            if pending_tool_calls:
                messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})
                pending_tool_calls = []
            if itype == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id") or "",
                        "content": item.get("output") if isinstance(item.get("output"), str) else json.dumps(item.get("output")),
                    }
                )
                continue

            role = item.get("role", "user")
            content = item.get("content", "")
            if isinstance(content, list):
                converted_parts = []
                for p in content:
                    if not isinstance(p, dict):
                        continue
                    pt = p.get("type")
                    if pt in ("input_text", "output_text", "text"):
                        converted_parts.append({"type": "text", "text": p.get("text", "")})
                    elif pt in ("input_image", "image_url"):
                        img_url = p.get("image_url")
                        if isinstance(img_url, dict):
                            url_val = img_url.get("url", "")
                        else:
                            url_val = str(img_url or "")
                        if url_val:
                            converted_parts.append({"type": "image_url", "image_url": {"url": url_val}})
                messages.append({"role": role, "content": converted_parts or ""})
            else:
                messages.append({"role": role, "content": str(content)})

        if pending_tool_calls:
            messages.append({"role": "assistant", "content": None, "tool_calls": pending_tool_calls})

    return messages or [{"role": "user", "content": ""}]


def _normalize_responses_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    out: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and "function" in t:
            out.append(t)
        elif t.get("type") == "function" and "name" in t:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
    return out or None


def _build_response_object(
    *,
    resp_id: str,
    created: int,
    model: str,
    output_text: str,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    usage_dict: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    previous_response_id: Optional[str] = None,
) -> Dict[str, Any]:
    output: List[Dict[str, Any]] = []
    if output_text or not tool_calls:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:20]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": output_text, "annotations": []}],
            }
        )
    for tc in tool_calls or []:
        fn = tc.get("function") or {}
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:20]}",
                "type": "function_call",
                "status": "completed",
                "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
            }
        )
    u = usage_dict or {}
    in_tok = int(u.get("prompt_tokens") or 0)
    out_tok = int(u.get("completion_tokens") or 0)
    cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model,
        "previous_response_id": previous_response_id,
        "output": output,
        "output_text": output_text,
        "usage": {
            "input_tokens": in_tok,
            "input_tokens_details": {"cached_tokens": cached_tok},
            "output_tokens": out_tok,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": int(u.get("total_tokens") or (in_tok + out_tok)),
        },
        "metadata": metadata or {},
    }


@router.post("/responses")
async def create_response(
    body: ResponsesRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    history_messages: Optional[List[Dict[str, Any]]] = None
    if body.previous_response_id:
        prev = gw.get_response(body.previous_response_id)
        if prev is None:
            return JSONResponse(
                status_code=404,
                content=openai_error_body(
                    f"Previous response '{body.previous_response_id}' was not found or has expired.",
                    error_type="invalid_request_error",
                    param="previous_response_id",
                    code="response_not_found",
                ),
            )
        history_messages = prev[1]

    messages = _responses_input_to_messages(body.input, body.instructions, history_messages)
    chat_req: Dict[str, Any] = {
        "model": body.model,
        "messages": messages,
        "stream": bool(body.stream),
    }
    if body.temperature is not None:
        chat_req["temperature"] = body.temperature
    if body.top_p is not None:
        chat_req["top_p"] = body.top_p
    if body.max_output_tokens is not None:
        chat_req["max_tokens"] = body.max_output_tokens
    if body.prompt_cache_key:
        chat_req["prompt_cache_key"] = body.prompt_cache_key
    norm_tools = _normalize_responses_tools(body.tools)
    if norm_tools:
        chat_req["tools"] = norm_tools
    if body.tool_choice is not None:
        chat_req["tool_choice"] = body.tool_choice
    if isinstance(body.text, dict) and isinstance(body.text.get("format"), dict):
        chat_req["response_format"] = body.text["format"]
    if isinstance(body.reasoning, dict) and body.reasoning.get("effort"):
        chat_req["reasoning_effort"] = body.reasoning["effort"]

    try:
        coro = gw.route_chat_completion(chat_req, client_auth=client_auth)
        res = await (coro if body.stream else _run_cancellable(request, coro))
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type, code=f"http_{exc.status_code}"),
        )

    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    msg_id = f"msg_{uuid.uuid4().hex[:20]}"
    created = int(time.time())

    if res.stream is not None:
        async def _responses_sse() -> AsyncIterator[str]:
            def _emit(event_name: str, data: Dict[str, Any]) -> str:
                return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            base_resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": body.model,
                "output": [],
            }
            yield _emit("response.created", {"type": "response.created", "response": base_resp})
            yield _emit("response.in_progress", {"type": "response.in_progress", "response": base_resp})

            next_output_index = 0
            msg_opened = False
            msg_output_index: Optional[int] = None
            collected: List[str] = []
            tool_acc: Dict[int, Dict[str, Any]] = {}
            last_usage: Dict[str, Any] = {}

            async for line in res.stream:
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                except Exception:
                    continue
                if isinstance(chunk.get("usage"), dict):
                    last_usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta_obj = choices[0].get("delta") or {}
                text_delta = delta_obj.get("content") or ""
                if text_delta:
                    if not msg_opened:
                        msg_opened = True
                        msg_output_index = next_output_index
                        next_output_index += 1
                        yield _emit(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "output_index": msg_output_index,
                                "item": {
                                    "id": msg_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                },
                            },
                        )
                        yield _emit(
                            "response.content_part.added",
                            {
                                "type": "response.content_part.added",
                                "item_id": msg_id,
                                "output_index": msg_output_index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            },
                        )
                    collected.append(text_delta)
                    yield _emit(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": msg_id,
                            "output_index": msg_output_index,
                            "content_index": 0,
                            "delta": text_delta,
                        },
                    )

                for tc_delta in delta_obj.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    tc_idx = int(tc_delta.get("index", 0))
                    fn_delta = tc_delta.get("function") or {}
                    entry = tool_acc.get(tc_idx)
                    if entry is None:
                        fc_item_id = f"fc_{uuid.uuid4().hex[:20]}"
                        call_id = tc_delta.get("id") or f"call_{uuid.uuid4().hex[:16]}"
                        fn_name = str(fn_delta.get("name") or "")
                        out_idx = next_output_index
                        next_output_index += 1
                        entry = {
                            "item_id": fc_item_id,
                            "call_id": call_id,
                            "name": fn_name,
                            "output_index": out_idx,
                            "arguments": [],
                        }
                        tool_acc[tc_idx] = entry
                        yield _emit(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "output_index": out_idx,
                                "item": {
                                    "id": fc_item_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": call_id,
                                    "name": fn_name,
                                    "arguments": "",
                                },
                            },
                        )
                    else:
                        if tc_delta.get("id") and not entry["call_id"]:
                            entry["call_id"] = str(tc_delta["id"])
                        if fn_delta.get("name") and not entry["name"]:
                            entry["name"] = str(fn_delta["name"])

                    arg_piece = fn_delta.get("arguments")
                    if isinstance(arg_piece, str) and arg_piece:
                        entry["arguments"].append(arg_piece)
                        yield _emit(
                            "response.function_call_arguments.delta",
                            {
                                "type": "response.function_call_arguments.delta",
                                "item_id": entry["item_id"],
                                "output_index": entry["output_index"],
                                "delta": arg_piece,
                            },
                        )

            full_text = "".join(collected)
            if not msg_opened and not tool_acc:
                msg_opened = True
                msg_output_index = next_output_index
                next_output_index += 1
                yield _emit(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": msg_output_index,
                        "item": {
                            "id": msg_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        },
                    },
                )
                yield _emit(
                    "response.content_part.added",
                    {
                        "type": "response.content_part.added",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                )

            if msg_opened and msg_output_index is not None:
                yield _emit(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "text": full_text,
                    },
                )
                yield _emit(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": msg_id,
                        "output_index": msg_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": full_text, "annotations": []},
                    },
                )
                yield _emit(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": msg_output_index,
                        "item": {
                            "id": msg_id,
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                        },
                    },
                )

            assembled_tool_calls: List[Dict[str, Any]] = []
            for tc_idx in sorted(tool_acc.keys()):
                entry = tool_acc[tc_idx]
                args_str = "".join(entry["arguments"]) or "{}"
                assembled_tool_calls.append(
                    {
                        "id": entry["call_id"],
                        "type": "function",
                        "function": {"name": entry["name"], "arguments": args_str},
                    }
                )
                yield _emit(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": entry["item_id"],
                        "output_index": entry["output_index"],
                        "arguments": args_str,
                    },
                )
                yield _emit(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": entry["output_index"],
                        "item": {
                            "id": entry["item_id"],
                            "type": "function_call",
                            "status": "completed",
                            "call_id": entry["call_id"],
                            "name": entry["name"],
                            "arguments": args_str,
                        },
                    },
                )

            final_obj = _build_response_object(
                resp_id=resp_id,
                created=created,
                model=body.model,
                output_text=full_text,
                tool_calls=assembled_tool_calls or None,
                usage_dict=last_usage,
                metadata=body.metadata,
                previous_response_id=body.previous_response_id,
            )
            if body.store is not False:
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": full_text or None,
                }
                if assembled_tool_calls:
                    assistant_msg["tool_calls"] = assembled_tool_calls
                gw.store_response(resp_id, final_obj, messages + [assistant_msg])
            yield _emit("response.completed", {"type": "response.completed", "response": final_obj})
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _responses_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no", **res.headers},
        )

    payload = res.completion.payload if res.completion else {}
    msg = ((payload.get("choices") or [{}])[0]).get("message") or {}
    out_text = msg.get("content") or ""
    tool_calls = msg.get("tool_calls")
    final_obj = _build_response_object(
        resp_id=resp_id,
        created=created,
        model=body.model,
        output_text=out_text,
        tool_calls=tool_calls,
        usage_dict=payload.get("usage"),
        metadata=body.metadata,
        previous_response_id=body.previous_response_id,
    )
    if body.store is not False:
        gw.store_response(resp_id, final_obj, messages + [msg])
    return JSONResponse(content=final_obj, headers=res.headers)


@router.get("/responses/{response_id}")
async def get_response(
    response_id: str,
    request: Request,
    _: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    rec = gw.get_response(response_id)
    if rec is None:
        return JSONResponse(
            status_code=404,
            content=openai_error_body(
                f"Response '{response_id}' not found.",
                error_type="invalid_request_error",
                code="response_not_found",
            ),
        )
    return JSONResponse(content=rec[0])


@router.delete("/responses/{response_id}")
async def delete_response(
    response_id: str,
    request: Request,
    _: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    deleted = gw.delete_response(response_id)
    if not deleted:
        return JSONResponse(
            status_code=404,
            content=openai_error_body(
                f"Response '{response_id}' not found.",
                error_type="invalid_request_error",
                code="response_not_found",
            ),
        )
    return {"id": response_id, "object": "response.deleted", "deleted": True}


# --- Embeddings ---


@router.post("/embeddings")
async def embeddings(
    body: EmbeddingRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    cache_ctrl = (request.headers.get("cache-control") or "").lower()
    bypass_cache = "no-cache" in cache_ctrl or "no-store" in cache_ctrl
    try:
        res = await _run_cancellable(
            request,
            gw.route_embeddings(
                body.model_dump(exclude_none=True),
                client_auth=client_auth,
                bypass_response_cache=bypass_cache,
            ),
        )
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type),
        )
    return JSONResponse(
        content=res.completion.payload if res.completion else {},
        headers=res.headers,
    )


# --- Audio STT (/v1/audio/transcriptions) & TTS (/v1/audio/speech) ---


@router.post("/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    max_mb = max(1, int(gw.settings.max_audio_upload_mb))
    max_bytes = max_mb * 1024 * 1024
    buf = bytearray()
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            return JSONResponse(
                status_code=413,
                content=openai_error_body(
                    f"Uploaded audio file exceeds maximum size of {max_mb} MB.",
                    error_type="invalid_request_error",
                    param="file",
                    code="file_too_large",
                ),
            )
    audio_bytes = bytes(buf)
    if not audio_bytes:
        return JSONResponse(
            status_code=400,
            content=openai_error_body("Uploaded audio file is empty.", param="file"),
        )
    try:
        text, headers = await gw.route_transcription(
            audio_bytes=audio_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type or "audio/wav",
            requested_model=model,
            language=language,
            prompt=prompt,
            client_auth=client_auth,
        )
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type),
        )

    if response_format == "text":
        return PlainTextResponse(content=text, headers=headers)
    if response_format == "verbose_json":
        return JSONResponse(
            content={"task": "transcribe", "language": language or "auto", "text": text},
            headers=headers,
        )
    return JSONResponse(content={"text": text}, headers=headers)


@router.post("/audio/speech")
async def audio_speech(
    body: SpeechRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    gw = _get_router(request)
    cache_ctrl = (request.headers.get("cache-control") or "").lower()
    bypass_cache = "no-cache" in cache_ctrl or "no-store" in cache_ctrl
    try:
        audio_bytes, mime_type, headers = await _run_cancellable(
            request,
            gw.route_speech(
                text=body.input,
                requested_model=body.model,
                voice=body.voice,
                response_format=body.response_format,
                instructions=body.instructions,
                client_auth=client_auth,
                bypass_response_cache=bypass_cache,
            ),
        )
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type),
        )
    return Response(content=audio_bytes, media_type=mime_type, headers=headers)


# --- Gemini Decisions API Proxy ---


@router.post("/decisions")
async def decisions_proxy(
    body: DecisionRequest,
    request: Request,
    client_auth: ClientAuthContext = Depends(require_client_auth),
):
    """Direct proxy for Gemini Decisions API (200 RPM / 10K RPD per model)."""
    gw = _get_router(request)
    keys = gw.db.list_keys(enabled_only=True)
    if not keys:
        return JSONResponse(
            status_code=503,
            content=openai_error_body("No enabled Gemini API keys configured.", error_type="server_error"),
        )
    model_id = body.model.replace("models/", "")
    cache_ctrl = (request.headers.get("cache-control") or "").lower()
    bypass_cache = "no-cache" in cache_ctrl or "no-store" in cache_ctrl
    dec_cache_key: Optional[str] = None
    if gw.is_response_cache_enabled() and not bypass_cache:
        dec_cache_key = gw.response_cache.make_key(
            "decisions",
            {"model": model_id, "input": body.input, "questions": body.questions},
        )
        cached_payload = gw.response_cache.get(dec_cache_key)
        if cached_payload is not None:
            return JSONResponse(
                content=cached_payload,
                headers={
                    "X-Router-Key": "cache",
                    "X-Router-Selected-Model": model_id,
                    "X-Router-Response-Cache": "hit",
                },
            )
    last_err: Optional[str] = None
    start = time.perf_counter()
    for key in keys:
        if gw.db.get_cooldown(key.id, model_id) is not None:
            continue
        client = genai.Client(api_key=key.api_key, http_options={"api_version": "v1beta"})
        try:
            resp = await asyncio.wait_for(
                asyncio.to_thread(
                    client.decisions.create,
                    model=f"models/{model_id}",
                    input=body.input,
                    questions=body.questions,
                    api_version="v1beta",
                ),
                timeout=20.0,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)
            gw.db.record_usage(key.id, model_id, max(20, len(str(body.input)) // 4))
            gw.db.bump_key_stats(key.id, is_error=False)
            gw.db.record_key_latency(key.id, latency_ms)
            gw.db.log_request(
                endpoint="/v1/decisions",
                requested_model=body.model,
                routed_model=model_id,
                tier="decisions",
                transport="decisions",
                classifier="explicit",
                key_label=key.label,
                client_key_name=client_auth.name,
                status_code=200,
                latency_ms=latency_ms,
            )
            payload = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            if dec_cache_key is not None:
                gw.response_cache.set(dec_cache_key, payload, ttl_seconds=120)
            return JSONResponse(
                content=payload,
                headers={
                    "X-Router-Key": key.label,
                    "X-Router-Selected-Model": model_id,
                    "X-Router-Response-Cache": "miss" if dec_cache_key is not None else "bypass",
                },
            )
        except Exception as exc:
            last_err = str(exc)
            gw.db.bump_key_stats(key.id, is_error=True, last_error=last_err)
            gw.scheduler.mark_error(key.id, model_id, 502, last_err)
            continue
    return JSONResponse(
        status_code=502,
        content=openai_error_body(last_err or "Decisions API request failed", error_type="upstream_error"),
    )
