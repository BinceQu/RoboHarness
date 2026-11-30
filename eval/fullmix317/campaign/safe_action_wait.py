"""Experiment-private WS action wait; does not modify the shared protocol.

Only get_action holds its original future across request-timeout checkpoints.
Other calls retain their original timeout. Official episode stop cancels only
this local wait; the simulator retains sole authority to admit physics steps.
"""
from __future__ import annotations
import asyncio
import concurrent.futures
import logging
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4
from client_server.ws.model_client import WsModelClient
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig, _status, _YELLOW
from client_server.ws.protocol.codec import encode_frame
from client_server.ws.protocol.exceptions import ErrorCode, WsError
from client_server.ws.protocol.messages import REQUEST_RESPONSE_PAIRS, MessageType
from client_server.ws.protocol.schemas import Frame
from fleet_common import LOOPBACK_WS_PING_TIMEOUT_S
logger = logging.getLogger(__name__)

class SafePolicyEvalClient(PolicyEvalClient):
    async def request(
        self,
        msg_type: MessageType,
        payload: dict[str, Any],
        *,
        action_case_id: str | None = None,
        trial_id: str | None = None,
        repeat_index: int | None = None,
        step: int = 0,
        timeout_s: float | None = None,
        _reconnect_attempted: bool = False,
        _request_id: str | None = None,
    ) -> Frame:
        expected = REQUEST_RESPONSE_PAIRS.get(msg_type)
        if expected is None and msg_type != MessageType.CLOSE:
            raise ValueError(f"no response pairing for {msg_type}")
        if self._ws is None:
            if self._closed:
                raise RuntimeError("not connected; client is closed")
            if msg_type == MessageType.HELLO:
                raise RuntimeError("not connected; call connect() first")
            if msg_type == MessageType.CLOSE:
                # CLOSE is a courtesy notification; burning the full connect
                # retry budget just to say goodbye would be absurd. No
                # connection means there is nothing to close.
                raise RuntimeError("not connected; nothing to close")
            _status(
                "RECONNECT",
                _YELLOW,
                f"connection to {self.config.url} is closed; reconnecting before {msg_type.value}",
            )
            await self.connect(handshake=True, evaluation_plan=self._evaluation_plan)

        # Retries of the same logical request MUST reuse the request_id: the
        # server keeps a response cache keyed by it, so a retried request that
        # already executed is answered from the cache instead of running twice
        # (update_obs/get_action are not idempotent for stateful policies).
        request_id = _request_id or str(uuid4())
        frame = Frame(
            message_type=msg_type,
            request_id=request_id,
            evaluation_id=self.config.evaluation_id,
            action_case_id=action_case_id,
            trial_id=trial_id,
            repeat_index=repeat_index,
            step=step,
            payload=payload,
        )
        # Encode before touching the connection: a payload the codec rejects
        # is a caller error and must surface directly, not masquerade as a
        # connection failure and trigger a pointless reconnect + retry.
        data = encode_frame(frame)
        if expected is None:
            await self._ws.send(data)
            return frame

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Frame] = loop.create_future()
        self._pending[request_id] = fut
        try:
            await self._ws.send(data)
        except Exception:
            self._pending.pop(request_id, None)
            if not _reconnect_attempted and not self._closed and msg_type != MessageType.HELLO:
                _status("RECONNECT", _YELLOW, f"send failed for {msg_type.value}; reconnecting to {self.config.url}")
                await self._reset_connection_state()
                await self.connect(handshake=True, evaluation_plan=self._evaluation_plan)
                return await self.request(
                    msg_type,
                    payload,
                    action_case_id=action_case_id,
                    trial_id=trial_id,
                    repeat_index=repeat_index,
                    step=step,
                    timeout_s=timeout_s,
                    _reconnect_attempted=True,
                    _request_id=request_id,
                )
            raise
        timeout = timeout_s if timeout_s is not None else self.config.request_timeout_s
        # An action poll may execute a synchronous planner before yielding. Keep
        # its ONE logical RPC/future alive across checkpoints: never replay a
        # stateful get_action under a new request id.
        action_wait = msg_type == MessageType.CALL and payload.get("func_name") == "get_action"
        try:
            while True:
                try:
                    if action_wait:
                        response = await asyncio.wait_for(asyncio.shield(fut), timeout=max(.05, timeout))
                    else:
                        response = await asyncio.wait_for(fut, timeout=timeout)
                    break
                except asyncio.TimeoutError:
                    if action_wait and not fut.done() and not self._closed and self._ws is not None:
                        logger.warning("get_action still pending; keeping request_id=%s, no replay", request_id)
                        continue
                    raise
        except asyncio.TimeoutError as exc:
            self._pending.pop(request_id, None)
            # The server may STILL be executing this request. Dedup only
            # covers retries with the SAME request_id, so callers must treat
            # a timeout as fatal for the trial — re-issuing the logical call
            # under a fresh request_id would execute it a second time
            # (update_obs/get_action are not idempotent for stateful models).
            raise WsError(ErrorCode.TIMEOUT, f"timeout waiting for {expected} (func_name={payload.get('func_name')}, request_id={request_id})") from exc
        except asyncio.CancelledError:
            # Outer cancellation (e.g. KeyboardInterrupt around
            # run_until_complete): wait_for cancels fut, but the _pending
            # entry would otherwise leak until the next disconnect.
            self._pending.pop(request_id, None)
            if action_wait and not fut.done():
                fut.cancel()
            raise
        except Exception:
            self._pending.pop(request_id, None)
            if not action_wait and self._ws is None and not _reconnect_attempted and not self._closed and msg_type != MessageType.HELLO:
                _status(
                    "RECONNECT",
                    _YELLOW,
                    f"connection dropped while waiting for {msg_type.value}; reconnecting to {self.config.url}",
                )
                await self.connect(handshake=True, evaluation_plan=self._evaluation_plan)
                return await self.request(
                    msg_type,
                    payload,
                    action_case_id=action_case_id,
                    trial_id=trial_id,
                    repeat_index=repeat_index,
                    step=step,
                    timeout_s=timeout_s,
                    _reconnect_attempted=True,
                    _request_id=request_id,
                )
            raise
        if expected is not None and response.message_type != expected:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"expected {expected.value}, got {response.message_type.value}",
            )
        return response


class SafeWsModelClient(WsModelClient):
    def __init__(self, *, cancel_action_wait=None, **kwargs):
        fields = PolicyEvalClientConfig.__dataclass_fields__
        config = {key: value for key, value in kwargs.items() if key in fields and value is not None}
        if urlsplit(config['url']).hostname == '127.0.0.1':
            config.setdefault('ws_ping_timeout_s', LOOPBACK_WS_PING_TIMEOUT_S)
        self.cancel_action_wait = cancel_action_wait
        client = SafePolicyEvalClient(PolicyEvalClientConfig(**config))
        super().__init__(client=client, **kwargs)

    def call(self, func_name=None, obs=None, **kwargs):
        if func_name != 'get_action':
            return super().call(func_name=func_name, obs=obs, **kwargs)
        if kwargs:
            raise TypeError('get_action accepts only func_name and obs')
        coro = self._client.call(func_name, obs, trial_id=self.trial_id,
            action_case_id=self.action_case_id, repeat_index=self.repeat_index, step=self._step)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            while True:
                if self.cancel_action_wait is not None and self.cancel_action_wait():
                    future.cancel()
                    raise concurrent.futures.CancelledError('official episode stop cancelled local action wait')
                try:
                    response = future.result(timeout=.25)
                    break
                except concurrent.futures.TimeoutError:
                    if future.done():
                        response = future.result()
                        break
        except BaseException:
            if not future.done():
                future.cancel()
            raise
        self._step += 1
        return response.payload.get('result')
