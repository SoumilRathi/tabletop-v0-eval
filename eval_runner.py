#!/usr/bin/env python3
"""Multi-model direct-API evaluation runner for MuJoCo Playground tabletop_v0.

Runs frontier VLMs (Google Gemini 4, Anthropic Claude 5.5, OpenAI GPT-6.2)
through an identical prompt, calibration card, wrist-camera observation stream,
and 50 Hz primitive executor with prompt caching, deterministic seeding,
per-episode side-by-side GIF recording, JSONL checkpointing, and a hard cost
guard.

Usage examples:
  # Dry run (mock model, $0) to verify the full pipeline end-to-end:
  uv run --no-sync python ../tabletop_eval/eval_runner.py --models=mock --tasks=cube_in_bowl --seeds=0

  # 1-episode smoke test on real models (~$0.20 total):
  uv run --no-sync python ../tabletop_eval/eval_runner.py \
    --models=gemini-4-carbon,claude-opus-5-5,gpt-6.2-astra \
    --tasks=lift_over_wall --seeds=0 --max_cost_usd=2.0

  # Full Option A flagship sweep (2 seeds on 3 baselines + 3 seeds on 5 hard tasks):
  uv run --no-sync python ../tabletop_eval/eval_runner.py \
    --preset=option_a --max_cost_usd=25.0 --resume

  # Print summary table from results.jsonl:
  uv run --no-sync python ../tabletop_eval/eval_runner.py --summarize
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from collections.abc import Mapping
import dataclasses
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("WARP_CACHE_PATH", "/tmp/wp_kernel_cache")

import numpy as np
import requests
import torch

from mujoco_playground.tasks.agentic.tabletop_v0 import agent
from mujoco_playground.tasks.agentic.tabletop_v0 import embodiment
from mujoco_playground.tasks.agentic.tabletop_v0 import env as agentic_env
from mujoco_playground.tasks.agentic.tabletop_v0 import task as agentic_task


# --- Pricing table (USD per 1M tokens, Dec 2026 standard global API rates) ---


@dataclasses.dataclass(frozen=True)
class ModelSpec:
  model_id: str
  provider: str  # "google" | "anthropic" | "openai" | "mock"
  openrouter_id: str
  input_per_m: float
  cached_input_per_m: float
  cache_write_per_m: float
  output_per_m: float  # Includes internal thinking/reasoning tokens.


MODEL_SPECS: dict[str, ModelSpec] = {
    "gemini-4-carbon": ModelSpec(
        "gemini-4-carbon", "google", "google/gemini-4-carbon", 4.00, 0.20, 4.00, 20.00
    ),
    "gemini-4-neon": ModelSpec(
        "gemini-4-neon", "google", "google/gemini-4-neon", 3.00, 0.15, 3.00, 15.00
    ),
    "gemini-4-hydrogen": ModelSpec(
        "gemini-4-hydrogen", "google", "google/gemini-4-hydrogen", 1.50, 0.075, 1.50, 7.50
    ),
    "claude-opus-5-5": ModelSpec(
        "claude-opus-5-5", "anthropic", "anthropic/claude-opus-5.5", 4.00, 0.20, 5.00, 20.00
    ),
    "claude-sonnet-5-5": ModelSpec(
        "claude-sonnet-5-5", "anthropic", "anthropic/claude-sonnet-5.5", 2.00, 0.10, 2.50, 10.00
    ),
    "gpt-6.2-astra": ModelSpec(
        "gpt-6.2-astra", "openai", "openai/gpt-6.2-astra", 8.00, 0.40, 8.00, 40.00
    ),
    "gpt-6.2-sol": ModelSpec(
        "gpt-6.2-sol", "openai", "openai/gpt-6.2-sol", 2.00, 0.10, 2.00, 10.00
    ),
    "mock": ModelSpec("mock", "mock", "mock", 0.0, 0.0, 0.0, 0.0),
}

BASELINE_TASKS = ("cube_in_bowl", "stack3", "usb_in_port")
HARD_TASKS = (
    "pick_in_clutter",
    "reverse_stack",
    "lift_over_wall",
    "swap_containers",
    "angled_usb_in_port",
)

PRESETS: dict[str, dict[str, Any]] = {
    "option_a": {
        "models": ["gemini-4-carbon", "claude-opus-5-5", "gpt-6.2-astra"],
        "task_seeds": {
            **{t: [0, 1] for t in BASELINE_TASKS},
            **{t: [0, 1, 2] for t in HARD_TASKS},
        },
    },
    "option_a_plus_neon": {
        "models": [
            "gemini-4-carbon",
            "gemini-4-neon",
            "claude-opus-5-5",
            "gpt-6.2-astra",
        ],
        "task_seeds": {
            **{t: [0, 1] for t in BASELINE_TASKS},
            **{t: [0, 1, 2] for t in HARD_TASKS},
        },
    },
    "option_b": {
        "models": ["gemini-4-neon", "claude-sonnet-5-5", "gpt-6.2-sol"],
        "task_seeds": {
            **{t: [0, 1] for t in BASELINE_TASKS},
            **{t: [0, 1, 2] for t in HARD_TASKS},
        },
    },
}


# --- Unified System Prompt (identical across all models & providers) ---------

SYSTEM_PROMPT = r"""# Tabletop Arm Agent Instructions

You control a robot arm with a parallel jaw gripper and a wrist camera.
On every turn you receive the current wrist camera image (`wrist_cam.png`, 2x
upscaled and annotated with a 2 cm world-XY metric grid at height `grid_z`, a
cyan `+` pinch crosshair, cyan `[ + ]` jaw brackets along the jaw-closing axis,
and a green line along the gripper's `yaw_deg` object axis) plus a JSON
observation. Turn 1 also includes `calibration.png` showing the coordinate
frame, jaw angles, and metric scale bar.

## Output Format (Strict)

Reply ONLY with a single fenced ```python block containing:
- `# Plan:` on Turn 1 (one concise sentence stating your strategy)
- `# Thought:` on every turn (one concise sentence stating what you see and what you will do next)
- One or more `robot.*(...)` calls to execute this turn.

Do not output prose outside the code block. Once you visually verify in the
updated wrist camera image that the task goal is satisfied, return
`robot.done()`.

## Visual Coordinate Reference Table

| Axis / Reticle Element | Camera View Direction | Physical Meaning |
|---|---|---|
| `+X` | **UP** (top of image) | Away from robot base |
| `-X` | **DOWN** (bottom of image) | Towards robot base |
| `+Y` | **LEFT** (left of image) | World left |
| `-Y` | **RIGHT** (right of image) | World right |
| `+Z` | Height above table | Vertical lift (away from surface) |
| `-Z` | Down towards table | Vertical descent (towards surface) |
| `yaw_deg = 0°` | Vertical (along `+X` / UP) | Object axis \|\| X; jaws close L-R (along Y) |
| `yaw_deg = 45°` | Diagonal (NE-SW) | Object axis diagonal; jaws close diagonal |
| `yaw_deg = 90°` | Horizontal (along `+Y` / LEFT) | Object axis \|\| Y; jaws close F-B (along X) |
| `pitch_deg = 90°` | Straight down (-Z) | Top-down grasp / place |
| `pitch_deg < 60°` | Tilted / horizontal | Coaxial approach along finger axis |
| Cyan `+` crosshair | At pinch site projection | Current 3D pinch center |
| Cyan `[ + ]` brackets | Along jaw-closing axis | Current jaw opening and closing line |
| Green line | Between jaw brackets | Current object long-axis orientation |
| Yellow numbers | At grid line intersections | World (X, Y) coordinates in centimetres |

## Code-as-Policies API

Always stay inside the observation's `workspace` box (`[x, y, z]` in metres).
Standard Python loops, arithmetic, and conditionals work inside the code block.

```python
# 1. Inspect a region from above (or with an angled pitch)
robot.look_at(x=0.30, y=-0.04, z=0.14, grid_z=0.015)

# 2. Pick-and-place / stacking with world (x, y) or normalized wrist-cam (u, v) in [0, 1]
robot.grasp(x=0.30, y=0.02, z=0.015, yaw_deg=-35, verify_grasp=True)
robot.grasp(x=0.30, y=0.02, z=0.015, yaw_deg=0, opening=0.45, hover=0.08)
robot.place(x=0.32, y=0.08, z=0.075)
robot.place(x=0.32, y=0.08, z=0.030, opening=0.45, clearance=0.002)
robot.place_until_contact(x=0.32, y=0.08, z=0.015, max_lag=0.012, relief=0.002)

# 3. Direct 6-DoF Cartesian, parabolic arc transport, & guarded contact moves
robot.goto(x=0.28, y=0.05, z=0.04, yaw_deg=0, arc_z=0.14, speed=0.10)
robot.move_by(dx=0.02, dy=0.0, dz=-0.01, dyaw_deg=5, speed=0.04)
robot.move_until_contact(dz=-0.06, speed=0.03, max_lag=0.012, relief=0.002)
robot.gripper(0.5)                       # jaw opening: 0 = closed, 1 = open
robot.close_gripper(verify_grasp=True)   # = gripper(0.0, verify_grasp=True)
robot.open_gripper()                     # = gripper(1.0)

# 4. Non-prehensile sweep/push from (x0, y0) to (x1, y1) with closed jaws
robot.sweep(x0=0.25, y0=-0.08, x1=0.22, y1=0.0, z=0.02)

# 5. Return to overview camera pose (does not end episode)
robot.home()

# 6. Declare task completion after visually verifying the goal
robot.done()
```

## Primitives & Closed-Loop Strategy

- **Chaining & verification**: You may chain multiple primitives in one turn
  (for example `grasp` + `place` + `home`), or step turn-by-turn when fine
  alignment is needed. Pass `verify_grasp=True` on rigid objects so the 50 Hz
  executor aborts cleanly with `status="grasp_failed"` if jaws close empty or
  the object slips during transit.
- **Tight spaces & clutter**: Default `grasp` opens jaws fully (~9.5 cm). Pass
  `opening=0.45`–`0.55` to fit between nearby obstacles or inside containers, or
  clear blocking objects out of the way first.
- **Obstacle clearance (`arc_z`)**: Optional on `grasp`, `place`, `goto`, and
  `place_until_contact`. Shapes Z into a smooth parabolic arc peaking at `arc_z`
  at mid-flight without stopping mid-air.
- **Pixel targets `(u, v)`**: Passing normalized `u, v` in `[0, 1]` casts the
  camera ray onto horizontal plane `z_plane` (defaults to `z` for `grasp`,
  `z - 0.015` for `place`, `grid_z` for `goto`/`look_at`). Positions read off
  the oblique home overview are accurate to ~1–2 cm; call `robot.look_at(...)`
  for sub-cm precision when needed.
- **Surface placement**: Pass `clearance=0.002` to `robot.place(...)` or use
  `robot.place_until_contact(...)` when placing gently onto the table or a cube.
- **Feedback fields**: `turn` / `max_turns`, `status` (`reset`, `done`,
  `contact`, `grasp_failed`), `gripper` (0 closed to 1 open), `holding` (bool),
  `stopped_on_contact` / `contact_pos`, `ee_pos`, `yaw_deg`, `pitch_deg`.
  Always call `robot.home()` before calling `robot.done()` if the goal isn't
  clearly visible in the current close-up frame.
"""


# --- Token usage & provider clients ------------------------------------------


@dataclasses.dataclass
class TurnUsage:
  input_tokens: int = 0
  cached_input_tokens: int = 0
  cache_write_tokens: int = 0
  output_tokens: int = 0
  reasoning_tokens: int = 0
  reported_cost_usd: float | None = None

  def cost_usd(self, spec: ModelSpec) -> float:
    if self.reported_cost_usd is not None:
      return self.reported_cost_usd
    return (
        self.input_tokens * spec.input_per_m
        + self.cached_input_tokens * spec.cached_input_per_m
        + self.cache_write_tokens * spec.cache_write_per_m
        + self.output_tokens * spec.output_per_m
    ) / 1_000_000.0


@dataclasses.dataclass
class ChatTurn:
  role: str  # "user" | "assistant"
  text: str
  images_b64: list[tuple[str, str]] = dataclasses.field(
      default_factory=list
  )  # [(label, base64_png), ...]


def _encode_png(path: str | Path) -> str:
  return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _post_with_retries(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: tuple[float, float] = (15.0, 180.0),
    max_retries: int = 3,
) -> dict[str, Any]:
  last_err: Exception | None = None
  for attempt in range(max_retries):
    try:
      resp = requests.post(
          url, headers=headers, json=payload, timeout=timeout
      )
      if resp.status_code == 200:
        return resp.json()
      if resp.status_code in (429, 500, 502, 503, 504):
        wait = min(30.0, 2.0 ** (attempt + 1))
        print(
            f"  [retry {attempt+1}/{max_retries}] HTTP {resp.status_code}:"
            f" {resp.text[:200]} (sleeping {wait:.0f}s)",
            flush=True,
        )
        time.sleep(wait)
        last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
        continue
      raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
    except requests.RequestException as exc:
      wait = min(30.0, 2.0 ** (attempt + 1))
      print(
          f"  [retry {attempt+1}/{max_retries}] {exc} (sleeping {wait:.0f}s)",
          flush=True,
      )
      time.sleep(wait)
      last_err = exc
  assert last_err is not None
  raise last_err


class BaseModelClient:
  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    self.spec = spec
    self.effort = effort

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    raise NotImplementedError


def _select_image_turns(
    history: list[ChatTurn], keep_recent_images: int
) -> set[int]:
  """Always keeps Turn 0 (calibration + initial view) + last N user images."""
  user_idxs = [i for i, t in enumerate(history) if t.role == "user"]
  keep = set(user_idxs[:1]) | set(user_idxs[-keep_recent_images:])
  return keep


class GoogleClient(BaseModelClient):
  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    super().__init__(spec, effort)
    self._api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get(
        "GOOGLE_API_KEY"
    )
    if not self._api_key:
      raise RuntimeError(
          "GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set."
      )

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    keep = _select_image_turns(history, keep_recent_images)
    contents: list[dict[str, Any]] = []
    for idx, turn in enumerate(history):
      role = "user" if turn.role == "user" else "model"
      parts: list[dict[str, Any]] = []
      if idx in keep:
        for label, b64 in turn.images_b64:
          parts.append({"text": f"[Image: {label}]"})
          parts.append(
              {"inline_data": {"mime_type": "image/png", "data": b64}}
          )
      parts.append({"text": turn.text})
      contents.append({"role": role, "parts": parts})

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{self.spec.model_id}:streamGenerateContent?alt=sse"
    )
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": 16384,
            "thinkingConfig": {
                "thinkingLevel": self.effort,
                "includeThoughts": True,
            },
        },
    }
    headers = {
        "x-goog-api-key": self._api_key,
        "Content-Type": "application/json",
    }
    last_err: Exception | None = None
    text_chunks: list[str] = []
    meta: dict[str, Any] = {}
    for attempt in range(3):
      text_chunks = []
      meta = {}
      try:
        with requests.post(
            url, headers=headers, json=payload, timeout=(15.0, 120.0), stream=True
        ) as resp:
          if resp.status_code in (429, 500, 502, 503, 504):
            wait = min(30.0, 2.0 ** (attempt + 1))
            print(
                f"  [retry {attempt+1}/3] HTTP {resp.status_code}:"
                f" {resp.text[:200]} (sleeping {wait:.0f}s)",
                flush=True,
            )
            time.sleep(wait)
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            continue
          if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:800]}")
          for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
              continue
            body = raw_line[5:].strip()
            if not body or body == "[DONE]":
              continue
            chunk = json.loads(body)
            if chunk.get("usageMetadata"):
              meta = chunk["usageMetadata"]
            cands = chunk.get("candidates") or []
            if cands:
              for p in cands[0].get("content", {}).get("parts") or []:
                if "text" in p and not p.get("thought"):
                  text_chunks.append(p["text"])
        last_err = None
        break
      except requests.RequestException as exc:
        wait = min(30.0, 2.0 ** (attempt + 1))
        print(
            f"  [retry {attempt+1}/3] {exc} (sleeping {wait:.0f}s)",
            flush=True,
        )
        time.sleep(wait)
        last_err = exc
    if last_err is not None:
      raise last_err
    text = "".join(text_chunks).strip()
    prompt_tok = int(meta.get("promptTokenCount", 0))
    cached_tok = int(meta.get("cachedContentTokenCount", 0))
    cand_tok = int(meta.get("candidatesTokenCount", 0))
    thought_tok = int(meta.get("thoughtsTokenCount", 0))
    usage = TurnUsage(
        input_tokens=max(0, prompt_tok - cached_tok),
        cached_input_tokens=cached_tok,
        cache_write_tokens=0,
        output_tokens=cand_tok + thought_tok,
        reasoning_tokens=thought_tok,
    )
    return text, usage


class AnthropicClient(BaseModelClient):
  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    super().__init__(spec, effort)
    self._api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not self._api_key:
      raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    keep = _select_image_turns(history, keep_recent_images)
    messages: list[dict[str, Any]] = []
    # Place a prompt-cache breakpoint on the second-to-last user message so
    # earlier turns (including calibration.png and prior wrist views) hit cache.
    user_idxs = [i for i, t in enumerate(history) if t.role == "user"]
    cache_turn_idx = user_idxs[-2] if len(user_idxs) >= 2 else None

    for idx, turn in enumerate(history):
      blocks: list[dict[str, Any]] = []
      if idx in keep:
        for label, b64 in turn.images_b64:
          blocks.append({"type": "text", "text": f"[Image: {label}]"})
          blocks.append({
              "type": "image",
              "source": {
                  "type": "base64",
                  "media_type": "image/png",
                  "data": b64,
              },
          })
      text_block: dict[str, Any] = {"type": "text", "text": turn.text}
      if idx == cache_turn_idx:
        text_block["cache_control"] = {"type": "ephemeral"}
      blocks.append(text_block)
      messages.append({"role": turn.role, "content": blocks})

    payload: dict[str, Any] = {
        "model": self.spec.model_id,
        "max_tokens": 16384,
        "output_config": {"effort": self.effort},
        "system": [{
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }],
        "messages": messages,
    }
    data = _post_with_retries(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        payload=payload,
    )
    text_parts = [
        b["text"]
        for b in data.get("content", [])
        if b.get("type") == "text" and "text" in b
    ]
    text = "\n".join(text_parts).strip()
    u = data.get("usage") or {}
    usage = TurnUsage(
        input_tokens=int(u.get("input_tokens", 0)),
        cached_input_tokens=int(u.get("cache_read_input_tokens", 0)),
        cache_write_tokens=int(u.get("cache_creation_input_tokens", 0)),
        output_tokens=int(u.get("output_tokens", 0)),
        reasoning_tokens=0,
    )
    return text, usage


class OpenAIClient(BaseModelClient):
  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    super().__init__(spec, effort)
    self._api_key = os.environ.get("OPENAI_API_KEY")
    if not self._api_key:
      raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    keep = _select_image_turns(history, keep_recent_images)
    items: list[dict[str, Any]] = []
    for idx, turn in enumerate(history):
      if turn.role == "user":
        content: list[dict[str, Any]] = []
        if idx in keep:
          for label, b64 in turn.images_b64:
            content.append({"type": "input_text", "text": f"[Image: {label}]"})
            content.append({
                "type": "input_image",
                "image_url": f"data:image/png;base64,{b64}",
            })
        content.append({"type": "input_text", "text": turn.text})
        items.append({"role": "user", "content": content})
      else:
        items.append({
            "role": "assistant",
            "content": [{"type": "output_text", "text": turn.text}],
        })

    payload: dict[str, Any] = {
        "model": self.spec.model_id,
        "instructions": system_prompt,
        "input": items,
        "reasoning": {"effort": self.effort},
        "max_output_tokens": 16384,
    }
    data = _post_with_retries(
        "https://api.openai.com/v1/responses",
        headers={
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        },
        payload=payload,
    )
    text_parts: list[str] = []
    for out_item in data.get("output") or []:
      if out_item.get("type") == "message":
        for c in out_item.get("content") or []:
          if c.get("type") == "output_text" and "text" in c:
            text_parts.append(c["text"])
    text = "\n".join(text_parts).strip()
    if not text and "output_text" in data:
      text = str(data["output_text"]).strip()
    u = data.get("usage") or {}
    in_tok = int(u.get("input_tokens", 0))
    cached_tok = int(
        (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    )
    out_tok = int(u.get("output_tokens", 0))
    reas_tok = int(
        (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
    )
    usage = TurnUsage(
        input_tokens=max(0, in_tok - cached_tok),
        cached_input_tokens=cached_tok,
        cache_write_tokens=0,
        output_tokens=out_tok,
        reasoning_tokens=reas_tok,
    )
    return text, usage


class OpenRouterClient(BaseModelClient):
  """Unified OpenRouter client (0% token markup, supports prompt caching)."""

  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    super().__init__(spec, effort)
    self._api_key = os.environ.get("OPENROUTER_API_KEY")
    if not self._api_key:
      raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    keep = _select_image_turns(history, keep_recent_images)
    is_anthropic = self.spec.provider == "anthropic"
    user_idxs = [i for i, t in enumerate(history) if t.role == "user"]
    cache_turn_idx = user_idxs[-2] if (is_anthropic and len(user_idxs) >= 2) else None

    sys_part: dict[str, Any] = {"type": "text", "text": system_prompt}
    if is_anthropic:
      sys_part["cache_control"] = {"type": "ephemeral"}
    messages: list[dict[str, Any]] = [{"role": "system", "content": [sys_part]}]

    for idx, turn in enumerate(history):
      if turn.role == "user":
        content: list[dict[str, Any]] = []
        if idx in keep:
          for label, b64 in turn.images_b64:
            content.append({"type": "text", "text": f"[Image: {label}]"})
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            })
        t_part: dict[str, Any] = {"type": "text", "text": turn.text}
        if idx == cache_turn_idx:
          t_part["cache_control"] = {"type": "ephemeral"}
        content.append(t_part)
        messages.append({"role": "user", "content": content})
      else:
        messages.append({"role": "assistant", "content": turn.text})

    payload: dict[str, Any] = {
        "model": self.spec.openrouter_id,
        "messages": messages,
        "max_tokens": 16384,
        "reasoning": {"effort": self.effort},
        "usage": {"include": True},
    }
    data = _post_with_retries(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "mujoco-playground-tabletop-v0-eval",
        },
        payload=payload,
    )
    choices = data.get("choices") or []
    if not choices:
      raise RuntimeError(f"OpenRouter returned no choices: {data}")
    msg = choices[0].get("message") or {}
    text = str(msg.get("content") or "").strip()
    u = data.get("usage") or {}
    in_tok = int(u.get("prompt_tokens", 0))
    cached_tok = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    out_tok = int(u.get("completion_tokens", 0))
    reas_tok = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    rep_cost = float(u["cost"]) if "cost" in u and u["cost"] is not None else None
    usage = TurnUsage(
        input_tokens=max(0, in_tok - cached_tok),
        cached_input_tokens=cached_tok,
        cache_write_tokens=0,
        output_tokens=out_tok,
        reasoning_tokens=reas_tok,
        reported_cost_usd=rep_cost,
    )
    return text, usage


class MockClient(BaseModelClient):
  """Zero-cost mock client for end-to-end harness verification."""

  def __init__(self, spec: ModelSpec, effort: str = "medium"):
    super().__init__(spec, effort)
    self._calls = 0

  def generate(
      self,
      system_prompt: str,
      history: list[ChatTurn],
      keep_recent_images: int = 4,
  ) -> tuple[str, TurnUsage]:
    del system_prompt, history, keep_recent_images
    self._calls += 1
    if self._calls == 1:
      text = (
          "```python\n"
          "# Plan: Mock test move to verify wrist rendering and executor.\n"
          "# Thought: Inspecting workspace center then returning home.\n"
          "robot.look_at(x=0.30, y=0.0, z=0.18)\n"
          "robot.home()\n"
          "```"
      )
    else:
      text = (
          "```python\n"
          "# Thought: Mock episode finished.\n"
          "robot.done()\n"
          "```"
      )
    return text, TurnUsage(input_tokens=100, output_tokens=30)


def make_client(
    model_id: str, effort: str, via: str = "auto"
) -> BaseModelClient:
  if model_id not in MODEL_SPECS:
    raise ValueError(
        f"Unknown model {model_id!r}; supported: {sorted(MODEL_SPECS)}"
    )
  spec = MODEL_SPECS[model_id]
  if spec.provider == "mock":
    return MockClient(spec, effort=effort)
  if via == "openrouter" or (
      via == "auto" and os.environ.get("OPENROUTER_API_KEY")
  ):
    return OpenRouterClient(spec, effort=effort)
  if spec.provider == "google":
    return GoogleClient(spec, effort=effort)
  if spec.provider == "anthropic":
    return AnthropicClient(spec, effort=effort)
  if spec.provider == "openai":
    return OpenAIClient(spec, effort=effort)
  return MockClient(spec, effort=effort)


# --- Direct-API tabletop_v0 Backend ------------------------------------------


_STRIP_OBS_KEYS = (
    "success",
    "wrist_cam_path",
    "wrist_cam_trajectory_path",
    "rollout_gif_path",
    "report_path",
    "calibration_image",
)


class DirectAPIBackend(agent.BridgeBackend):
  """In-process tabletop_v0 backend driving a VLM directly via provider API."""

  def __init__(
      self,
      *,
      client: BaseModelClient,
      task_prompt: str,
      bridge_dir: str,
      emb: embodiment.Embodiment | str,
      max_turns: int = 10,
      keep_recent_images: int = 4,
  ):
    super().__init__(
        task_prompt=task_prompt,
        bridge_dir=bridge_dir,
        http_port=0,
        emb=emb,
        max_turns=max_turns,
    )
    self._client = client
    self._keep_recent_images = keep_recent_images
    self._chat: list[ChatTurn] = []
    self.total_usage = TurnUsage()
    self.api_secs = 0.0
    self.grasp_failures = 0
    self.contact_stops = 0
    self.parse_errors = 0
    self.thoughts: list[str] = []
    self.end_reason = "running"

  def _sanitize_obs(self, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k not in _STRIP_OBS_KEYS}

  def plan(self, obs: Mapping[str, Any]) -> agent.Plan | None:
    if self._done or (0 < self._max_turns <= self._turn):
      if self.end_reason == "running":
        self.end_reason = "max_turns"
      self._done = True
      return None

    with self._lock:
      payload = dict(self._payload)
    if not payload:
      payload = self._write_turn_files(obs, "reset", False, event="reset")

    if payload.get("success"):
      self.end_reason = "success"
      self._done = True
      return None

    status = str(payload.get("status", ""))
    if status == "grasp_failed":
      self.grasp_failures += 1
    if payload.get("stopped_on_contact"):
      self.contact_stops += 1

    images: list[tuple[str, str]] = []
    if not self._chat:
      cal_path = self._dir / "calibration.png"
      if cal_path.exists():
        images.append(("calibration.png", _encode_png(cal_path)))
    wrist_path = self._dir / "wrist_cam.png"
    if wrist_path.exists():
      images.append(("wrist_cam.png", _encode_png(wrist_path)))

    clean_obs = self._sanitize_obs(payload)
    user_text = (
        f"TURN {self._turn + 1}/{self._max_turns}\n"
        f"OBSERVATION:\n{json.dumps(clean_obs, indent=1)}\n\n"
        "Respond with a single ```python code block containing your `# Thought:`"
        " and `robot.*` calls."
    )
    self._chat.append(ChatTurn(role="user", text=user_text, images_b64=images))

    t0 = time.perf_counter()
    reply, usage = self._client.generate(
        SYSTEM_PROMPT,
        self._chat,
        keep_recent_images=self._keep_recent_images,
    )
    self.api_secs += time.perf_counter() - t0
    self.total_usage.input_tokens += usage.input_tokens
    self.total_usage.cached_input_tokens += usage.cached_input_tokens
    self.total_usage.cache_write_tokens += usage.cache_write_tokens
    self.total_usage.output_tokens += usage.output_tokens
    self.total_usage.reasoning_tokens += usage.reasoning_tokens
    if usage.reported_cost_usd is not None:
      self.total_usage.reported_cost_usd = (
          (self.total_usage.reported_cost_usd or 0.0) + usage.reported_cost_usd
      )
    self._chat.append(ChatTurn(role="assistant", text=reply))

    self._turn += 1
    strat, thought = agent._extract_plan_metadata(reply)  # pylint: disable=protected-access
    if strat:
      self._strategy = strat
    if thought:
      self._last_thought = thought
      self.thoughts.append(f"T{self._turn}: {thought}")

    try:
      if not reply.strip():
        raise ValueError("empty response (no code block)")
      raw_plan = agent.parse_plan(reply)
      if not raw_plan:
        raise ValueError("no robot.* calls found in response")
    except Exception as exc:  # pylint: disable=broad-except
      self.parse_errors += 1
      self.thoughts.append(f"T{self._turn} [parse_error]: {exc}")
      self._chat.append(
          ChatTurn(
              role="user",
              text=(
                  f"Your previous reply could not be parsed ({exc}). Reply with"
                  " a valid ```python block calling `robot.*(...)` primitives"
                  " only."
              ),
          )
      )
      if self._turn >= self._max_turns:
        self.end_reason = "max_turns"
        self._done = True
        return None
      # Issue a no-op home/hold observation cycle via empty plan? Better: return
      # immediately after re-querying once without stepping the arm.
      t1 = time.perf_counter()
      reply2, usage2 = self._client.generate(
          SYSTEM_PROMPT,
          self._chat,
          keep_recent_images=self._keep_recent_images,
      )
      self.api_secs += time.perf_counter() - t1
      self.total_usage.input_tokens += usage2.input_tokens
      self.total_usage.cached_input_tokens += usage2.cached_input_tokens
      self.total_usage.cache_write_tokens += usage2.cache_write_tokens
      self.total_usage.output_tokens += usage2.output_tokens
      self.total_usage.reasoning_tokens += usage2.reasoning_tokens
      if usage2.reported_cost_usd is not None:
        self.total_usage.reported_cost_usd = (
            (self.total_usage.reported_cost_usd or 0.0)
            + usage2.reported_cost_usd
        )
      self._chat.append(ChatTurn(role="assistant", text=reply2))
      try:
        raw_plan = agent.parse_plan(reply2)
      except Exception as exc2:  # pylint: disable=broad-except
        self.parse_errors += 1
        self.end_reason = f"parse_error: {exc2}"
        self._done = True
        return None

    has_done = any(item.get("op") == "done" for item in raw_plan)
    plan = [item for item in raw_plan if item.get("op") != "done"]
    plan = self._resolve(plan, obs)
    self._last_plan = list(plan)
    for item in plan:
      op = item.get("op", "goto")
      if op == "home":
        self.grid_z = agent.GRID_Z
      elif "grid_z" in item:
        self.grid_z = float(item["grid_z"])
      elif "z_plane" in item:
        self.grid_z = float(item["z_plane"])
    if has_done or not plan:
      self.end_reason = "agent_done"
      self._done = True
    elif 0 < self._max_turns <= self._turn:
      self.end_reason = "max_turns"
      self._done = True
    return plan or None


# --- Episode runner & summary ------------------------------------------------


def _reward(ts: Any) -> float:
  if ts.reward is None:
    return 0.0
  val = ts.reward["reward"] if isinstance(ts.reward, dict) else ts.reward
  return float(np.asarray(val).reshape(-1)[0])


def run_episode(
    *,
    model_id: str,
    effort: str,
    via: str,
    task_name: str,
    robot: str,
    seed: int,
    max_turns: int,
    out_dir: Path,
    record_gif: bool = True,
) -> dict[str, Any]:
  spec = agentic_task.TASKS[task_name]
  emb = embodiment.get(robot)
  ep_tag = f"{model_id}__{task_name}__s{seed}"
  ep_dir = out_dir / "episodes" / ep_tag
  ep_dir.mkdir(parents=True, exist_ok=True)
  gif_path = str(ep_dir / "rollout.gif") if record_gif else ""

  client = make_client(model_id, effort=effort, via=via)
  env = agentic_env.create_sim_env(
      task=task_name, robot=robot, episode_length_secs=300.0
  )
  backend = DirectAPIBackend(
      client=client,
      task_prompt=spec.prompt,
      bridge_dir=str(ep_dir),
      emb=emb,
      max_turns=max_turns,
  )
  policy = agent.AgentPolicy(
      backend, emb, dt=env.device_layer.control_timestep, speed_scale=1.0
  )
  recorder = (
      agent.VideoRecorder(env, gif_path, emb, task_name=task_name)
      if record_gif
      else None
  )

  t_start = time.perf_counter()
  success, steps, idle_steps = False, 0, 0
  try:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ts = env.reset()
    policy.reset(ts.observation)
    if recorder is not None:
      recorder.record(ts.observation, policy, steps, success)
    while not ts.last():
      action = policy.step(ts.observation, success)
      ts = env.step({"action": action})
      steps += 1
      success = success or (_reward(ts) >= 1.0)
      if recorder is not None:
        stride = 2 if policy.executor.busy else 50
        if steps % stride == 0 or ts.last():
          recorder.record(ts.observation, policy, steps, success)
      idle_steps = idle_steps + 1 if (policy.idle and backend.exhausted) else 0
      if not policy.executor.busy and success:
        backend.end_reason = "success"
        break
      if idle_steps > 25:
        break
    policy.finish(ts.observation, success)
    if recorder is not None:
      recorder.record(ts.observation, policy, steps, success)
  finally:
    if recorder is not None:
      recorder.close()
    backend.close()
    env.close()

  wall_secs = time.perf_counter() - t_start
  u = backend.total_usage
  cost = u.cost_usd(MODEL_SPECS[model_id])
  return {
      "model": model_id,
      "provider": MODEL_SPECS[model_id].provider,
      "effort": effort,
      "task": task_name,
      "robot": robot,
      "seed": seed,
      "success": bool(success),
      "turns": int(backend._turn),  # pylint: disable=protected-access
      "sim_steps": int(steps),
      "grasp_failures": int(backend.grasp_failures),
      "contact_stops": int(backend.contact_stops),
      "parse_errors": int(backend.parse_errors),
      "end_reason": backend.end_reason,
      "wall_secs": round(wall_secs, 2),
      "api_secs": round(backend.api_secs, 2),
      "input_tokens": u.input_tokens,
      "cached_input_tokens": u.cached_input_tokens,
      "cache_write_tokens": u.cache_write_tokens,
      "output_tokens": u.output_tokens,
      "reasoning_tokens": u.reasoning_tokens,
      "cost_usd": round(cost, 4),
      "gif_path": gif_path,
      "bridge_dir": str(ep_dir),
      "thoughts": backend.thoughts,
  }


def load_results(results_path: Path) -> list[dict[str, Any]]:
  if not results_path.exists():
    return []
  rows = []
  for line in results_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line:
      rows.append(json.loads(line))
  return rows


def render_summary(results: list[dict[str, Any]]) -> str:
  if not results:
    return "No results found.\n"
  models = list(dict.fromkeys(r["model"] for r in results))
  tasks = list(dict.fromkeys(r["task"] for r in results))
  by_mt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
  for r in results:
    by_mt[(r["model"], r["task"])].append(r)

  lines = ["# tabletop_v0 Multi-Model Evaluation Summary\n"]
  header = "| Task | " + " | ".join(models) + " |"
  sep = "|---|" + "|".join(["---"] * len(models)) + "|"
  lines.extend([header, sep])
  for t in tasks:
    cells = []
    for m in models:
      eps = by_mt.get((m, t), [])
      if not eps:
        cells.append("—")
      else:
        ok = sum(1 for e in eps if e["success"])
        avg_turns = sum(e["turns"] for e in eps) / len(eps)
        cells.append(f"{ok}/{len(eps)} ({avg_turns:.1f}t)")
    lines.append(f"| `{t}` | " + " | ".join(cells) + " |")

  lines.append("\n## Overall & Cost Breakdown\n")
  lines.append(
      "| Model | Overall | Hard 5 | Avg Turns | Grasp Fails | Parse Errs |"
      " Total Cost |"
  )
  lines.append("|---|---|---|---|---|---|---|")
  for m in models:
    meps = [r for r in results if r["model"] == m]
    hard = [r for r in meps if r["task"] in HARD_TASKS]
    ok_all = sum(1 for r in meps if r["success"])
    ok_hard = sum(1 for r in hard if r["success"])
    avg_t = sum(r["turns"] for r in meps) / max(1, len(meps))
    gf = sum(r["grasp_failures"] for r in meps)
    pe = sum(r["parse_errors"] for r in meps)
    cost = sum(r["cost_usd"] for r in meps)
    hard_str = f"{ok_hard}/{len(hard)}" if hard else "—"
    lines.append(
        f"| `{m}` | {ok_all}/{len(meps)} ({100*ok_all/max(1,len(meps)):.0f}%)"
        f" | {hard_str} | {avg_t:.1f} | {gf} | {pe} | ${cost:.2f} |"
    )
  total_cost = sum(r["cost_usd"] for r in results)
  lines.append(f"\n**Total API spend across all logged episodes:** ${total_cost:.2f}\n")
  return "\n".join(lines)


def _load_dotenv(path: Path) -> None:
  if not path.exists():
    return
  for raw in path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    k, v = line.split("=", 1)
    k = k.strip()
    v = v.strip().strip('"').strip("'")
    if k and k not in os.environ:
      os.environ[k] = v


def main() -> None:
  _load_dotenv(Path(__file__).resolve().parent / ".env")
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--preset", choices=sorted(PRESETS), default="")
  ap.add_argument("--models", default="", help="Comma-separated model IDs.")
  ap.add_argument("--tasks", default="", help="Comma-separated task names.")
  ap.add_argument("--seeds", default="0", help="Comma-separated integer seeds.")
  ap.add_argument("--robot", default="yam", choices=sorted(embodiment.EMBODIMENTS))
  ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
  ap.add_argument(
      "--via",
      default="auto",
      choices=["auto", "direct", "openrouter"],
      help="API transport (auto uses OPENROUTER_API_KEY if set, else direct).",
  )
  ap.add_argument("--max_turns", type=int, default=10)
  ap.add_argument("--max_cost_usd", type=float, default=25.0)
  ap.add_argument(
      "--out_dir",
      default=str(Path(__file__).resolve().parent / "runs" / "default"),
  )
  ap.add_argument("--resume", action="store_true")
  ap.add_argument("--no_gif", action="store_true")
  ap.add_argument("--summarize", action="store_true")
  args = ap.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  results_path = out_dir / "results.jsonl"

  if args.summarize:
    md = render_summary(load_results(results_path))
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return

  if args.preset:
    p = PRESETS[args.preset]
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(p["models"])
    )
    task_seeds: dict[str, list[int]] = dict(p["task_seeds"])
    if args.tasks:
      wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
      seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
      task_seeds = {t: seeds for t in wanted}
  else:
    if not args.models or not args.tasks:
      ap.error("Provide --preset OR both --models and --tasks.")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    task_seeds = {t: seeds for t in tasks}

  existing = load_results(results_path) if args.resume else []
  done_keys = {(r["model"], r["task"], int(r["seed"])) for r in existing}
  cumulative_cost = sum(float(r.get("cost_usd", 0.0)) for r in existing)

  schedule: list[tuple[str, str, int]] = []
  for t, s_list in task_seeds.items():
    for s in s_list:
      for m in models:
        if (m, t, s) not in done_keys:
          schedule.append((m, t, s))

  print(
      f"Scheduled {len(schedule)} episodes "
      f"(skipping {len(done_keys)} completed; prior spend=${cumulative_cost:.2f},"
      f" cap=${args.max_cost_usd:.2f})",
      flush=True,
  )

  for idx, (m, t, s) in enumerate(schedule, 1):
    if cumulative_cost >= args.max_cost_usd:
      print(
          f"STOPPING: cumulative spend ${cumulative_cost:.2f} reached"
          f" --max_cost_usd=${args.max_cost_usd:.2f}.",
          flush=True,
      )
      break
    print(
        f"[{idx}/{len(schedule)}] model={m} task={t} seed={s} effort={args.effort} ...",
        flush=True,
    )
    res = run_episode(
        model_id=m,
        effort=args.effort,
        via=args.via,
        task_name=t,
        robot=args.robot,
        seed=s,
        max_turns=args.max_turns,
        out_dir=out_dir,
        record_gif=not args.no_gif,
    )
    cumulative_cost += res["cost_usd"]
    with results_path.open("a", encoding="utf-8") as f:
      f.write(json.dumps(res) + "\n")
    print(
        f"  -> success={res['success']} turns={res['turns']}"
        f" reason={res['end_reason']} cost=${res['cost_usd']:.4f}"
        f" (cum=${cumulative_cost:.2f})"
        f" tok(in={res['input_tokens']},cache={res['cached_input_tokens']},"
        f"out={res['output_tokens']},think={res['reasoning_tokens']})",
        flush=True,
    )

  md = render_summary(load_results(results_path))
  (out_dir / "summary.md").write_text(md, encoding="utf-8")
  print("\n" + md)


if __name__ == "__main__":
  main()
