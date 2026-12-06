# `tabletop_v0` Multi-Model Evaluation

Companion evaluation harness, raw episode logs, and rollout videos for the 5 new `tabletop_v0` tasks proposed for `google-deepmind/mujoco_playground`:

- `pick_in_clutter` — pick only the green cube from tight 4-sided clutter into the bowl.
- `reverse_stack` — unstack a 3-cube tower (`red -> green -> blue`) and restack it in reverse order (`blue -> green -> red`).
- `lift_over_wall` — move the green cube onto the plate without knocking over a 12 cm barrier wall.
- `swap_containers` — swap a cube starting in the bowl and a banana starting on the plate (requires temporary staging).
- `angled_usb_in_port` — plug a USB thumb drive into a horizontal socket rotated randomly by `±[18°, 45°]`.

All four models were evaluated on the 6-DoF i2rt **YAM** arm through the same direct-API loop (`eval_runner.py`), using the same prompt derived from `AGENT_PROMPT.md`, the same `calibration.png`, sanitized `obs.json` (ground-truth `success` stripped), `effort=medium` (each flagship's default), and `max_turns=10`. Deterministic seeds `0, 1` were used for the 3 original baselines and `0, 1, 2` for the 5 new tasks (**21 episodes per model, 84 episodes total**).

---

## Results

### Per-Task & Per-Seed Pass Rate (`s0, s1[, s2]`)

| Task | `gemini-4-carbon` | `gemini-4-neon` | `claude-opus-5-5` | `gpt-6.2-astra` | Oracle (`yam`) |
|---|---:|---:|---:|---:|---:|
| `cube_in_bowl` *(baseline)* | **2/2** (`✓✓`, 1.0t) | **2/2** (`✓✓`, 1.0t) | **2/2** (`✓✓`, 2.0t) | **2/2** (`✓✓`, 1.0t) | 10/10 |
| `stack3` *(baseline)* | **2/2** (`✓✓`, 4.0t) | **2/2** (`✓✓`, 4.0t) | **2/2** (`✓✓`, 3.5t) | 1/2 (`✓✗`, 4.0t) | 10/10 |
| `usb_in_port` *(baseline)* | 1/2 (`✗✓`, 7.5t) | 1/2 (`✗✓`, 9.5t) | 0/2 (`✗✗`, 9.5t) | 1/2 (`✗✓`, 9.5t) | 10/10 |
| `pick_in_clutter` *(new)* | **3/3** (`✓✓✓`, 2.7t) | **3/3** (`✓✓✓`, 3.7t) | **3/3** (`✓✓✓`, 3.7t) | **3/3** (`✓✓✓`, 4.0t) | 10/10 |
| `reverse_stack` *(new)* | **3/3** (`✓✓✓`, 4.0t) | **3/3** (`✓✓✓`, 5.7t) | **3/3** (`✓✓✓`, 4.7t) | **3/3** (`✓✓✓`, 3.0t) | 10/10 |
| `lift_over_wall` *(new)* | **3/3** (`✓✓✓`, 1.3t) | **3/3** (`✓✓✓`, 2.0t) | 2/3 (`✓✓✗`, 2.7t) | **3/3** (`✓✓✓`, 3.0t) | 10/10 |
| `swap_containers` *(new)* | **3/3** (`✓✓✓`, 4.0t) | **3/3** (`✓✓✓`, 3.7t) | **3/3** (`✓✓✓`, 4.7t) | 2/3 (`✓✓✗`, 6.0t) | 10/10 |
| `angled_usb_in_port` *(new)* | **1/3** (`✗✓✗`, 9.0t) | **1/3** (`✗✓✗`, 9.0t) | 0/3 (`✗✗✗`, 7.7t) | 0/3 (`✗✗✗`, 9.7t) | 19/20 |
| **Overall (21 eps)** | **18/21 (85.7%)** | **18/21 (85.7%)** | **15/21 (71.4%)** | **15/21 (71.4%)** | — |
| **New 5 Tasks (15 eps)** | **13/15 (86.7%)** | **13/15 (86.7%)** | **11/15 (73.3%)** | **11/15 (73.3%)** | — |

### Success vs. Turns, Robot Motion Steps, Latency, and Cost

| Model | Success | Avg Turns (all / solved) | Avg 50 Hz Sim Steps (all / solved) | Avg Wall Time | Grasp Fails | Parse Errs | Total Cost | Cost / Solve |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-4-carbon` | **18/21 (85.7%)** | **4.2 / 3.4** | 976 / 920 | 461 s | **6** | 13 | $12.40 | $0.69 |
| `gemini-4-neon` | **18/21 (85.7%)** | 4.8 / 4.1 | 1,027 / 1,026 | 165 s | 8 | 3 | $6.10 | $0.34 |
| `claude-opus-5-5` | 15/21 (71.4%) | 4.8 / 3.6 | 1,203 / 956 | 84 s | 7 | **0** | **$4.05** | **$0.27** |
| `gpt-6.2-astra` | 15/21 (71.4%) | 5.0 / 3.6 | **908 / 788** | **70 s** | 9 | **0** | $5.08 | $0.34 |

![Success vs Cost, Turns, and Robot Motion Steps](assets/eval_pareto.png)

---

## Key Observations

1. **Top-down tasks on YAM are mostly solved; horizontal 6-DoF insertion is the main failure cliff.** Across all four models, top-down multi-step tasks (`pick_in_clutter`, `reverse_stack`, `lift_over_wall`, `swap_containers`) reached 85–100% pass rates and mostly separated models by turn count, trajectory length, and cost. Horizontal insertion dropped sharply to **3/8 (37.5%)** on `usb_in_port` and **2/12 (16.7%)** on `angled_usb_in_port`.
2. **Jaw-collar stop + premature `robot.done()` vs. emergent rear-pushing.** On `angled_usb_in_port`, every model aligned the drive with the rotated socket axis, but grasping near mid-body caused the fingers to stall against the white entrance collar at 1.5–3 cm depth. From the oblique overview camera, models often assumed insertion was complete and called `robot.done()` with 3–5 cm protruding. Both successful episodes (`gemini-4-carbon` s1 and `gemini-4-neon` s1) succeeded because the model released the jaws and pushed the rear end along the rotated socket axis with closed jaws.
3. **180° wrist-fold thinking spirals on `gemini-4-carbon`.** On backward-pointing USB spawns (such as `usb_in_port` s0 and `angled_usb_in_port` s0), `gemini-4-carbon` attempted a two-step re-grasp across YAM's `[-90°, +90°]` wrist-fold seam and hit the 16k output-token cap inside internal thoughts multiple times (101k–105k thinking tokens per episode). `gemini-4-neon` matched Carbon's exact 18/21 pass rate at half the cost (`$6.10` vs `$12.40`) and 2.8× faster wall-clock latency (`165s` vs `461s`).
4. **Non-USB failure examples:** `claude-opus-5-5` knocked the barrier flat on `lift_over_wall` s2; `gpt-6.2-astra` called `done()` on `stack3` s1 with green cantilevered ~1.5 cm off red's edge and timed out at 10 turns after 3 grasp failures on `swap_containers` s2.

---

## Sample Rollouts

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/neon_angled_usb_s1_pass.gif" alt="Gemini 4 Neon angled_usb_in_port s1 pass"><br>
      <b>Gemini 4 Neon — <code>angled_usb_in_port</code> s1 (PASS, 8 turns)</b><br>
      Aligns to the rotated socket, releases, and pushes the rear end in with closed jaws.
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/astra_angled_usb_s2_fail.gif" alt="GPT-6.2 Astra angled_usb_in_port s2 fail"><br>
      <b>GPT-6.2 Astra — <code>angled_usb_in_port</code> s2 (FAIL, 9 turns)</b><br>
      Aligns with the socket mouth, stops at ~2 cm depth, and calls <code>done()</code> early.
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/carbon_pick_in_clutter_s0_pass.gif" alt="Gemini 4 Carbon pick_in_clutter s0 pass"><br>
      <b>Gemini 4 Carbon — <code>pick_in_clutter</code> s0 (PASS, 3 turns)</b><br>
      Clears two blocking cubes first, then picks only the green cube cleanly.
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/opus_lift_over_wall_s2_fail.gif" alt="Claude Opus 5.5 lift_over_wall s2 fail"><br>
      <b>Claude Opus 5.5 — <code>lift_over_wall</code> s2 (FAIL, 4 turns)</b><br>
      Knocks the barrier wall flat onto the plate during transit.
    </td>
  </tr>
</table>

---

## Files & Reproduction

- `eval_runner.py` — standalone direct-API runner supporting Google Gemini, Anthropic Messages, OpenAI Responses, and OpenRouter.
- `results.jsonl` — raw per-episode metrics and per-turn `# Thought:` traces for all 84 episodes.
- `assets/` — Pareto chart (`eval_pareto.png`) and compressed sample rollout GIFs.

Run from a checkout of `mujoco_playground` (`feat/tabletop-v0-hard-tasks`) with `uv sync --extra real`:

```bash
export GEMINI_API_KEY=...
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...

uv run --no-sync python /path/to/tabletop-v0-eval/eval_runner.py \
  --preset=option_a_plus_neon \
  --robot=yam \
  --effort=medium \
  --max_turns=10 \
  --max_cost_usd=30.0 \
  --resume
```
