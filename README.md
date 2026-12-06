# `tabletop_v0` Model Evaluation

This repository holds the evaluation script, episode logs, and rollout videos for five new `tabletop_v0` tasks proposed for `google-deepmind/mujoco_playground`.

## Tasks

- `pick_in_clutter`: Put only the green cube into the bowl while four distractor cubes closely surround it.
- `reverse_stack`: Unstack a three-cube tower (red, green, blue) and restack it in reverse order.
- `lift_over_wall`: Move the green cube onto the plate without knocking over a 12 cm wall.
- `swap_containers`: Swap a cube starting in the bowl with a banana starting on the plate.
- `angled_usb_in_port`: Plug a USB stick into a horizontal socket rotated by 18° to 45°.

A scripted oracle solves every new task in simulation (`10/10` on the first four tasks, `19/20` on `angled_usb_in_port`).

## Setup

Each model runs on the YAM arm through `eval_runner.py`. All four models receive the same system prompt, camera calibration card, and annotated wrist-camera images. The runner strips ground-truth `success` from every observation.

Each model runs at `effort=medium` with a 10-turn limit per episode. The benchmark runs 2 deterministic seeds on 3 existing tasks and 3 seeds on the 5 new tasks (21 episodes per model, 84 total).

## Results

### Pass Rate by Task

| Task | Gemini 4 Carbon | Gemini 4 Neon | Claude Opus 5.5 | GPT-6.2 Astra |
|---|---:|---:|---:|---:|
| `cube_in_bowl` | 2/2 | 2/2 | 2/2 | 2/2 |
| `stack3` | 2/2 | 2/2 | 2/2 | 1/2 |
| `usb_in_port` | 1/2 | 1/2 | 0/2 | 1/2 |
| `pick_in_clutter` | 3/3 | 3/3 | 3/3 | 3/3 |
| `reverse_stack` | 3/3 | 3/3 | 3/3 | 3/3 |
| `lift_over_wall` | 3/3 | 3/3 | 2/3 | 3/3 |
| `swap_containers` | 3/3 | 3/3 | 3/3 | 2/3 |
| `angled_usb_in_port` | 1/3 | 1/3 | 0/3 | 0/3 |
| **Total** | **18/21 (85.7%)** | **18/21 (85.7%)** | **15/21 (71.4%)** | **15/21 (71.4%)** |

### Efficiency and Cost

| Model | Solved | Avg Turns (Solved) | Avg Execution Time (Solved) | Avg Wall Time | Total Cost | Cost per Solve |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Carbon | 18/21 | 3.4 | 18.4 s | 461 s | $12.40 | $0.69 |
| Gemini 4 Neon | 18/21 | 4.1 | 20.5 s | 165 s | $6.10 | $0.34 |
| Claude Opus 5.5 | 15/21 | 3.6 | 19.1 s | 84 s | $4.05 | $0.27 |
| GPT-6.2 Astra | 15/21 | 3.6 | 15.8 s | 70 s | $5.08 | $0.34 |

*Execution time measures simulated arm motion. Wall time includes model API latency.*

![Success vs Cost, Turns, and Execution Time](assets/eval_pareto.png)

## What Limits Current Models

### Self-geometry and depth judgment (horizontal USB insertion)

All four models solve top-down tasks at 85% to 100%. The 2 cm grid on the table gives clear coordinates from above, and nothing blocks the camera. Horizontal insertion is much harder: models pass `3/8` runs on `usb_in_port` and `2/12` on `angled_usb_in_port`.

Two weaknesses cause almost every failure. First, the models rarely account for the width of their own fingers when picking up the USB stick. They hold it near the middle, so the fingers hit the edge of the port before the stick goes all the way in. Second, the models misjudge depth from a single angled camera. When a stick is only partly inside the port, every model repeatedly assumes it is plugged in and stops early.

The only two passes on `angled_usb_in_port` (Gemini 4 Carbon and Gemini 4 Neon on seed 1) happened when the model noticed the stick was only halfway in. It let go, closed its fingers, and pushed the back end forward along the angle of the port.

### Overthinking instead of taking a move (Carbon vs. Neon)

Gemini 4 Carbon and Gemini 4 Neon solved the exact same 18 episodes. Carbon used fewer turns per solved episode (3.4 vs. 4.1), but cost twice as much ($12.40 vs. $6.10) and ran nearly three times slower (461 s vs. 165 s).

Most of that extra cost came from three episodes where Carbon overthought its actions instead of taking the first step. In these episodes, the USB stick started facing backward. Because the wrist can turn only 90 degrees in either direction, turning the stick around takes two steps: place it down sideways, then pick it up again. Carbon tried to solve that geometry in its mind before moving the arm. In doing so, it went past the 16,384-token output limit 13 times without outputting any actions, spending over 100,000 reasoning tokens on single episodes.

## Sample Rollouts

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/neon_angled_usb_s1_pass.gif" alt="Gemini 4 Neon angled_usb_in_port s1 pass"><br>
      <b>Gemini 4 Neon: <code>angled_usb_in_port</code> seed 1 (pass, 8 turns)</b><br>
      Notices the USB stick is only halfway in, lets go, and pushes the back end forward with closed fingers.
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/astra_angled_usb_s2_fail.gif" alt="GPT-6.2 Astra angled_usb_in_port s2 fail"><br>
      <b>GPT-6.2 Astra: <code>angled_usb_in_port</code> seed 2 (fail, 9 turns)</b><br>
      Lines up with the port, stops when the fingers hit the edge, and ends the episode early.
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/carbon_pick_in_clutter_s0_pass.gif" alt="Gemini 4 Carbon pick_in_clutter s0 pass"><br>
      <b>Gemini 4 Carbon: <code>pick_in_clutter</code> seed 0 (pass, 3 turns)</b><br>
      Clears two blocking cubes first, then places only the green cube in the bowl.
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/opus_lift_over_wall_s2_fail.gif" alt="Claude Opus 5.5 lift_over_wall s2 fail"><br>
      <b>Claude Opus 5.5: <code>lift_over_wall</code> seed 2 (fail, 4 turns)</b><br>
      Knocks the barrier wall flat onto the plate while carrying the cube across.
    </td>
  </tr>
</table>

## Files and Reproduction

- `eval_runner.py`: Direct-API evaluation script for Google Gemini, Anthropic Messages, OpenAI Responses, and OpenRouter.
- `results.jsonl`: Raw logs and per-turn thoughts for all 84 episodes.
- `assets/`: Chart (`eval_pareto.png`) and sample rollout GIFs (`assets/gifs/`).

Run from a checkout of `mujoco_playground` (`feat/tabletop-v0-hard-tasks`) after `uv sync --extra real`:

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
