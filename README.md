# 🏅 APRO: Measuring Agentic Physical Reasoning

<div >
  <img src="assets/logo.png" width="200" height="200" alt="APRO logo">

**🔥 Official repository for the project "Measuring Agentic Physical Reasoning"**

<p>
    <a href="https://huggingface.co/datasets/Kyunnilee/APRO">
      <img src="https://img.shields.io/badge/HuggingFace-Dataset-orange?logo=huggingface&logoColor=white" alt="Dataset" />
    </a>
    &nbsp;
    <a href="https://kyunnilee.github.io/blog/2026/apro/">
      <img src="https://img.shields.io/badge/Blog-APRO-blue" alt="Blog" />
    </a>
    &nbsp;
    <a href="https://arxiv.org/abs/2612.03204">
      <img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg" alt="arXiv" />
    </a>
  </p>
</div>


---

## Table of Contents
  - [Overview](#overview)
  - [Motivation](#motivation)
  - [APRO Dataset](#apro-dataset)
  - [Evaluation Regimes and Tasks](#evaluation-regimes-and-tasks)
  - [Evaluation Metrics \& Scripts](#evaluation-metrics--scripts)
    - [1. QA Evaluation (R1, R2)](#1-qa-evaluation-r1-r2)
    - [2. Closed-Loop Simulation (R3)](#2-closed-loop-simulation-r3)
    - [3. Oracle Settings](#3-oracle-settings)
  - [How to Run](#how-to-run)
  - [Citing this work](#citing-this-work)
  - [Acknowledgements](#-acknowledgements)

---

## Overview

This codebase supports the experiments from **"Measuring Agentic Physical Reasoning"**. | Current Version: 1.0

**Authors**: [Heekyung Lee](https://kyunnilee.github.io), [Zirui Wang](https://zwcolin.github.io), [Fiona Ryan](https://fkryan.github.io), [David M. Chan](https://dchan.cc/), [Trevor Darrell](https://people.eecs.berkeley.edu/~trevor/), [Yutong Bai](https://yutongbai.com) (UC Berkeley)

We introduce **APRO (Agentic Physical Reasoning Olympiad)**, a **simulator-grounded evaluation suite of 480 items in 11 tasks**, built to measure whether vision-language models (VLMs) can infer physical properties, use observations from given trials, and actively generate actions to acquire informative evidence.

---

## Motivation

VLMs can now reason about physical environments, plan actions, and even execute them through robot control. In closed-loop settings they choose and adjust actions based on feedback, and in the physical world **the physical properties of the scene often determine the outcome of an action**.

Our goal: **diagnose how useful VLMs are as agents in the physical world**. Can they infer physical properties from what they see? Can they learn from what happened in earlier attempts? And can they act, watch the result, and fix their actions?

We find that models act well when they are given the right evidence, yet **they struggle to explore to acquire it**.

---

## APRO Dataset

- **480 evaluation items in 11 tasks**, generated in simulation (MuJoCo, Isaac Sim, OmniGibson) for a controlled setting
- Each R1 / R2 item includes:
  - Input images
  - An evidence ladder: step 1 is the bare question, and each later step adds one more piece of evidence, as a full prompt of its own
  - Ground truth answer
- Each R3 item includes:
  - The starting prompt and images (and `prompt_oracle` for R3-1 / R3-2)
  - The scene the simulator builds the episode from, including the hidden properties the model never sees

You can download the dataset from [Hugging Face](https://huggingface.co/datasets/Kyunnilee/APRO).
We release the model predictions of the paper in [`paper_outputs/`](https://huggingface.co/datasets/Kyunnilee/APRO/tree/main/paper_outputs).

---

## Evaluation Regimes and Tasks

Tasks are grouped into three regimes, with increasing levels of interaction and agency:

- **R1: Inferring physical properties.** Can the model understand and predict physics?
- **R2: Predicting from experience.** Can the model learn from previous observations?
- **R3: Adapting through active interactions.** Can the model act in the physical world, watch the result, and accomplish a task?

<details>
<summary><b>Tasks (11 tasks, 480 items)</b></summary>

| ID | Task | Items | Simulator | Output |
|---|---|---:|---|---|
| **R1** | *Inferring physical properties* | | | |
| R1-1 | Cup capacity | 50 | MuJoCo | Ranking |
| R1-2 | Material type | 50 | Isaac Sim | Multiple choice (4) |
| R1-3 | Visible object state | 50 | OmniGibson | Open / Closed |
| R1-4 | Stability | 50 | MuJoCo | Fall / Stay |
| **R2** | *Predicting from experience* | | | |
| R2-1 | Seesaw prediction | 50 | MuJoCo | L / R / B |
| R2-2 | Plinko | 50 | MuJoCo | Entrance match |
| R2-3 | Push prediction | 50 | MuJoCo | Stop band (A-H) |
| **R3** | *Adapting through active interactions* | | | |
| R3-1 | Seesaw balancing | 50 | MuJoCo | Text (box, location) |
| R3-2 | Force push | 50 | MuJoCo | Text (push speed) |
| R3-3 | Tool manipulation: low level (Sharpa, Franka) | 10, 10 | MuJoCo | Code (API) |
| R3-4 | Tool manipulation: high level | 10 | MuJoCo | Code (API) |

</details>

See the paper Appendix for the exact prompts and the evidence steps of every task.

---

## Evaluation Metrics & Scripts

We provide multiple evaluation strategies and scripts:

### 1. QA Evaluation (R1, R2)
R1 and R2 tasks are questions on images. Each item is asked once per evidence step, and the evaluation runs in three steps:

1. **Generate Model Predictions:** [`src/eval/generate_response.py`](src/eval/generate_response.py) sends each step's prompt and images to the model and saves the replies.
2. **Extract:** [`src/eval/extract_answer.py`](src/eval/extract_answer.py) reads the answer out of each reply, in two ways (below).
3. **Score:** [`src/eval/calculate_score.py`](src/eval/calculate_score.py) reports accuracy per task and evidence step, with 95% bootstrap confidence intervals.

**Exact Matching**
- **Usage:** Always computed. Compare as exact matching.

**LLM-Judged Evaluation**
- **Usage:** On by default. `--judge <model>` uses another judge; Set `--no-judge` to skip this mode.

Each item scores 1 or 0. For R2-2 (Plinko), the score is the share of graded entrances (those never shown as a trial) that land in the right bin.

### 2. **Closed-Loop Simulation (R3)**
- **Script:** [`src/simulation/run_episode.py`](src/simulation/run_episode.py)
- **Description:** R3 tasks run live in MuJoCo: the model acts, the simulator carries the action out, and the model sees the result before it acts again.
  - **R3-1 / R3-2:** each trial the model sees the front view and its earlier trials, and replies with one JSON action that a scripted Franka carries out. Success: the seesaw settles within 1° of level / the object stops inside the green zone, within 10 trials. Also reported: the mean number of trials (a failure counts 10).
  - **R3-3 / R3-4:** each round the model writes Python against a `robot` API (`spec`, `observe`, then `submit` joint rows for R3-3, or the skills `grasp` / `move` / `rotate` / `release` for R3-4, and `done`). Success: the task's hidden success rule holds when the model calls `robot.done()`. A tool off the table ends the episode as a failure (in R3-3-sharpa it is put back instead).

### 3. **Oracle Settings**
- **Script:** [`src/eval/generate_response.py`](src/eval/generate_response.py), [`src/simulation/run_episode.py`](src/simulation/run_episode.py)
- **Description:** In R1 and R3, models are also evaluated with oracle physical information from the simulator state, which tests their ability to reason about explicit physical properties.
  - **R1:** each evidence step reveals one more category of simulator values (e.g., object geometry, friction). Every step is evaluated by default; `--steps 1` runs only the bare question. (In R2, the later steps add earlier trials instead.)
  - **R3-1 / R3-2:** `--oracle` gives the objects' hidden properties (mass, size, friction) in the prompt (`prompt_oracle` in the data).

Note: you can run bootstrapping results using [`src/eval/calculate_score.py`](src/eval/calculate_score.py) after you run inference above.

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip3 install -r requirements.txt          # Python 3.10+
   ```

2. **Download the data** into `apro_data/` (or point the scripts to another folder with `--data-dir`):
   ```bash
   pip3 install -U huggingface_hub
   hf download Kyunnilee/APRO --repo-type dataset --local-dir apro_data
   ```

3. **Set up the model endpoint**:
   ```bash
   export OPENROUTER_API_KEY=...            # or: export APRO_BASE_URL=http://localhost:8000/v1 for a local vLLM server
   ```
   - Set the model configurations as you want; the settings used in the paper are in [`src/eval/models.py`](src/eval/models.py).

4. **Run R1 and R2** (question answering):
   ```bash
   python3 src/eval/generate_response.py --model google/gemini-4-argon      # 1. query the model: every task, every evidence step
   python3 src/eval/extract_answer.py    --model google/gemini-4-argon      # 2. read the answers: exact match + LLM judge
   python3 src/eval/calculate_score.py   --model google/gemini-4-argon      # 3. scores with bootstrap intervals
   ```
   - `--tasks R1-1 R2-2` limits the tasks.
   - `--steps 1` runs only the bare question (evidence step 1); `--steps 1 3` runs steps 1 and 3. By default every evidence step runs.
   - Replies already saved are skipped, so a stopped run can be resumed.

5. **Run R3** (runs on simulator):
   R3 tasks run in the MuJoCo simulator; the code is in `src/simulation/`.

   ```bash
   export MUJOCO_GL=egl
   python3 src/simulation/run_episode.py --model google/gemini-4-argon --task R3-1      # R3-1, R3-2, R3-3-sharpa, R3-3-franka, R3-4
   python3 src/simulation/run_episode.py --model google/gemini-4-argon --task R3-2 --oracle   # oracle setting (R3-1, R3-2)
   python3 src/eval/calculate_score.py --model google/gemini-4-argon
   ```
   - `--ids` runs single scenes. Finished episodes are skipped, so a run can be resumed.

6. **View results:** outputs are written to (`<model>` is the model name with `/` replaced by `_`, e.g. `google_gemini-4-argon`)
   ```
   outputs/<model>/
     R1-1.jsonl ...                 one row per item and step: response, pred, exact, judge_score
     R3-1/<id>/                     log.jsonl (every trial / round), images, result.json
     R3-1-oracle/<id>/              the same for --oracle runs (R3-1, R3-2)
     scores.json
   ```

---

## Citing this work
If you find this work useful, please cite our paper:
TBD
<!-- ```bibtex
@article{lee2026apro,
              title        = {Measuring Agentic Physical Reasoning},
              author       = {Heekyung Lee and Zirui Wang and Fiona Ryan and David M. Chan and Trevor Darrell and Yutong Bai},
              year         = {2026},
              journal      = {arXiv preprint arXiv:XXXX.XXXXX}
            }
``` -->

## 🍀 Acknowledgements

The code and the dataset are released under the MIT license ([`LICENSE`](LICENSE)). The robot and tool assets in [`src/simulation/assets/`](src/simulation/assets/) keep their upstream licenses: the Franka Emika Panda and KUKA iiwa 14 models from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), and the Sharpa HA4 hand and DexToolBench tool scans from SimToolReal (Tyler Lum).
