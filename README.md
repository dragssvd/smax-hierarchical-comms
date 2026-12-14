<h1 align="center">MAGI: hierarchical messaging for multi-agent RL in SMAX</h1>

<p align="center">
  <img src="docs/assets/hero.gif" width="420" alt="100 learned agents (blue) defeat 120 heuristic enemies (red) in SMAX">
</p>

<p align="center">
  <b>Soldiers → team leaders → general.</b> A command-style communication hierarchy learned end-to-end inside recurrent MAPPO, trained on a single GPU with JAX.<br>
  <a href="https://dragssvd.github.io/smax-hierarchical-comms/"><b>▶ Interactive results page</b></a>
</p>

---

## What this is

StarCraft-style micromanagement with up to 100 agents per side, simulated in [SMAX](https://github.com/FLAIROx/JaxMARL), the JAX reimplementation of SMAC. Instead of letting every agent message every other agent, agents are organised the way an army or a company is:

| Role | Receives messages from |
|---|---|
| **Soldier** | its team leader |
| **Team leader** | its soldiers + the general |
| **General** (agent 0, when there are more than 15 agents) | all team leaders |

Each agent encodes its GRU state into a 64-d message. Messages are routed through this mask, then aggregated and decoded by a gated MLP, and added to the agent's features before the actor head. Training follows CTDE with a centralised critic. The comm parameters use their own, lower learning rate. During training this produces a curriculum-like effect: agents first rely on local observations, then lean on messages as they become reliable. For 25 agents the graph uses **48 links instead of 600** (8%).

<p align="center"><img src="docs/assets/hierarchy_25.png" width="640" alt="Hierarchy and communication graph for 25 agents"></p>

## Highlights

**Reward shaping makes the outnumbered 100 v 120 map learnable.** With the original reward, MAPPO's best win rate stayed between 3.5% and 24% after about 6M steps. Adding value normalisation, timeout bootstrapping, and 0.3 × each agent's own damage dealt (arm **D**) reached **97% after 0.25M steps** (95% on the second seed).

<p align="center"><img src="docs/assets/reward_compare.png" width="900" alt="Win rate, entropy and return for reward arms base, A, B, C, D"></p>

**The learned tactics are measurable.** Over 31 won episodes, the armies close distance first. Targeting then fans out to about 25 distinct enemies at contact while roughly 3 attackers stay on each target.

<p align="center"><img src="docs/assets/tactics.png" width="900" alt="Focus fire, targeting, spread and survivor curves across won episodes"></p>

**Self-play with messaging (100 v 100)** is in progress. The side that communicates finishes ahead in 2 of 4 runs so far; the interactive page has every curve.

<p align="center">
  <img src="docs/assets/comms_evolution_18M.gif" width="420" alt="Self-play battles over training, blue team with messaging">
  <img src="docs/assets/selfplay_evolution.gif" width="420" alt="Self-play battles over training, no messaging">
</p>

## Throughput

One RTX 5080 (16 GB) runs 36 parallel 100 v 120 environments at about **93k agent-steps/s**; the whole training loop is a single `jax.jit`-compiled scan.

## Stack

JAX · Flax · Optax · Distrax · JaxMARL / SMAX · Hydra · Weights & Biases · Docker (WSL2, CUDA)

## Interactive page

`docs/index.html` is a static page with no build step. To publish it, go to **Settings → Pages → Deploy from branch → `main` / `docs`**. It contains:

- a live hierarchy and comm-mask explorer for any agent count and team size (same rules as the training code)
- reward-study learning curves (5 arms × 2 seeds) with hover readouts and a table view
- self-play win-rate curves for every run
- architecture diagrams and battle replays

## About

Thesis research on structured communication in multi-agent RL, built on [JaxMARL](https://github.com/FLAIROx/JaxMARL) (Apache-2.0). The training code is in a private repository; this repository holds results and visualisations.
