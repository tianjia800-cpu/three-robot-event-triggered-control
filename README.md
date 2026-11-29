# Three-robot event-triggered speed control

**Independent reproduction and extension by Jiaqi Tian.** The starting point is *Event-Triggered Safety-Stability Framework for Learning-Based Control of Multiagent System With Uncertain Dynamics*, by Zhanxiao Jia, Tao Zhang, Jinya Su, Dengxiu Yu, and C. L. Philip Chen, published in *IEEE Transactions on Cybernetics*, vol. 56, no. 7, pp. 3767–3780, 2026. [Original paper (DOI)](https://doi.org/10.1109/TCYB.2026.3658873)

**中文说明**　本项目是田家棋依据上述论文所作的独立仿真复现与扩展。原论文提出了面向学习型多智能体控制的事件触发安全与稳定框架。本仓库中的 C、D 是本地复现实验的规则编号。规则 D 是本次对比实验增加的速度保持与历史复用方案。程序、策略权重、轨迹和图表均来自本地复现工程。引用论文的方法请引用原作者，引用这里的数值结果请同时注明本仓库及所用提交版本。

## Experiment

Three simulated robots travel to separate goal disks of radius 0.20 m in an obstacle-free scene. Both rules check the fleet every 0.05 s. Rule C evaluates the current policy proposal. Once the estimated positions of all three robots are in their goal disks, Rule D first checks the current forward speeds against the updated constraints. It can hold those speeds, switch to a feasible command derived from history, or return the decision to C.

Each batch contains 15 paired runs of 50 s using five frozen policies. The second batch changes the policy sampling and sensor noise. A fleet step counts once regardless of how many robots change speed.

| Measure | Original C | Original D | Second C | Second D |
|---|---:|---:|---:|---:|
| Fleet steps | 15,000 | 15,000 | 15,000 | 15,000 |
| Fleet events | 14,004 | 4,650 | 14,172 | 4,735 |
| Steps requiring a numerical quadratic program | 7,159 | 3,099 | 7,765 | 3,116 |
| Runs ending with all robots in their goal disks | 15/15 | 15/15 | 15/15 | 15/15 |
| Runs with at least one pair closer than 1 m | 15/15 | 15/15 | 15/15 | 15/15 |

The savings came chiefly after arrival. Both rules allowed centre-to-centre distances below 1 m in every run. The timing, arrival and separation results describe this implementation and these simulated cases.

![Measured cumulative events and update counts](results/trigger_comparison.png)

## Run locally

Use Python 3.11 in an isolated environment. The recorded versions of the numerical libraries are listed in `requirements.txt`. Inference runs on the CPU. Plotting uses a Chinese font such as Microsoft YaHei or Noto Sans CJK SC.

```sh
python -m pip install -r requirements.txt
python plot_events.py results --no-window
python run_experiment.py --out my_replay --timing-repeats 3
```

On the first replay, the runner automatically joins the three checkpoint parts and verifies the restored weights against the original SHA-256 digest. For standalone baseline scripts, run `python restore_weights.py` first.

The first script redraws the chart from the saved traces. The second runs both batches, audits the resulting trajectories and writes them to a new directory. Choose a fresh output directory for each run. The replay includes byte-level checks of the frozen inputs and original baseline arrays. Different numerical libraries or hardware can change floating-point results.

## Files

- `event_trigger.py` implements the command history and trigger logic.
- `run_experiment.py` runs the paired C/D simulations.
- `inspect_traces.py` reconstructs decisions and checks commands and constraints.
- `reference/` contains the local baseline implementation, model inputs, frozen policy weights and verification hashes. The weights and Gaussian-process inputs match the outputs of the local three-robot training experiment.
- `results/original/` and `results/fresh/` contain the state, estimated state, actions, solver indicators and fleet status at each tick.
- `results/per_trial.csv`, `results/paired.csv` and `results/by_phase.csv` provide run-level, paired and phase-specific counts.
- `results/config.json` and `results/summary.json` record the settings, software versions, timings and batch totals.

[Maintainer’s GitHub profile](https://github.com/tianjia800-cpu)

