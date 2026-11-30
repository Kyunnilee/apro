# tool_tasks

R3-3 / R3-4 tool manipulation: each round the model writes Python against a `robot` API, and MuJoCo runs it.

```
model's code:  robot.submit(rows)
      │
      ▼  agent.py             class Robot: the only object the model holds. It allows only the API names,
      │                       is read-only, and stops the code once the episode is over
      ▼  robot_api/service.py ToolService (R3-3) / SkillService (R3-4): the public API. It checks inputs and builds the reply
      ▼  env.py / skills.py   ToolEnv / SkillEnv: runs the physics and robot motion, and checks the judge
      ▼  judges.py            the hidden success rule, checked while the robot moves and at done()
```

## What the model sees

Each round the model gets one message:

```
<task prompt>                                  e.g. "Sweep the trash into the trash can.
                                               Start with robot.spec(). Observe with robot.observe(); act with
                                               robot.submit(rows, dt); call robot.done() when you are finished.
                                               Reply with one ```python block; ..."
--- ROUND 1: your code ---                     every earlier round: its code and its printed output
...
--- output ---
...
--- ROUND k --- (the front view now is attached)
[image: the current front (wide) camera view]
```

- It replies with one ```` ```python ```` block, which runs with `robot`, `np`, `math` and `json` in scope.
- API calls return Python objects (dicts, numpy images and depth maps) **inside the code only**. The model sees only what
  its code `print()`s, cut at 6,000 characters per round.
- Besides printed output, the output can hold an error traceback (the last 3 frames), `[refused: ...]` for code with
  `__`, `[stopped: round wall time exceeded]`, or `[episode over]`.
- An empty or cut-off reply is asked again (twice at most) with a short retry note.
- The model never sees masses, frictions, or the success rule (`judges.py`): it learns them only by acting.

Run with `python src/simulation/run_episode.py --model <model> --task R3-3-sharpa` (or `R3-3-franka`, `R3-4`).

## Acknowledgements

Built on [SimToolReal](https://github.com/tylerlum/simtoolreal) (Sharpa hand, DexToolBench tools, iiwa + Sharpa setup).
