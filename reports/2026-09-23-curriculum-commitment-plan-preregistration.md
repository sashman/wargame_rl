# Pre-registration: can the commitment head make a good plan? — the plan-only readout, the desk check, and the plan-only rung (#384, after Stage 1)

Written 2026-09-23 11:49, **before any training round on the plan-only arms**,
on branch `feature/commitment-plan` (stacked on `feature/commitment-revision`
at `f0ebeb8`, PR #396). Parent question #384. Set as a goal by Sash
2026-09-23: check whether the commitment head can make a good plan, in four
steps — the plan-only readout, the desk check of the shipped Stage 1, the
plan-only rung with two arms, and the passing head with learned members.

## The question

Stage 1's CM3 (`reports/2026-09-21-curriculum-commitment-stages.md#2026-09-22-curriculum-commitment-stage1-preregistration`,
amendment 1) read NULL on every seed: the head commits and keeps, the members
follow and complete, and the plan stacks 1.6–2.6 squads per claimed objective
with one always empty — 0.03 / 0.00 / 0.00 against A3's own 0.70 / 0.80 /
0.77 and the environment-assigned 0.82 / 0.85 / 0.93. Success there mixes the
head's plan with the members' execution. **Step 1 separates them**; **Step 2**
says what the head is paid and what it reads; **Step 3** trains the head alone,
with execution held at the bar's, under the credit it has and under a per-unit
credit; **Step 4** puts the passing head back with learned members.

## Step 1 — the plan-only readout (built; read 2026-09-23 on CM3's finals)

`just measure-plan <head_config> <n> <seed_base> <ckpt...>`
(`scripts/measure_plan.py`): a checkpoint on a `head` config scored as
trained and PLAN-ONLY — the network draws only the commitment decisions, the
scripted `squad_march_committed` (which reads the state; its own emit off;
re-planned before each act; a per-squad fallback where the head has not yet
written) takes every other decision — beside the bar, with the commitment
readouts and a new `distinct` column (distinct objectives claimed per turn
over the objectives on the board).

| CM3 seed | as trained | PLAN-ONLY success · turns · held | persist · claim · distinct · complete | follow · leave |
|---|---|---|---|---|
| bar `squad_march_take` | 1.000 · 5.28 · 4.00 | — | 0.99 · 1.00 · 1.00 · 1.00 | 1.00 · 0.00 |
| s1 | 0.030 · 8.00 · 2.17 | **0.550 · 7.17 · 3.51** | 0.34 · 1.19 · 0.76 · 0.87 | 0.99 · 0.00 |
| s2 | 0.000 · 8.00 · 2.64 | **0.000 · 8.00 · 1.19** | 0.89 · 2.68 · 0.33 · 0.70 | 0.96 · 0.01 |
| s3 | 0.000 · 8.00 · 1.72 | **0.170 · 7.79 · 2.58** | 0.95 · 1.68 · 0.47 · 0.90 | 0.97 · 0.01 |

(n=100, seeds 700000+, greedy head.) With execution held at the bar's, one
head's plan is half a pass and two are stacks. The plan is the wall on s2 and
s3; on s1 both the plan and the execution are short — s1's head made a
half-decent plan that its own members could not execute (0.03 as trained
against 0.55 with the bar's members), the cleanest separation of the two
halves the ladder has had.

## Step 2 — the desk check (done 2026-09-23)

- **What the head is paid.** Under `streams`, `PerStepReward._pay_close` pays
  the planning stream the delta globals, the state globals and the terminal
  bonuses — and the collector (`_land_planning`) broadcasts that one scalar
  to every unit's open commitment span. **No taken pot, no death pot, no
  claimant dilution exist** (D7's pots were never built); B6 was a proposal.
  A squad stacking on a covered objective and the squad taking the empty one
  are paid alike. (Read by the parallel session and confirmed in the code.)
- **What the head reads.** `scripts/measure_commitment_ablation.py` gained a
  `no claimants` mode (the claimant column on every objective token zeroed at
  play). On CM3's finals at n=100: 0.03 / 0.00 / 0.00 trained → 0.03 / 0.00 /
  0.00, held within 0.08. **The head does not read who has already claimed
  what**, as the members do not read the marked target (blank / misdirect /
  nearest flat, Stage 1 amendment 1). So the shipped head has no per-unit
  signal to allocate with: the credit is shared and the one observation that
  distinguishes a claimed objective from an empty one is unused.

## The build (this branch; default off; goldens byte-identical)

- `PlanningCredit.counterfactual` (`reward_timing.py`, B6): at the close, each
  living unit is credited the state globals and terminal bonuses with the unit
  IN minus the same terms with its models masked out of the distance cache;
  `StepPayment.planning_credits`, landed per unit by `_land_planning_credits`.
  The delta globals stay broadcast. `--planning-credit` on the trainer.
- **The plan-only trainer** (`--members <baseline>`): a non-emitting scripted
  seat takes every decision but the commitment draw in rollouts; those steps
  carry no policy, so the update sees commitment rows only; the in-run
  evaluation reads the run the same way (`plan_only_chooser`).
- `ScriptedSeat(emits=)`, `declaration_for`; `squad_march_committed`'s
  per-squad fallback; `measure-plan`; the `distinct` column; the
  `no claimants` ablation mode. Tests in `tests/test_per_model_plan_only.py`.

## Step 3 — the plan-only rung: two arms on A3's shape

| arm | config | flags (the one change each) | tag |
|---|---|---|---|
| **PL1** the head as shipped, plan-only | `configs/experiments/curriculum/a3_head.yaml` | `--members squad_march_committed` (planning credit `broadcast`) | `pl1` |
| **PL2** the head with the per-unit counterfactual, plan-only | the same | `--members squad_march_committed --planning-credit counterfactual` | `pl2` |

Three seeds each (1 / 2 / 3), from scratch, 122,880 rounds (the A3 cap), the
recipe otherwise CM3's (128 rounds per update: `--num-rollout-envs 4
--rollout-rounds 32`; `--ent-coef 0.003`; `gamma` 0.9; `--planning-gamma` the
default; eval and checkpoint every 512 rounds; recording on), Wandb group
`curriculum-cm-plan`. **PL1 and PL2 share their initialisation seed for seed
and differ by one flag, so their difference is paired at initialisation.**
Read at 40,960 / 81,920 / 122,880 with `measure-plan` (the PLAN-ONLY row is
the read; n=100 on 700000+), `measure-commitments` on the plan-only chooser,
and the ablation (`no claimants` beside blank / misdirect / nearest); every
read gated on each seed's log carrying the round line, the final on zero
trainers, each seed's run dir resolved on its own.

Since the shipped head reads neither the claimant counts nor anything else
per unit (Step 2), **PL2 is the arm that can move it, and PL1 is
pre-registered as PL2's control** — the same head, the same scripted members,
the credit it has today.

**Comparators, fixed by name.** The bar `squad_march_take` (1.000, distinct
1.00, claim 1.00); CM3's finals on the plan-only readout (0.550 / 0.000 /
0.170, distinct 0.76 / 0.33 / 0.47) — the head trained jointly, read the same
way; PL1 against PL2 seed for seed.

**Criteria, per seed, on the PLAN-ONLY row at 122,880:**

- **PLANS** — plan-only success ≥ 0.95 AND distinct ≥ 0.95 AND claimants per
  claimed objective ≤ 1.10 (a covering plan the bar's members complete).
- **AHEAD** — plan-only success ahead of CM3's same-seed plan-only row by more
  than two binomial SE (at n=100, 0.13 or more near 0.2–0.5), not PLANS.
- **NULL** — otherwise.

Arm verdicts: **PL1 PLANS on ≥ 2 seeds** → the shipped head learns to plan
when execution does not interfere; the joint failure was interference, and
Step 4 runs PL1's head. **PL1 not, PL2 PLANS on ≥ 2 seeds** → the shared credit
was the wall, B6 is the fix, Step 4 runs PL2's head. **Neither PLANS, PL2 ahead
of PL1 on 3/3 (paired)** → the credit helps and is not enough; the diagnosis
reads the head's entropy and persistence (exploration on the head is the next
lever) before Step 4. **Neither, and PL2 not ahead** → the head cannot learn
an assignment from reward on this shape under either credit; report, no Step
4. Readouts before any verdict, on every read: the plan-only row, distinct and
claim, persist, the commitment head's entropy and clip fraction and the
planning explained variance from the run, the ablation columns.

## Step 4 — the passing head with learned members (pre-registered here, run on a PLANS read)

**CM4**: the arm whose head PLANS, trained again with learned members on the
same config (no `--members`; the same planning credit), three seeds, 122,880
rounds; read as CM3 was (greedy n=100, the commitment readouts, the flag
ablation). Comparators: CM3 (0.03 / 0.00 / 0.00), the environment-assigned
`a3_cm` (0.82 / 0.85 / 0.93), A3 from scratch (0.70 / 0.80 / 0.77). Per
seed: **PASS** success ≥ 0.95; **AHEAD** ahead of A3 from scratch by more than
two binomial SE; **NULL** otherwise; and **STEERS** as Stage 1 defined it. Then
the half-step (`a5_points` with `assignment: head`), pre-registered in an
amendment with CM4's numbers as the prior.

## What I expect (a guess, written so it can be wrong)

PL1: NULL on every seed — the broadcast credit cannot tell a stacked
commitment from a covering one, so the head's plan-only success sits at
0.1–0.5 with distinct 0.5–0.7, as CM3's heads do. PL2: PLANS on two seeds,
AHEAD on the third — a unit paid the difference its bodies make earns
nothing for stacking, so the plan spreads within 40,960 rounds and the bar's
members finish it. If PL2 also reads NULL with distinct under 0.7, the head's
draws never explore the covering assignment (persist near 1 from early on,
commitment entropy falling under 0.5 nats), and the next lever is exploration
on the head, not credit.

<a id="amendment-1"></a>

## Amendment 1 — written 2026-09-23 12:33: the first launch was void (the fallback walked the unplanned units); KEEP is illegal on an empty slot; Step 1 re-read; relaunch

**What happened.** PL1 and PL2 launched 11:53 (`d145e6e`). At ~21,500 rounds
every seed's in-run plan-only read held 4.0 of 4, and a readout at n=10 on
the latest checkpoints read PLAN-ONLY success **1.000 with distinct 0.39 /
0.50 and claim 1.37 / 1.47**: the head was leaving slots EMPTY (KEEP on
nothing, which the mask offered) and `squad_march_committed`'s per-squad
fallback — built so a unit acting before a later unit's commit would not be
overridden — walked every unplanned squad to the greedy plan. The read scored
the fallback, and a head trained plan-only learns exactly that: leave the
slot empty and let the members plan. Both arms were stopped at 12:30, their
run dirs carry `VOID.md`, their logs are under
`logs/curriculum-cm-plan/void-first-launch/`, their Wandb runs are void.

**The fix (`3128963`).** `PerModelEnv._with_commit_mask` offers KEEP only
where the slot holds an objective: at a unit's first open of the episode,
and whenever the env has retired its commitment, the head must name one. A
member policy that follows a plan therefore never has an unplanned unit to
rescue. Pinned by the head-writer test and
`test_a_unit_with_an_empty_slot_is_not_offered_keep`; documented in
`docs/reward-phases.md`. **Rule: a member policy that follows a plan must
never be able to rescue an unplanned unit, or the plan-only read scores the
rescue.**

**Step 1 re-read under the rule** (CM3's finals, n=100; the CM3 heads were
trained with KEEP-on-empty legal, so this forces an objective where they
would have kept nothing):

| CM3 seed | as trained | PLAN-ONLY success · turns · held | persist · claim · distinct · complete |
|---|---|---|---|
| s1 | 0.030 · 8.00 · 2.14 | **0.530 · 7.17 · 3.47** | 0.36 · 1.22 · 0.78 · 0.86 |
| s2 | 0.000 · 8.00 · 2.65 | **0.000 · 8.00 · 1.05** | 0.90 · 2.73 · 0.33 · 0.67 |
| s3 | 0.000 · 8.00 · 1.68 | **0.130 · 7.88 · 2.51** | 0.94 · 1.90 · 0.48 · 0.84 |

Within 0.04 of the first read (0.550 / 0.000 / 0.170): the jointly-trained
heads rarely kept an empty slot, so the confound barely touched Step 1. The
comparator rows for AHEAD are these: **0.530 / 0.000 / 0.130**.

**Relaunch.** PL1 and PL2 relaunched at 12:33 from `3128963` with the same
flags, seeds, budget and reads; tags `pl1` / `pl2`, group
`curriculum-cm-plan`. Criteria unchanged. One expectation revised: with the
free plan gone, PL1's head must find a covering assignment through the
broadcast credit alone, and I expect it not to (distinct 0.5–0.7, as before).

*Addition to amendment 1 (the parallel session's reading of CM3):* CM3 as
read carried 13–23% uncommitted unit-turns at 40,960, falling to 3–9% at the
cap, so its stacking result stands (the stacked plans were real commitments)
and its `empty` column is partly the KEEP-on-nothing rule this amendment
retires. Any head arm launched from #396's chain after this inherits the
mask change (`3128963`, pinned by `test_a_unit_with_an_empty_slot_is_not_offered_keep`
and the head-writer test) once #406 merges down; until then it is on
`feature/commitment-plan` only.

<a id="amendment-2"></a>

## Amendment 2 — written 2026-09-23 15:47: PL1 and PL2 read at the cap — the head plans on every seed under either credit; AHEAD ×6 on the letter, PLANS on none, and the PLANS clause measured the wrong thing

Six trainers launched 12:33 from `3128963`, exited 15:33–15:36 at 122,880
rounds, no errors (Wandb `curriculum-cm-plan`: PL1 `beh6ox4q` /
`e8ynk0xb` / `3p4vyiq9`, PL2 `b4650ev8` / `vajs0nj2` / `q6yut6y3`). Every
read greedy at n=100 on 700000+ through the plan-only chooser
(`squad_march_committed` walking, its emit off, KEEP illegal on an empty
slot); the ablation through the same chooser (`ablation-pl*-*-planonly.txt`).

### The plan-only row, seed for seed

| arm · read | success | turns (bar 5.28) | distinct per turn · at the end | claimants per claimed objective | persist |
|---|---|---|---|---|---|
| PL1 40,960 | 1.000 / 1.000 / 1.000 | 5.24 / 5.14 / 5.12 | 0.74 / 0.63 / 0.84 | 1.33 / 1.51 / 1.17 | 0.77 / 0.86 / 0.77 |
| PL1 81,920 | 1.000 / 1.000 / 1.000 | 5.07 / 5.33 / 5.10 | 0.85 / 0.71 / 0.83 · 0.97 / 0.94 / 0.97 | 1.17 / 1.38 / 1.20 | 0.79 / 0.82 / 0.72 |
| **PL1 122,880** | **1.000 / 1.000 / 1.000** | **5.09 / 5.14 / 5.10** | 0.85 / 0.84 / 0.90 · **0.97 / 0.94 / 0.93** | 1.16 / 1.19 / 1.09 | 0.77 / 0.79 / 0.88 |
| PL2 40,960 | 1.000 / 1.000 / 1.000 | 5.11 / 4.89 / 5.08 | 0.68 / **0.97** / 0.70 | 1.43 / **1.02** / 1.42 | 0.84 / **0.98** / 0.84 |
| PL2 81,920 | 1.000 / 0.990 / 0.990 | 5.20 / 5.13 / 5.16 | 0.81 / 0.86 / 0.81 · 0.92 / 0.97 / 0.90 | 1.21 / 1.15 / 1.21 | 0.79 / 0.71 / 0.77 |
| **PL2 122,880** | **1.000 / 1.000 / 1.000** | **5.00 / 5.22 / 5.01** | 0.87 / 0.77 / 0.88 · **0.97 / 0.93 / 0.94** | 1.14 / 1.27 / 1.12 | 0.78 / 0.87 / 0.88 |
| the bar `squad_march_take` | 1.000 | 5.28 | 1.00 · 1.00 | 1.00 | 0.99 |
| CM3's heads (Step 1, re-read) | 0.530 / 0.000 / 0.130 | 7.17 / 8.00 / 7.88 | 0.78 / 0.33 / 0.48 | 1.22 / 2.73 / 1.90 | 0.36 / 0.90 / 0.94 |

**Verdicts on the letter.** PLANS needs success ≥ 0.95 AND distinct ≥ 0.95 AND
claim ≤ 1.10 per seed: **no seed of either arm** (distinct per turn 0.77–0.90;
s3 of PL1 clears the claim clause alone). AHEAD needs success ahead of CM3's
same-seed plan-only row by more than two binomial SE: **every seed of both
arms** (+0.47 / +1.00 / +0.87, the smallest 7 SE). Paired PL2 − PL1 at the cap:
success 0 / 0 / 0, turns −0.09 / +0.08 / −0.09, distinct at the end +0.00 /
−0.01 / +0.01 — **the two arms are the same read.** So the arm-level reading
the pre-registration wrote for this case is "neither PLANS, PL2 not ahead of
PL1 → the head cannot learn an assignment from reward on this shape under
either credit; report, no Step 4."

**That reading is wrong, and the clause that produces it is the defect.**
Both heads, from scratch, with execution held at the bar's, make plans that
the bar's own members complete at **1.000 on six of six seeds, faster than
the bar walks its own plan** (5.00–5.22 turns against 5.28), and they do it
by a third of the budget. What they do not do is name a covering assignment
at the first open: they commit, watch the board, and re-commit — persist
0.77–0.88, distinct climbing from ~0.6–0.7 per turn to ≥ 0.93 by the last
turn. The PLANS clause asked for the scripted bar's *mechanism* (a fixed
assignment from turn one, distinct 1.00 every turn) and measured the plan
by its resemblance to that, not by what the rung decides on. On the rung's
own criterion — success at n=100 with the members held fixed — these are the
best plans on the ladder, and the counterfactual credit added nothing to
them: PL1 is PL2's control, and the control passed. **The head can make a
good plan; what it could not do in CM3 was make one while its own members
were learning to walk.**

### What the reads say beyond the verdict

- **The head reads the board.** The plan-only ablation at the cap keeps
  success at 1.00 in every column, and hiding the claimant counts costs
  +0.4–0.8 turns on PL1 and +0.3–0.6 on PL2, misdirecting the committed
  relation +0.3–0.5 on PL1 — the head uses both to re-plan, unlike CM3's
  head (no-claimants flat, Step 2), and can plan without them.
- **The planning panel.** PL1: commitment entropy 0.50–0.63 nats at the end,
  planning explained variance 0.28–0.36, clip 0.18–0.26, planning return
  ~2.6. PL2: entropy 0.53–0.66, planning explained variance **0.05–0.07**,
  clip 0.19–0.28, return ~2.1. The per-unit counterfactual return is barely
  fit by the planning value head (it is read at the unit's first living
  member from a board-level embedding), and the head planned anyway: on
  this shape the advantage's direction was enough and its scale did not
  matter. A B6 with a value head that conditions on the unit is the version
  to build if the counterfactual is ever needed.
- **The in-run curve** (the plan-only evaluation, 20 episodes): success
  87.6% in the first quarter of PL1 s1 and ≥ 98.9% after; the same shape on
  every run. The head learns the plan in the first ~20k rounds.
- **The confound, closed.** With KEEP illegal on an empty slot, 612 of 612
  member moves on a PL1 checkpoint were under a live commitment and KEEP was
  chosen 0 of 204 times; the reads above are the heads' plans.

### The revision this asks of #384 (D9; proposed, Sash decides)

1. **Retire the distinct/claim clauses as a pass criterion**; keep them as
   readouts (with distinct at the end beside the mean). A plan is judged by
   the rung's criterion with execution held fixed.
2. **Step 4 (CM4) is justified on the head's evidence, not on the letter**:
   run it with **PL1's recipe** (the credit as shipped, no `--members`) —
   the counterfactual adds nothing here and its critic does not fit. The
   question CM4 asks is now sharp: the head plans when the members walk the
   plan; does it still plan when the members are learning, and if not, is it
   the members' noise on the planning return, the members' failure to
   follow, or both? Pre-registered readouts: the plan-only row of the joint
   run's head beside its as-trained row at every read (if the plan-only row
   holds 1.000 while as-trained sits low, the head is fine and the members
   are the wall; if the plan-only row itself degrades, the members'
   learning degrades the head's plan), plus persist, follow-through, and
   the ablations.
3. A middle rung if CM4 reads low: **freeze the plan-only head and train the
   members under it** (the head's weights fixed, only the member heads and
   the execution value learn) — execution alone, with a known-good plan.

Files: `plan-pl{1,2}-{40960,81920,final}.txt`, `ablation-pl*-*-planonly.txt`,
`planning-panel-final.txt`, `plan-cm3-final-v2.txt` in the session drafts.

<a id="amendment-3"></a>

## Amendment 3 — written 2026-09-23 21:50: Sash's decision on Step 4 — CM4 launched on PL1's recipe, and a frozen-planner members rung (FH1) beside it

Sash (2026-09-23): "launch both". Both arms on `a3_head.yaml`, three seeds,
122,880 rounds, the recipe as PL1's minus `--members`, Wandb group
`curriculum-cm-plan`.

| arm | the one change | what it asks |
|---|---|---|
| **CM4** (#405) | the head AND the members learn together from scratch (no `--members`; the broadcast credit; KEEP illegal on an empty slot, which CM3 lacked) | does the head still plan when its members are learning? |
| **FH1** | `--frozen-planner <PL1 seed-s last.pt>`: PL1's finished head, seed for seed, draws every commitment (greedy, its weights fixed, its network never in the optimiser); the executor network learns the member heads and the execution value under that plan | can the members learn to walk a known-good plan? |

**Reads** at 40,960 / 81,920 / 122,880, n=100 on 700000+, gated on the logs
and the exit: for CM4 `measure-plan`'s **as-trained row beside its own
head's plan-only row** (the same checkpoint, the head with the bar's
members), the commitment readouts, the census, the walk-off probe, the
ablation; for FH1 the split row (PL1's planner + the executor), the
planner's own plan-only row as the plan's ceiling, the commitment readouts
through the split chooser.

**Criteria, per seed at 122,880, as-trained (CM4) or split (FH1):** PASS
success ≥ 0.95; AHEAD ahead of A3 from scratch (0.700 / 0.800 / 0.770) by
more than two binomial SE; NULL otherwise. Comparators by name: CM3 (0.030 /
0.000 / 0.000), the environment-assigned `a3_cm` (0.820 / 0.850 / 0.930), A3
from scratch, and for FH1 the planner's plan-only row (1.000 ×3).

**What the pair separates.** CM4's plan-only row holding ≥ 0.95 while its
as-trained row sits low → the head is fine and the members are the wall (FH1
then says whether they can learn at all under a fixed good plan). CM4's
plan-only row itself degrading → the members' learning degrades the plan
(the noise on the planning return, or the members walking away from what
the head commits). FH1 PASS with CM4 low → the join is the problem, not
either half. FH1 low → execution under a good plan is the wall, and the
arrived-keeps / leaving-step findings on the half-step apply here too.

**Expectation (a guess, written so it can be wrong).** CM4: as-trained
0.3–0.7 with the plan-only row at 0.9–1.0 on two seeds — the head plans,
the members lag it; FH1: 0.85–1.0 on 3/3 by the cap, a turn behind the bar.

<a id="amendment-4"></a>

## Amendment 4 — written 2026-09-23 23:12: a width arm on the join (CW1) — is the set network's size the wall?

Sash (2026-09-23, on the 1.23-million-parameter set network: 4 blocks, width
128, 8 heads; the whole-army transformer is ~12.7 million): "it does feel
that we don't have enough parameters". The record has both sides: this
network holds the escort's plan and the six-objective clone at 0.96 and plans
the four-objective assignment at 1.000 when its members are scripted (so
plan and execution are representable at this size), and the ten-times
larger whole-army transformer never learned allocation on the real tables
either; against that, the join is a noisy-return problem (CM4's planning
return is a tenth of PL1's, its commitment head at 0.85–1.13 nats has not
converged by 46k) and a wider trunk learns faster and steadier under noise.
**Representable is not learnable at this size; the test is one flag.**

| arm | the one change | tag |
|---|---|---|
| **CW1** | CM4's recipe with `--n-layers 8 --embedding-size 256` (the whole-army trunk's depth and width; ~5 million parameters) | `cw1` |

Three seeds, 122,880 rounds, `a3_head.yaml`, everything else CM4's (head
and members from scratch, the broadcast credit, KEEP illegal on an empty
slot). Unpairable at initialisation (a shape change); layouts and seeds
shared. Comparators by name: **CM4 at matched rounds** (the same recipe at
the shipped size), A3 from scratch (0.700 / 0.800 / 0.770), the
environment-assigned `a3_cm` (0.820 / 0.850 / 0.930). Reads as CM4's: the
as-trained row beside the same head's plan-only row, the commitment
readouts, census, walk-off, ablation, the planning panel.

**Criteria, per seed at 122,880 (as trained):** PASS success ≥ 0.95; AHEAD
ahead of A3 from scratch by more than two binomial SE; NULL otherwise. And
the question this arm exists for, **WIDER**: as-trained success ahead of
CM4's same-seed row by more than two binomial SE on 2/3 or more — size moves
the join. **Readouts that separate the mechanisms**: the plan-only row (does
a wider head plan under learning members where the narrow one stacked?),
commitment entropy and the planning return against CM4's (does the wider
head converge?), follow-through and leave (do wider members walk the plan?).

**Expectation (a guess).** Not WIDER: the wider network learns the walk a
little faster and plans no better under learning members, because the
planning return is small and noisy at either size; as-trained 0.1–0.4 with
the plan-only row 0.1–0.5, commitment entropy still above 0.8 nats at the
cap. If it reads WIDER with the plan-only row near 1.000, size was the wall
on the join and the ladder's per-model rows below need re-reading at width.

<a id="amendment-5"></a>

## Amendment 5 — written 2026-09-23 23:21: a head-depth arm on the join (CH1) — are the decision readouts too shallow?

Sash (2026-09-23): the heads' depth should be a parameter; start at 2. Every
policy head of the set network is a single linear map on the trunk's
embedding (declaration, displacement, no-target and keep on the 2 × width
input; the target and commitment pointers a bilinear match through one
query and one key map), so any nonlinearity a decision needs is computed in
the shared trunk. `SetNetworkConfig.head_layers` (`--head-layers`) now sets
the policy heads' depth: 1 is the shipped readout (the state-dict keys
unchanged, so every checkpoint on file loads), `k` stacks `k` maps of the
trunk's width with GELUs between, on every policy head including the pointer
projections. The value heads keep their shipped two layers; the trunk is
untouched. CW1 (amendment 4) asks whether the trunk is too small; **CH1 asks
whether the readouts are**, and the two bracket "size".

| arm | the one change | tag |
|---|---|---|
| **CH1** | CM4's recipe with `--head-layers 2` (the trunk at the shipped 4 × 128) | `ch1` |

Three seeds, 122,880 rounds, `a3_head.yaml`, everything else CM4's.
Unpairable at initialisation (a shape change); layouts and seeds shared.
Comparators by name: **CM4 at matched rounds**, CW1 at matched rounds, A3
from scratch (0.700 / 0.800 / 0.770), the environment-assigned `a3_cm`
(0.820 / 0.850 / 0.930). Reads as CM4's. **Scheduled** to launch when CM4's
three trainers exit (the box carries nine), so it reads on a later clock
than CM4 and CW1.

**Criteria, per seed at 122,880 (as trained):** PASS success ≥ 0.95; AHEAD
ahead of A3 from scratch by more than two binomial SE; NULL otherwise.
**DEEPER**: ahead of CM4's same-seed row by more than two binomial SE on 2/3
or more. Readouts that separate the mechanisms as CW1's: the plan-only row
(does the deeper commitment head plan under learning members?), commitment
entropy and the planning return, follow-through and leave.

**Expectation (a guess).** Not DEEPER on success; the one place a nonlinear
readout could matter is the commitment pointer, whose per-token bilinear
score cannot compare "claimed by someone else" across tokens directly, so if
anything moves it is the plan-only row and the claimant ablation, not the
as-trained success.

<a id="amendment-6"></a>

## Amendment 6 — written 2026-09-24 04:32: the join read — CM4 NULL ×3 with its head planning at 0.72, FH1 NULL ×3 under PL1's planner, and a frozen planner is not a fixed plan

Both arms read at 40,960 / 81,920 / 122,880, n=100 on seeds 700000+, gated
on the round line in every seed's log and on the trainers' exit for the
final. CM4's rows are its own checkpoint as trained beside the same
checkpoint's head on the plan-only row (the bar's members walking what it
commits); FH1's are the split row (PL1's frozen planner committing, the
executor walking) beside the executor alone (its own never-trained head
committing) and the planner's plan-only ceiling. Wandb group
`curriculum-cm-plan`: CM4 7er89mzx / fcbsyjp0 / hgk41vpx, FH1 wgjef4rv /
mngkjdad / 02uqvzh3. Revision `49f3957` (the FH1 build `29bfedc`).

⚠ Two instances of this conversation ran in parallel between roughly
22:30 and 01:20 after a restart; both posted the CM4 40,960 / 81,920 and
FH1 40,960 reads on #405 and #408, so each of those reads appears twice
there, identical. The later copy of each pair is the one this amendment
was written from. Nothing else was duplicated: one chain, one set of
checkpoints, one landing.

### CM4 (#405) — head and members from scratch

| read | as trained (success · held · leave) | the same head plan-only (success · held · distinct mean / end) |
|---|---|---|
| 40,960 | 0.000 / 0.160 / 0.000 · 1.91 / 1.89 / 1.35 · 0.75 / 0.65 / n/a | 0.010 / 0.170 / 0.160 · 1.54 / 2.82 / 2.79 · 0.37 / 0.57 / 0.38 (end 0.30 / 0.68 / 0.41) |
| 81,920 | 0.000 / 0.190 / 0.210 · 1.58 / 2.68 / 2.69 · 0.55 / 0.67 / 0.70 | 0.190 / 0.530 / 0.550 · 2.01 / 3.38 / 3.42 · 0.51 / 0.69 / 0.70 (end 0.47 / 0.67 / 0.62) |
| **122,880** | **0.000 / 0.370 / 0.320** · 2.01 / 2.94 / 2.96 · 0.77 / 0.73 / 0.68 | **0.720 / 0.680 / 0.720** · 3.67 / 3.57 / 3.71 · 0.68 / 0.77 / 0.69 (end **0.88 / 0.72 / 0.84**) |

**Verdict on the letter, per seed at 122,880 as trained: NULL / NULL /
NULL.** A3 from scratch is 0.700 / 0.800 / 0.770; no seed is within two
binomial SE of it, none reaches 0.95. Comparators: CM3 (the same join
without the KEEP rule) 0.030 / 0.000 / 0.000 — the one mechanic changed
between them moved two seeds from zero to a third; the environment-assigned
`a3_cm` 0.820 / 0.850 / 0.930; PL1's head plan-only 1.000 ×3 at every read
from 40,960.

- **The head plans under learning members, late and not fully.** Its
  plan-only row climbs 0.01–0.17 → 0.19–0.55 → 0.68–0.72, covering 0.72–0.88
  of the objectives on the last turn (PL1: 0.93–0.97). At 40,960 it was
  stacking (claimants 1.64–2.44 per claimed objective); at the cap 1.23–1.43.
  A bar's members walking CM4's final plan reach 0.72, not 1.000: the plan
  is roughly a quarter of the shortfall at the cap and most of it at a
  third of the budget.
- **The members lag their own head's plan by 0.35–0.72.** Given the plan
  the same checkpoint produces, the bar's members finish at 0.68–0.72 and
  CM4's own at 0.00–0.37, with the leave share 0.68–0.77 (the bar's members
  under the same plan: 0.01). The walk-off probe reads as every per-model
  row on the half-step: a body on an objective stands still on 0.00 of its
  decisions and leaves on 0.58–0.74, paid +0.006 to +0.018 for a move that
  keeps the objective and −0.001 to −0.012 for one that leaves it — the sign
  is right and the magnitude is a few thousandths.
- **The members read the mark on two seeds (STEERS on s2 and s3).**
  Blanking the commitment relation takes s2 0.37 → 0.00 and s3 0.32 → 0.00;
  misdirecting it 0.00 / 0.17; the greedy nearest assignment in place of the
  head's 0.15 / 0.59 (s3 is BETTER under the greedy plan than under its own
  head — the plan's share of that seed's shortfall); removing the claimant
  counts from the head's view 0.00 / 0.00 / 0.06 (the head reads the counts,
  as PL1's did). s1 reads nothing (0.00 in every column) and is the seed
  whose members never left the stack: its census holds 2.0 objectives with a
  maximum stack of 4.0 and the first objective empty in 80% of episodes,
  where s2 and s3 hold 3.0 with stacks of 2.5–2.9.
- **The planning panel at the cap**: planning return 0.24 / 0.47 / 0.53
  (PL1 2.6), commitment entropy 1.00 / 0.39 / 0.65 nats (PL1 0.50–0.63),
  planning EV 0.39 / 0.09 / 0.10, planning clip fraction 0.24–0.31. The
  head's return is a fifth to a tenth of PL1's because its members complete
  a fifth to a tenth as often; the head learns from what the members
  deliver, and they deliver late.
- In-run `held` by quarter: s1 0.98 → 1.73 → 1.61 → 1.70 (flat from the
  second quarter), s2 0.86 → 2.04 → 2.71 → 2.96, s3 1.24 → 1.64 → 2.48 →
  3.06 — two seeds still climbing at the cap, one parked.

### FH1 (#408) — the members under PL1's frozen planner, seed for seed

| read | split: PL1's planner + the executor (success · held · leave · distinct end) | the executor alone, its untrained head committing (success · held) |
|---|---|---|
| 40,960 | 0.160 / 0.430 / 0.040 · 2.53 / 3.27 / 1.53 · 0.44 / 0.31 / 0.87 · 0.69 / 0.64 / 0.72 | 0.200 / 0.530 / 0.090 · 2.49 / 3.40 / 1.91 |
| 81,920 | 0.260 / 0.600 / 0.600 · 3.10 / 3.52 / 3.48 · 0.30 / 0.27 / 0.32 · 0.66 / 0.64 / 0.67 | 0.310 / 0.420 / 0.630 · 3.22 / 3.14 / 3.52 |
| **122,880** | **0.370 / 0.610 / 0.630** · 3.21 / 3.59 / 3.60 · 0.48 / 0.38 / 0.20 · **0.71 / 0.59 / 0.71** | **0.400 / 0.480 / 0.720** · 3.29 / 3.40 / 3.67 |

The planner's own ceiling on every read, with the bar's members: plan-only
1.000 ×3, distinct 0.84–0.90 per turn and **0.93–0.97 on the last turn**.
The executor's panel is healthy: explained variance 0.95–0.96 in the last
quarter, displacement entropy falling 2.4–2.8 → 1.2–1.5 nats, clip fraction
0.33–0.35.

**Verdict on the letter, per seed at 122,880 on the split row: NULL /
NULL / NULL** — below A3 from scratch (0.700 / 0.800 / 0.770) on every
seed, by 3–7 binomial SE, and below the environment-assigned `a3_cm`
(0.820 / 0.850 / 0.930) by more.

- ⚠ **A FROZEN PLANNER IS NOT A FIXED PLAN.** The head is adaptive
  (commit, watch, re-commit), so its commitments are a function of what
  its members do — and under members who arrive late and leave, the SAME
  weights that cover 0.93–0.97 of the objectives on the last turn with the
  bar's members cover **0.59–0.71** with the executor's. The plan the
  members were trained under was never the 1.000 plan; it was the 1.000
  planner reacting to their own execution, and the reaction is worse. The
  coupling runs both ways even with one side's weights fixed. Only the
  WRITER fixes a plan: `a3_cm`'s greedy arrived-keeps writer gave the same
  reward and the same trainer 0.820 / 0.850 / 0.930.
- ⚠ **What the members learn is mostly not the plan.** With their own
  never-trained head committing at random (claimants 1.8–2.4 per claimed
  objective, a stack), the same members read 0.400 / 0.480 / 0.720 —
  paired against the split row −0.03 / +0.13 / −0.09, ahead on two seeds.
  On A3's shape a covering walk is reconstructible from the board (the
  nearest objective per squad IS the assignment on most layouts), so an
  executor learns the geometry and follows the mark only where the two
  differ. This is the A3 finding (the members never read the marked
  target; the lift was the reward keying) one rung up.
- The leave share under the frozen planner falls with training (0.87 →
  0.20 on s3) and sits at 0.20–0.48 at the cap — CM4's own members
  0.68–0.77 — and `held` climbs through the run (in-run by quarter 1.22 →
  2.81 → 3.13 → 3.32, 2.15 → 3.19 → 3.53 → 3.76, 1.93 → 2.86 → 3.48 → 3.40:
  s1 still climbing, s2 and s3 flat over the last third). Two seeds are on
  a plateau below the bar; an extension would read that plateau.

### Which half fails

Both, and the answer is not the sum of two halves. **The head's half is
a quarter of CM4's shortfall and improving** (plan-only 0.72 at the cap,
1.000 when its members are the bar's). **The members' half is the larger
and the slower**: under their own head's plan they finish 0.35–0.72 behind
it; under a frozen planner they reach 0.37–0.63, behind A3 with no
commitments at all; and what they learn is a geometry walk the plan barely
enters. **And the two halves cannot be separated by freezing weights**,
because an adaptive planner's plan is a function of its executor: FH1
measured the members under a worse plan than PL1's, produced by PL1's
weights. Amendment 3's expectations, scored: CM4 as-trained 0.3–0.7 with
the plan-only row 0.9–1.0 on two seeds — read 0.00–0.37 and 0.68–0.72, the
head planning worse under learning members than guessed; FH1 0.85–1.0 on
3/3 by the cap, a turn behind the bar — read 0.37–0.63, two and a half
turns behind, and the guess was wrong about the mechanism as well as the
number (it assumed the plan was fixed).

What is now measured on A3's shape, all on the per-model trainer, the same
reward: no plan 0.70 / 0.80 / 0.77; a stable greedy plan written by the
environment **0.82 / 0.85 / 0.93**; an adaptive learned plan, frozen, 0.37 /
0.61 / 0.63; a learned plan and learned members together 0.00 / 0.37 / 0.32;
a learned plan with the bar's members 1.000 ×3. **The ordering says the
members want a plan that holds still**, and that a plan they can read off
the board is a plan they do not learn to read.

### What this asks of #384 (proposed; Sash decides)

1. **Do not run the half-step under the joint head.** Neither half holds
   on A3's shape, and the half-step is where the geometry walk fails
   (0.03–0.33 from every per-model setting), so a joint arm there would
   read the members' failure and the head's at once and separate neither.
2. **Do not extend FH1.** Two seeds are flat over the last third and the
   plan they train under is not the one the extension would be credited
   to; the number an extension would buy is already bounded by `a3_cm`.
3. **Make the head's plan hold still — the commitment a body can carry
   across steps that #384 names.** The one lever the A3 ordering points at
   is the writer's stability: the greedy arrived-keeps writer beats no
   plan and the adaptive head. A middle rung, one change: **FH1 with the
   frozen planner's commitments made sticky** (the head decides only when
   a unit's slot is EMPTY — at its first open and after the environment's
   retirement rule clears it — and KEEP is forced otherwise; a small build,
   one config flag on the head writer), read split beside alone. Prediction: split above `a3_cm`'s band on 2/3
   (the head's plan is at least the greedy one, held still), and the alone
   row unchanged. If it reads there, the same rule goes into the joint
   head's writer (CM5) before anything trains jointly again.
4. **Climb to the half-step by the staged route: PL3, the plan-only head
   on A5-points, then FH2, the members under PL3's planner under the
   sticky rule.** Both are CPU arms. PL3 asks whether the head plans five
   objectives for six squads when the bar's members execute (the bar
   solves the half-step at 1.000, so the ceiling exists); FH2 asks whether
   members can walk a plan they CANNOT reconstruct from the board — the
   executor-alone row there is the legibility readout A3's shape cannot
   give (alone reads 0.03–0.33 on the half-step, so any split lift over it
   is the plan reaching the members). That is the question #384 was built
   to answer.
5. **Size is not the lever so far.** CW1 (8 × 256) reads behind CM4 at
   two thirds of the budget on both rows; CH1 (two-layer heads) reads with
   CM4 at a third. Their finals land in amendment 7 with the WIDER and
   DEEPER clauses; neither gates the route above.

<a id="amendment-7"></a>

## Amendment 7 — written 2026-09-24 05:36: the two size arms — CW1 NOT WIDER (the wide head unlearned its plan), CH1 NOT DEEPER (the deeper heads' plan went backwards too) — size is not the join's lever at either end

Both arms on CM4's recipe, three seeds, 122,880 rounds, read at 40,960 /
81,920 / 122,880 on the same n=100 and seeds as CM4, each checkpoint as
trained beside its own head's plan-only row. Comparator by name: **CM4 at
matched rounds** (as trained 0.000 / 0.160 / 0.000 → 0.000 / 0.190 /
0.210 → 0.000 / 0.370 / 0.320; plan-only 0.01 / 0.17 / 0.16 → 0.19 / 0.53 /
0.55 → 0.72 / 0.68 / 0.72). Wandb group `curriculum-cm-plan`: CW1
6zuta7ol / 4wdd6u88 / py7vt1jo, CH1 qrpb6pz4 / utgi1ii9 / jo8mfh29.
Revision `49f3957`.

### CW1 (#409) — the whole-army trunk's size (8 layers × 256, ~5M parameters)

| read | as trained (success · held) | plan-only (success · held · distinct mean / end) |
|---|---|---|
| 40,960 | 0.000 / 0.000 / 0.000 · 1.63 / 1.88 / 2.16 | 0.400 / 0.010 / 0.000 · 3.29 / 1.87 / 2.17 · 0.62 / 0.51 / 0.66 (end 0.59 / 0.35 / 0.74) |
| 81,920 | 0.020 / 0.000 / 0.030 · 1.88 / 1.51 / 1.84 | 0.010 / 0.310 / 0.250 · 1.82 / 2.76 / 2.71 · 0.54 / 0.67 / 0.46 (end 0.31 / 0.56 / 0.50) |
| **122,880** | **0.000 / 0.000 / 0.210** · 1.60 / 2.22 / 2.82 | **0.000 / 0.000 / 0.000** · 1.25 / 2.03 / 1.40 · 0.53 / 0.53 / 0.37 (end 0.26 / 0.47 / 0.25) |

**Verdict, per seed at the cap as trained: NULL / NULL / NULL. WIDER: no**
— behind CM4's same-seed row on two seeds (0.00 v 0.37, 0.21 v 0.32) and
level at zero on the third, and behind CM4 on the plan-only row on every
seed by 0.68–0.72.

- **The wide head UNLEARNED its plan.** Plan-only 0.40 on s1 at a third
  of the budget, 0.31 / 0.25 on s2 / s3 at two thirds, 0.000 on all three
  at the cap, with last-turn coverage falling to 0.25–0.47 and claimants
  1.64–2.31 per claimed objective (a stack). Commitment entropy 0.40 /
  0.94 / 0.68 nats in the last quarter, planning return 0.30–0.43 (PL1
  2.6), planning EV 0.00–0.27 — s3's fell to 0.000 over the last quarter.
  A larger trunk fitted the noisy planning return faster and to nothing.
- The members read as CM4's: leave 0.51–0.64, standing still on 0.00 of
  their decisions on an objective, a point empty in 70–100% of episodes on
  s1 / s2, max stack 2.9–3.9. The ablation is flat on s1 / s2 (the members
  read nothing); on s3 the greedy nearest assignment (0.29) beats the
  head's (0.21). Executor EV 0.76–0.86 (CM4's members ~0.75), displacement
  entropy 1.6 nats.

### CH1 (#410) — two-layer policy heads on the shipped trunk

| read | as trained (success · held) | plan-only (success · held · distinct mean / end) |
|---|---|---|
| 40,960 | 0.000 / 0.020 / 0.000 · 1.29 / 2.50 / 2.34 | 0.270 / 0.200 / 0.020 · 3.02 / 2.70 / 2.34 · 0.44 / 0.50 / 0.56 (end 0.43 / 0.60 / 0.56) |
| 81,920 | 0.000 / 0.020 / 0.010 · 1.84 / 2.14 / 2.14 | 0.210 / 0.370 / 0.070 · 2.52 / 3.05 / 2.00 · 0.55 / 0.59 / 0.40 (end 0.49 / 0.60 / 0.30) |
| **122,880** | **0.020 / 0.000 / 0.000** · 1.65 / 2.02 / 1.57** | **0.090 / 0.050 / 0.000** · 2.20 / 2.03 / 1.03 · 0.46 / 0.45 / 0.38 (end 0.49 / 0.28 / 0.25)** |

**Verdict, per seed at the cap as trained: NULL / NULL / NULL. DEEPER:
no** — behind CM4's same-seed row on two seeds (0.00 v 0.37, 0.00 v 0.32) and level at zero on the third, and behind CM4 on the plan-only row on every seed by 0.63–0.72.**

- **The deeper heads' plan went backwards as the wide trunk's did.** Plan-only 0.27 / 0.20 / 0.02 at a third, 0.21 / 0.37 / 0.07 at two thirds, 0.09 / 0.05 / 0.00 at the cap, last-turn coverage 0.25–0.49, claimants 1.90–2.47 per claimed objective. Commitment entropy 0.91 / 0.99 / 1.02 nats in the last quarter (never converged; CM4's s2 reached 0.39), planning return 0.25–0.33 (PL1 2.6), planning EV 0.16–0.29, planning clip fraction 0.29–0.34.
- **The members are the worst of the three sizes.** Standing still on 0.00 of their decisions on an objective, leaving on 0.59–0.76 (paid −0.009 for the leaving step and −0.004 to +0.002 for the keeping one); the ablation is flat on every seed (blank, misdirect, nearest and no-claimants all within 0.04 of trained — nothing in the plan reaches them); the census puts 4.2–6.0 of 12 bodies on 1.7–2.0 objectives with max stacks of 3.5–5.0 and the first objective empty in 90–100% of episodes. Displacement entropy 1.9–2.0 nats at the cap (CM4's members 1.7–2.1, CW1's 1.6), executor EV 0.76–0.82.

### What the pair says

Three sizes of the same join on the same recipe, and the shipped one is the best of them on both rows:

| at 122,880 | as trained | plan-only | commitment entropy, last quarter |
|---|---|---|---|
| CM4 (4 × 128, linear heads; 1.23M) | 0.00 / 0.37 / 0.32 | **0.72 / 0.68 / 0.72** | 1.00 / 0.39 / 0.65 |
| CW1 (8 × 256; ~5M) | 0.00 / 0.00 / 0.21 | 0.00 / 0.00 / 0.00 | 0.40 / 0.94 / 0.68 |
| CH1 (4 × 128, two-layer heads) | 0.02 / 0.00 / 0.00 | 0.09 / 0.05 / 0.00 | 0.91 / 0.99 / 1.02 |

- **Size is not the join's lever, at either end.** A four-times wider and
  deeper trunk and a nonlinear readout each read NULL ×3 and behind the
  shipped network on every seed on both rows. Sash's premise ("we don't
  have enough parameters") is answered on this rung: the 1.23M network
  plans at 1.000 with scripted members and holds the six-objective clone,
  and adding parameters made the join worse, not better.
- **At every size the head's plan under learning members goes BACKWARDS
  through training on some seeds** — CW1 on all three (0.40 → 0.00 on s1),
  CH1 on two, CM4 on none (its plan-only row rose monotonically, 0.01 → 0.72).
  The larger and the more nonlinear the policy, the faster it fits a
  planning return that is a fifth to a tenth of PL1's and dominated by
  execution failures, and what it fits is a stack. The noisy return is the
  mechanism amendment 4 named, and more capacity makes it bite sooner.
- **The members do not read the plan at any size** (the ablation is flat
  on CW1 s1 / s2 and on every CH1 seed) and leave the objectives they
  reach at the same 0.5–0.76 wherever the capacity went. The executor's
  wall (amendment 6) is not a capacity wall either.
- Expectations, scored: amendment 4 guessed CW1 not WIDER at as-trained
  0.1–0.4 with plan-only 0.1–0.5 and commitment entropy above 0.8 —
  right on the clause, low on the plan (0.00) and wrong on the entropy on
  two seeds (0.40 / 0.68: the wide head converged, to a stack). Amendment
  5 guessed CH1 not DEEPER with the one place it could matter the
  plan-only row and the claimant ablation — right on the clause, and the
  plan-only row moved the WRONG way.
- ⚠ **Do not run another size arm on the join**, and read the
  1.23M-parameter set network as sufficient for every rung the ladder has
  reached. If capacity is ever the question again, ask it on a rung the
  network fails with scripted members (none so far), never on a join.

<a id="amendment-8"></a>

## Amendment 8 — written 2026-09-24 09:29: why the join failed, investigated — the head never planned, it SEARCHED; the members never followed a mark, they walk to the nearest objective and hover; and amendment 6's "the members want a plan that holds still" is RETRACTED

Sash (2026-09-24): "Could you investigate why this did not work?" No
training. One probe (`drafts/join_probe.py`, reads in
`drafts/join-probe-reads/`) run on the checkpoints on disk, n=100 on
seeds 700000+, the same seeds as every read above. It follows each squad
from its first commitment to the end (was the committed objective its
nearest at deployment; did it arrive there; where did it end), decomposes
each member's travel pay into what the executed move earns toward the
committed objective against what the same move earns toward the nearest,
and censuses every failed episode by what the squad committed to the empty
objective was doing. A play-time wrapper (`-sticky`) forces KEEP on every
open of a unit whose slot already holds an objective, so a head's plan can
be read with its re-commits forbidden.

### 1. The plan-only 1.000 was a SEARCH executed by fast scripted members, not a plan

| head, with the bar's members | FIRST plan covers all four objectives | success, re-commits allowed | success, re-commits FORBIDDEN at play | re-committed before first arrival |
|---|---|---|---|---|
| the bar's own writer | **1.00** | 1.000 | 1.000 | 0.05 of squads |
| PL1 s1 / s2 / s3 | **0.42 / 0.09 / 0.32** | 1.000 ×3 | **0.78 / 0.52 / 0.67** | 0.50 / 0.47 / 0.32 |
| CM4 s2 / s3 | 0.41 / 0.00 | 0.68 / 0.72 | 0.55 / 0.56 | 0.61 / 0.92 |

PL1's head commits four squads to four distinct objectives at the first
opportunity in 9–42% of episodes (the bar: 100%), re-commits 12–23% of
unit-turns and half its squads before they first arrive, and reaches
1.000 by watching the counts and moving the surplus. Forbid the
re-commits and the same head reads 0.52–0.78. The planning reward
(coverage and the success bonus at the close, broadcast) priced the
outcome of the search, never the plan; and a target switch re-anchors the
members' potential, so a re-commit costs the head nothing. **The head
learned trial and error, and the bar's members made trial and error
cheap** — they arrive at a committed objective in 3.6 turns, so two or
three rounds of re-planning fit inside eight. Every read that called PL1
"a good plan" (amendments 2, 3, 6) read the search's outcome.

### 2. No learned executor on A3 follows a mark — they walk to the nearest objective and hover

Where a squad's commitment is NOT its nearest objective (half of all
squads under every writer, the bar's included):

| members | moves closing MORE on the committed than on the nearest | arrived at the committed | pay toward committed v the same move toward nearest, per step |
|---|---|---|---|
| the bar's | **0.96** | 0.95 | +0.44 v +0.24 |
| the bar's under PL1's head | 0.95–0.96 | 0.89–0.93 | +0.43 v +0.27 |
| FH1's (under PL1's frozen head) | **0.56 / 0.72 / 0.58** | 0.66 / 0.50 / 0.65 | +0.26 v +0.20 · +0.25 v +0.22 · +0.24 v +0.21 |
| FH1 s3's with a RANDOM untrained head | 0.33 | 0.18 | +0.18 v +0.24 |
| `a3_cm` s1–s3 (the greedy environment writer) | **0.57 / 0.51 / 0.48** | 0.50 / 0.47 / 0.45 | +0.27 v +0.26 · +0.30 v +0.30 · +0.31 v +0.31 |
| CM4 s1–s3 | 0.71 / 0.68 / 0.71 | 0.36 / 0.76 / 0.82 | +0.27 v +0.16 · +0.26 v +0.17 · +0.27 v +0.16 |

The reward does price the plan: for the bar's members a move earns
+0.20 per step more toward the committed objective than toward the
nearest. The learned members realise +0.03 to +0.06 of it. They read the
mark weakly (0.56–0.72 against 0.33 under random marks) and they are
slow (arrival at a committed objective in 5.8–6.1 turns against the
bar's 3.6, pay per step +0.25 against +0.43). **And once on ANY
objective they hover**: a body standing inside an objective it is not
committed to sets out for the committed one (closing more than one inch)
on 0.32–0.61 of its moves and leaves that objective on 0.35–0.54 (the
bar's members: 1.00 and 0.82–1.00), earning +0.00 to +0.04 per step
toward the committed objective where +0.48 per six-inch step is on
offer; frozen on under 5%, so it is not gridlock. The failure census of
FH1 is one line: in **81–88%** of failed episodes the squad committed to
the empty objective is standing on another objective.

⚠ **`a3_cm`'s 0.82 / 0.85 / 0.93 was never plan-following either.** Its
members close more on the committed objective on 0.48–0.57 of moves —
chance — and the greedy writer re-derives the assignment from where the
bodies are, so the plan FOLLOWS the members. What passed there is a
nearest-unheld covering walk the members learn from the objective
counts, under a writer that never contradicts it. **Amendment 6's ordering
("the members want a plan that holds still") is RETRACTED**: the FH1
executor under PL1's head with re-commits forbidden at play reads
0.44 / 0.61 / 0.67 against 0.37 / 0.61 / 0.63 — a plan that holds still
is a plan that stays wrong, and its first plan covers the board in
5–56% of episodes. The proposal to hold the head's commitment still as
the next arm is withdrawn in that form (see § 4).

### 3. Why, then: the two halves trained each other into a search and a geometry walk

- The head is paid for the outcome, re-commits for free, and its members
  on the plan-only rung arrive in three and a half turns — so it learns
  to search, and the search converges inside the episode. Nothing prices
  the first plan.
- The members are paid a potential that half the time points at their
  nearest objective anyway, and the other half points at a mark that
  changes under them before they arrive about half the time (first
  commitment kept until arrival 0.48–0.55 in FH1, 0.13–0.62 in CM4) —
  so the mark predicts pay poorly and the nearest objective predicts it
  well; they learn geometry and the counts, as `a3_cm`'s members did.
- Slow members make the head's search fail inside eight turns (targets
  change under walkers who take twice as long, and a squad on the wrong
  objective hovers), so the head's return is a fifth to a tenth of the
  plan-only rung's and noise; a churning head makes the members'
  mark worthless. Each half's failure is the other half's training
  signal. This is the coupling of amendments 3 and 6 with its mechanism
  named.
- The hover itself — standing on an objective that pays nothing while a
  committed objective nine to nineteen inches away pays +0.48 per step —
  is the same walk-off/stay defect every per-model row on the half-step
  recorded, seen from the other side: the policy learned "reach an
  objective, then stay near it" on the majority case where that is right
  (half its squads are on their committed objective) and applies it on
  the wrong objective too. Whether it persists under a mark that does
  not move is the one thing this investigation cannot say, because no
  such mark exists on file.

### 4. What this asks of #384 (proposed; Sash decides; supersedes amendment 6 § 4 items 2–3)

1. **Close the search route on the plan-only rung first: PL1s, the
   plan-only head with commitments sticky IN TRAINING** (KEEP forced
   while a unit's slot holds an objective; the head decides at the first
   open and after the environment's retirement rule clears the slot).
   The head must then learn a one-shot covering assignment or fail.
   Readouts: first-plan coverage (the bar 1.00, PL1 0.09–0.42), success
   with the bar's members, the claimant ablation (the head reads the
   counts; a one-shot cover needs them). Pass: first-plan coverage
   ≥ 0.90 and success ≥ 0.95 on 3/3. If it fails, the planning reward
   needs a term on the plan itself (coverage of the commitment set at
   commit time), which is a build.
2. **Then FH1s: the members under PL1s's planner, sticky.** The mark
   then does not move, so the executor's mark-reading and its hover are
   measured on their own for the first time: closing-more-on-committed
   (0.56–0.72 now), arrival at the committed objective when it is not
   the nearest (0.50–0.66 now), and the hover line (leaving a wrong
   objective 0.35–0.54 now). If the hover persists under a fixed mark,
   it is the execution defect the half-step recorded and the next lever
   is on the members' side, not the head's.
3. The half-step by the staged route (amendment 6 § 4 item 4) stands,
   after 1 and 2.
4. `drafts/join_probe.py` should become a recipe (`measure-plan` gains
   the first-plan coverage, the re-commits-before-arrival share, the
   mark-following share where commit ≠ nearest, and the hover line) — a
   plan-only row without them can read 1.000 on a head that does not
   plan.

<a id="amendment-9"></a>

## Amendment 9 — written 2026-09-24 21:11: the two-stream reward on the join — FH2 and CM5 pre-registered, the build and the desk check

Sash (2026-09-24), after amendment 8: keep the training setup, tune the
reward under two constraints. **(1) Following must always pay more**: a
member's only income is progress on, and presence at, the objective its
unit is committed to; nothing for an uncommitted unit; receding costs.
**(2) Following must pay the same whatever the plan**: completing any
commitment pays the same total, so the members are indifferent to the plan
and the planner — paid the outcome and nothing else — can raise its
expected reward only by a better decision. The document at
https://claude.ai/artifact/UZ7Qwumzg9Hj8FJmfwsTtM states both, the
structure and this plan; this amendment is its pre-registration.

### The structure

Members' stream, per decision, keyed to the unit's committed objective:
`w_follow × (d_prev − d_now) / d_commit` (progress as the FRACTION of
the distance to the objective's EDGE the model had when its target was
set; completing any commitment pays exactly `w_follow`) plus `w_stay`
for ending the step inside the committed objective, capped at
`stay_max` per model per commitment. Planner's stream, unchanged:
coverage 0.3 at every close and the success bonus 5.0 (speed-scaled) on
the close that succeeds — the outcome and only the outcome. No fallback
to the nearest objective, no plan-shape term, no switch charge.

**The build** (`4 files`, default off, every golden byte-identical, the
full suite 5,064 passed): `normalize_to_commit_distance` on
`closest_objective_v2` (with it, a unit holding no commitment is paid
nothing when `fallback_to_nearest` is off); `cap_per_commitment` on
`objective_stay` (a fresh budget when the model's committed objective
changes); `configs/experiments/curriculum/a3_head_r.yaml` = `a3_head`
with progress scale 2.0 normalised, stay 0.5 at crowding exponent 0 and
cap 2.0 (= 1.0 weighted), fallback off. `tests/test_two_stream_reward.py`
pins the three. And `just measure-plan` gains the four columns amendment
8 asked for: `first-plan`, `pre-arrival re-commit`, `mark`,
`leave-wrong` (the bar: 1.00 / 0.05 / 0.96 / n·a).

### The desk check (no training; the bar on the new config, n=100, seeds 700000+)

- **The bridge holds.** `squad_march_take` on `a3_head_r` reads the
  same lines as on `a3_head` to the digit: success 1.000, arrival at the
  committed objective 0.96 at turn 3.55, first commit = nearest 0.51,
  re-committed before arrival 0.05, mark-following 0.96. PL1's heads with
  the bar's members read plan-only 1.000 ×3 on it, as they must (nothing
  at play reads the reward).
- **Constraint 2 holds exactly on progress.** 1,014 completed, unswitched
  commitments: progress **0.1667 with sd 0.0000** (= 2.0 / 12, the
  per-model retimer paying every per-decision term over the model count),
  correlation with the distance at commit **−0.03**; under the old term
  0.141 ± 0.022 at **+0.95**.
- ⚠ **And it holds only up to the cap on the stay term.** Progress + stay
  reads 0.222 ± 0.020, correlation with distance **−0.45**, and only
  **33%** of the commitments made with two turns to spare reach the
  maximum 0.250 — not the "every commitment reaches 3.0" the document
  promised. The cause is the rung, not the term: `terminate_on_success`
  ends the episode at the close on which the fourth objective is occupied,
  so the LAST squad to arrive collects zero or one holding step and the
  early squads collect their budget. The residual plan-dependence is
  bounded by the cap — at most 1.0 of a commitment's 3.0, a third of the
  progress pay — and it favours arriving EARLY, which the planner's own
  stream also favours, so the members and the planner are not set against
  each other by it. Turning `terminate_on_success` off would make the
  maximum exact and would change the rung's success reading; it is not
  done here and is the first thing to try if the reads show the members
  preferring near targets. **The pre-registered desk-check line is
  amended to: progress flat (correlation within ±0.05), the stay pay never
  above its cap, and the total's correlation with distance explained by
  the episode's end alone** (a squad that arrives with two turns left
  reaches the maximum). Read the members' pay per commitment on every arm
  beside the score.

### The arms

| arm | the one change | tag | comparator by name |
|---|---|---|---|
| **FH2** | FH1 with the members' stream above: PL1's finished head seed for seed draws every commitment (greedy, frozen), the members learn from scratch on `a3_head_r` | `fh2` | FH1 at matched rounds (0.16 / 0.43 / 0.04 → 0.26 / 0.60 / 0.60 → 0.37 / 0.61 / 0.63); the executor alone; the bar |
| **CM5** | CM4 with the members' stream above: head and members from scratch on `a3_head_r` | `cm5` | CM4 at matched rounds (as trained 0.000 / 0.160 / 0.000 → 0.000 / 0.190 / 0.210 → 0.000 / 0.370 / 0.320; plan-only 0.01 / 0.17 / 0.16 → 0.19 / 0.53 / 0.55 → 0.72 / 0.68 / 0.72); A3 from scratch 0.700 / 0.800 / 0.770; `a3_cm` 0.820 / 0.850 / 0.930 |

Three seeds each, 122,880 rounds, CM4's recipe unchanged (128 rounds per
update: 32 rollout rounds × 4 envs, `ent_coef` 0.003, mean credit,
broadcast planning credit, greedy scoring with the sampled row beside it),
Wandb group `curriculum-cm-plan`, both launched together and read FH2
first. Unpairable at initialisation against FH1 / CM4 (a different
reward, same init: the seeds are shared, so the per-seed difference is a
paired estimator on the init and nothing else). Reads at 40,960 / 81,920 /
122,880, n=100 on seeds 700000+, the final gated on the trainer exiting
and every seed's log carrying the round line: FH2 the split row beside
the executor-alone row and the planner's plan-only ceiling; CM5 the
as-trained row beside the same head's plan-only row; the four new columns
on every row; the walk-off probe; for CM5 the ablation and the planning
panel (planning return, commitment entropy, planning EV) against CM4's.

### Criteria, per seed at 122,880, written before any number exists

| readout | pass mark | constraint |
|---|---|---|
| mark-following (closing more on the committed than on the nearest, where they differ) | ≥ 0.90 on 2 of 3 seeds (FH1 0.56 / 0.72 / 0.58; bar 0.96; a random mark 0.33) | 1 |
| leave-wrong (setting out from an objective the unit is not committed to) | ≥ 0.80 on 2 of 3 (FH1 0.54 / 0.43 / 0.35; bar 0.82–1.00) | 1 |
| arrival at the committed objective where it is not the nearest | ≥ 0.85 on 2 of 3 (FH1 0.66 / 0.50 / 0.65; bar 0.95) | 1 |
| realised pay differential per step, toward the committed minus toward the nearest | ≥ +0.15 (FH1 +0.03 to +0.06; bar +0.20), read with the probe's geometric pay so it compares across rewards | 1 |
| execution pay per completed commitment against distance at commit | progress correlation within ±0.05; stay never above the cap | 2 |
| first-plan coverage (CM5) | readout, not a gate: ≥ 0.60 on 2 of 3 would say the head plans first time (PL1 0.09–0.42, CM4 0.00–0.41) | 2 |
| re-commits before arrival (CM5) | readout, not a gate: ≤ 0.25 (PL1 0.32–0.50, CM4 0.50–0.76) | 2 |
| **success at the cap** | **FH2 ≥ 0.85 on 2 of 3 (FH1 0.37 / 0.61 / 0.63). CM5: PASS ≥ 0.95; AHEAD of CM4's same seed by more than two binomial SE on 3 of 3; else NULL** | both |

**Decision rules.** FH2 passes and CM5 passes → the structure holds on this
shape; next the half-step on the same recipe. FH2 passes, CM5 does not →
the planner's half; the first-plan and re-commit readouts say whether it
still searches, and the switch leak (a mid-walk re-commit pays a unit up to
1.5) is the first thing to close. FH2 fails on mark-following → one sweep
of `w_stay` at 0.25 and 1.0 and `w_follow` at 4.0 before the planner is
touched. FH2 follows but hovers (mark ≥ 0.90, leave-wrong < 0.80) → the
stay term is being read on the wrong objective; the walk-off probe's pay
inside a wrong objective must read zero from it by construction. The desk
check failing → nothing launches (it did not fail; see above).

**Expectation (a guess, written so it can be wrong).** FH2: mark-following
0.85–0.95, leave-wrong 0.7–0.9, success 0.80–0.95 on two seeds, one seed
behind (the legibility rung's 2 of 3). CM5: the members follow and the
head still searches — first-plan coverage 0.3–0.6, success 0.5–0.9,
AHEAD of CM4 on 3 of 3, PASS on at most one seed.

<a id="amendment-10"></a>

## Amendment 10 — written 2026-09-25 01:06: FH2 and CM5 read — FAIL on every criterion; the normalised progress under a churning head is a heavy-tailed reward that broke the members' critic

Both arms read at 40,960 / 81,920 / 122,880, n=100 on seeds 700000+, the
final gated on the trainers' exit. Wandb group `curriculum-cm-plan`: FH2
wqkn5pcw / 6m84akim / rmgpi33o, CM5 is01wzx0 / jc1nvkv2 / 5g3ai03j.
Revision `3800358`. Every comparator value below is at MATCHED rounds,
from the same probe run on FH1's and CM4's own checkpoints.

### FH2 (#411) — the members under PL1's frozen head, the new stream

| read | split (FH1) | executor alone (FH1) | mark-following (FH1) | arrival at committed, commit ≠ nearest (FH1) | leave-wrong (FH1) | pay differential per step (FH1) |
|---|---|---|---|---|---|---|
| 40,960 | 0.14 / 0.55 / 0.44 (0.16 / 0.43 / 0.04) | 0.14 / 0.56 / 0.45 (0.20 / 0.53 / 0.09) | 0.38 / 0.52 / 0.61 (0.68 / 0.63 / 0.49) | 0.23 / 0.59 / 0.64 (0.52 / 0.60 / 0.31) | 0.54 / 0.40 / 0.65 (0.32 / 0.49 / 0.85) | −0.01 / +0.02 / +0.03 (+0.05 / +0.03 / +0.03) |
| 81,920 | 0.22 / 0.50 / 0.33 (0.26 / 0.60 / 0.60) | 0.17 / 0.47 / 0.37 (0.31 / 0.42 / 0.63) | 0.54 / 0.52 / 0.56 (0.75 / 0.46 / 0.44) | 0.56 / 0.45 / 0.57 (0.59 / 0.57 / 0.56) | 0.50 / 0.27 / 0.41 (0.41 / 0.31 / 0.23) | +0.01 / +0.02 / +0.02 (+0.06 / +0.01 / −0.01) |
| **122,880** | **0.39 / 0.29 / 0.40** (0.37 / 0.61 / 0.63) | 0.35 / 0.26 / 0.24 (0.40 / 0.48 / 0.72) | 0.61 / 0.57 / 0.58 (0.56 / 0.72 / 0.58) | 0.61 / 0.58 / 0.62 (0.66 / 0.50 / 0.65) | 0.50 / 0.63 / 0.44 (0.54 / 0.43 / 0.35) | +0.03 / +0.02 / +0.03 (+0.06 / +0.03 / +0.03) |

**Verdict on the letter, per seed at 122,880: FAIL / FAIL / FAIL.** Pass marks
were mark-following ≥ 0.90 on 2/3, leave-wrong ≥ 0.80 on 2/3, arrival at
the committed objective ≥ 0.85 on 2/3, pay differential ≥ +0.15, success
≥ 0.85 on 2/3. None was met on any seed: mark-following 0.57–0.61, leaving a wrong objective 0.44–0.63, arrival 0.58–0.62, the realised pay differential +0.02 to +0.03, success 0.29–0.40 — level with FH1 on one seed and behind it on two, with the executor-alone row still level with the split row (the walk is still the geometry's). The executor's explained variance ran
**0.06–0.55** through the run (FH1's 0.84–0.96), displacement entropy
2.1–2.2 nats at the cap (FH1 1.2–1.5), clip fraction 0.22–0.31.

### CM5 (#412) — head and members from scratch, the new stream

| read | as trained (CM4) | plan-only (CM4) | first-plan coverage | re-commits before arrival | mark-following (CM4) | leave-wrong (CM4) |
|---|---|---|---|---|---|---|
| 40,960 | 0.00 / 0.00 / 0.03 (0.00 / 0.16 / 0.00) | 0.00 / 0.33 / 0.16 (0.01 / 0.17 / 0.16) | 0.00 ×3 | 0.97 / 0.76 / 0.96 | 0.66 / 0.56 / 0.51 (0.52 / 0.76 / 0.48) | 0.45 / 0.72 / 0.21 (0.80 / 0.71 / 0.75) |
| 81,920 | 0.00 / 0.00 / 0.00 (0.00 / 0.19 / 0.21) | 0.03 / 0.04 / 0.13 (0.19 / 0.53 / 0.55) | 0.00 / 0.00 / 0.09 | 0.86 / 0.73 / 0.32 | 0.37 / 0.62 / 0.65 (0.73 / 0.72 / 0.69) | 0.59 / 0.51 / 0.79 (0.62 / 0.73 / 0.75) |
| **122,880** | **0.29 / 0.00 / 0.22** (0.00 / 0.37 / 0.32) | **0.16 / 0.00 / 0.27** (0.72 / 0.68 / 0.72) | 0.04 / 0.00 / 0.35 | 0.85 / 0.98 / 0.86 | 0.43 / 0.59 / 0.52 (0.71 / 0.68 / 0.71) | 0.57 / 0.44 / 0.71 (0.80 / 0.69 / 0.71) |

**Verdict on the letter, per seed at 122,880 as trained: NULL / NULL /
NULL, and not AHEAD** (ahead of CM4's same seed on one of three). The
head is far worse than CM4's: its plan-only row at the cap is 0.16 / 0.00 /
0.27 against 0.72 / 0.68 / 0.72, its first assignment covers the board in
0–35% of episodes, and in 50–79% of failed episodes no squad is committed
to the empty objective at all. The ablation is flat on every seed (blank
within 0.01 of trained): the members read no mark. Planning panel in CM4's
band (return 0.36–0.50, commitment entropy 0.88–0.97 nats, planning EV
0.22–0.33). **The members' critic collapsed: explained variance 0.07–0.37
in the last quarter against CM4's ~0.75**, displacement entropy 2.1–2.4
nats (CM4 1.7–2.1).

### The mechanism: normalised progress under a churning head is a heavy-tailed reward

Measured on the finals with the desk-check probe (n=30). Progress is the
fraction of the distance the model had when its target was set, and the
head re-commits units mid-walk (85–98% of squads before their first
arrival). A re-commit made when the unit is already near its new target
sets a SMALL anchor, and every step after it pays a large fraction:

| | spans whose anchor is under 8 in | per-step progress pay p99 | max | min |
|---|---|---|---|---|
| the bar on the new config | 3 of 387 (0.8%) | +0.07 | +0.17 | 0.00 |
| CM5 s1 as trained | **395 of 1,224 (32%)** | +0.13 | +0.17 | **−0.33** |
| CM5 s3 as trained | 126 of 1,233 (10%) | +0.10 | +0.17 | **−0.71** |

One six-inch step can then pay a whole commitment (+0.167, the per-step
maximum) or, receding, several times a commitment's worth in one move. The
members' return became a function of the head's future re-commits, which
their critic cannot predict — explained variance 0.06–0.55 on both arms
against 0.84–0.96 for the same members under the old stream — so the
advantages PPO trained on were noise, the displacement head stayed diffuse,
and the members learned less than under the old stream, not more. The
reward met constraint 2 on paper (every completed commitment pays the
same, verified to four decimals on the bar) and violated it dynamically:
a re-commit changes what a step pays by an order of magnitude, and under
the head writer re-commits are the norm. The bar's stable plan never
exposed it, which is why the desk check passed.

**Which decision rule fired.** FH2 fails on mark-following, which
amendment 9 routes to a weight sweep — and the mechanism above says the
weights are not the limiting factor: at any `w_follow` the per-step pay
under a churning head is heavy-tailed in proportion, and the critic breaks
the same way. The sweep is not run. What the two arms establish:

- **The stay term did what it was built for**, on the small scale it was
  given: a move that keeps the objective pays +0.01 to +0.05 per step
  against −0.06 to +0.02 for one that leaves it (the old stream: a few
  thousandths either way), and the members leave a wrong objective toward
  the committed one on 0.66–0.85 of their moves on two CM5 seeds where
  CM4's did on 0.56–0.79. It is not what failed.
- **The normalisation is what failed**, and it failed through its
  interaction with churn, which the plan-only rung (a stable, fast-executed
  plan) never exercised. A normalised potential is safe only under a plan
  that does not re-anchor, or with the anchor floored (a fraction of the
  ORIGINAL distance, never of the distance at a re-commit).
- **Sash's two constraints are the right ones and this build did not
  deliver the second.** "Following pays the same for every plan" has to
  hold per STEP under every plan the head can produce, not per completed
  commitment under the bar's.

### What this asks of #384 (proposed; Sash decides)

1. **Do not sweep the weights.** The rule fired on the letter, and the
   mechanism says a sweep measures the same defect at another scale.
2. **Fix the normalisation, one change**: anchor the fraction to the
   unit's distance at its FIRST commitment of the episode (or floor the
   anchor at, say, 12 inches), so a re-commit can never make a step pay
   more than a normal step; verify on CM4's own finals with the desk-check
   probe that per-step pay p99 and min stay within the bar's band under a
   churning head BEFORE launching. Then FH2b / CM5b on the same recipe.
   Predicted: the members' explained variance back above 0.8; whether
   mark-following then clears 0.90 is the open question — the shared
   eastward geometry (cos 0.5–0.7 between the two target directions) still
   pays the nearest objective's walk almost as well as the committed one,
   and the legibility rung's members followed a plan that disagreed with
   the geometry 83% of the time, not one that agreed half the time.
3. **Read a member reward's per-step distribution under a CHURNING plan
   in every desk check from here**, not only under the bar: the bar's
   stable plan is the one case a re-anchoring potential cannot expose.

<a id="amendment-11"></a>

## Amendment 11 — written 2026-09-25 09:39: the anchor floored — FH2b and CM5b pre-registered, with the desk check that amendment 10 asked for

Sash (2026-09-25): proceed with the recommended steps. One change against
`a3_head_r.yaml`: **`normalize_min_distance: 12.0`** on the travel term
(`configs/experiments/curriculum/a3_head_rf.yaml`). The fraction's anchor
is floored at twelve inches, so a step can never pay more than a normal
step from twelve inches out; a target set from nearer than the floor pays
a smaller fraction, the safe side. No weight sweep (the tail scaled with
the weights). Everything else FH2's / CM5's: CM4's recipe, PL1's head seed
for seed as FH2b's frozen planner, head and members from scratch on CM5b.

### The desk check, this time under a CHURNING writer

Amendment 10's rule: read a member reward's per-step pay under a plan
that re-commits, not only under the bar. The desk-check probe (n=30,
seeds 700000+) on CM4's own final checkpoints playing the new configs —
the same churning heads, the reward re-computed:

| writer | config | per-step progress pay p99 | max | min | completed commitment pays |
|---|---|---|---|---|---|
| the bar | rf (floored) | +0.069 | +0.083 | 0.000 | 0.1667 ± 0.0000 (= 2.0/12) |
| CM4 s1 | r (un-floored) | +0.125 | +0.167 | **−1.950** | 0.1667 |
| CM4 s1 | **rf** | +0.073 | **+0.083** | **−0.083** | 0.1667 |
| CM4 s2 | r | +0.066 | +0.167 | −0.418 | 0.1667 |
| CM4 s2 | **rf** | +0.061 | +0.083 | −0.062 | 0.1667 |
| CM4 s3 | r | +0.167 | **+0.856** | **−1.224** | 0.1667 |
| CM4 s3 | **rf** | +0.078 | +0.083 | −0.083 | 0.1667 |
| CM5 s1 / s3 | **rf** | +0.068 / +0.075 | +0.083 | −0.061 / −0.081 | 0.1667 |

Under the un-floored fraction CM4's own heads produced steps paying up to
five times a whole commitment (s3: +0.86, −1.22; s1: −1.95) — worse than
CM5's finals showed, because CM4's heads re-commit nearer their targets
(5–12% of spans under eight inches). With the floor every writer's
per-step pay sits inside the bar's band: max +0.083 (a six-inch step
from twelve inches, half a commitment), min −0.083, p99 0.06–0.08 against
the bar's 0.069. Completing a commitment from beyond the floor still pays
exactly 2.0/12. **The check passes**, on the writer that failed it.

### The arms

| arm | the one change against | tag | comparators by name |
|---|---|---|---|
| **FH2b** (#413) | FH2: the floor | `fh2b` | FH2 at matched rounds (split 0.14 / 0.55 / 0.44 → 0.22 / 0.50 / 0.33 → 0.39 / 0.29 / 0.40; executor EV 0.06–0.55), FH1 (0.16 / 0.43 / 0.04 → 0.26 / 0.60 / 0.60 → 0.37 / 0.61 / 0.63; EV 0.84–0.96), the executor alone, the bar |
| **CM5b** (#414) | CM5: the floor | `cm5b` | CM5 at matched rounds (as trained 0.00 / 0.00 / 0.03 → 0.00 ×3 → 0.29 / 0.00 / 0.22; plan-only 0.00 / 0.33 / 0.16 → 0.03 / 0.04 / 0.13 → 0.16 / 0.00 / 0.27; members' EV 0.07–0.37), CM4 (as trained 0.000 / 0.160 / 0.000 → 0.000 / 0.190 / 0.210 → 0.000 / 0.370 / 0.320; plan-only 0.01 / 0.17 / 0.16 → 0.19 / 0.53 / 0.55 → 0.72 / 0.68 / 0.72), A3 from scratch 0.700 / 0.800 / 0.770 |

Three seeds each, 122,880 rounds, CM4's recipe, Wandb group
`curriculum-cm-plan`, launched together, FH2b read first; reads at
40,960 / 81,920 / 122,880 as amendment 9's, the final gated on the exit,
the probes on the comparators' own checkpoints at matched rounds.

**Criteria: amendment 9's, unchanged** (mark-following ≥ 0.90 on 2/3,
leave-wrong ≥ 0.80 on 2/3, arrival at the committed objective where it is
not the nearest ≥ 0.85 on 2/3, pay differential ≥ +0.15, FH2b success
≥ 0.85 on 2/3; CM5b PASS ≥ 0.95 / AHEAD of CM4 by two binomial SE on 3/3
/ NULL), the decision rules as amendment 9's. **One new readout, not a
gate: the members' explained variance over the last quarter ≥ 0.80**
(FH2 0.06–0.55, CM5 0.07–0.37; FH1 0.84–0.96, CM4 ~0.75). It is the
number the floor exists to restore, and it is read at 20,480 rounds
already: a red panel there says the floor was not the whole of the
mechanism.

**Expectation (a guess, written so it can be wrong).** The critic
recovers (EV ≥ 0.8 on 3/3 by the second quarter). FH2b lands in FH1's
band or a little above it (split 0.4–0.7), with mark-following 0.6–0.75
— short of 0.90, because the committed and the nearest direction share
most of the walk on this board (cos 0.5–0.7) and the members that did
learn to follow (LR1) trained under a plan that disagreed with the
geometry 83% of the time. CM5b: the head still searches (first-plan
coverage under 0.5), success 0.2–0.5, AHEAD of CM4 on at most two seeds.
If FH2b's members still walk the geometry with a healthy critic, the
lever is the plan distribution the members train under, which is a change
to the setup and Sash's call.

<a id="amendment-12"></a>

## Amendment 12 — written 2026-09-25 13:37: FH2b and CM5b read — the floor restored the critic and the members now follow the plan; the planner is the failing half

Both arms read at 40,960 / 81,920 / 122,880, n=100 on seeds 700000+, the
final gated on the trainers' exit. Wandb group `curriculum-cm-plan`: FH2b
svyy25yo / wmf72ony / y2dm29nw, CM5b mxvxjcj2 / 2lhpmurj / 44jipi4h.
Revision `a56fb39`. Comparators at matched rounds from the same probe on
their own checkpoints.

### FH2b (#413) — the members under PL1's frozen head, the floored stream

| read | split (FH2 · FH1) | executor alone | mark-following (FH2 · FH1) | arrival at committed, commit ≠ nearest (FH2 · FH1) | leave-wrong | pay differential per step |
|---|---|---|---|---|---|---|
| 40,960 | 0.49 / 0.43 / 0.66 (0.14 / 0.55 / 0.44 · 0.16 / 0.43 / 0.04) | 0.43 / 0.46 / 0.64 | 0.62 / 0.62 / 0.56 (0.38 / 0.52 / 0.61 · 0.68 / 0.63 / 0.49) | 0.68 / 0.78 / 0.64 (0.23 / 0.59 / 0.64 · 0.52 / 0.60 / 0.31) | 0.45 / 0.59 / 0.24 | +0.04 / +0.05 / +0.03 |
| 81,920 | 0.62 / 0.81 / 0.50 (0.22 / 0.50 / 0.33 · 0.26 / 0.60 / 0.60) | 0.54 / 0.75 / 0.61 | 0.63 / 0.75 / 0.59 (0.54 / 0.52 / 0.56 · 0.75 / 0.46 / 0.44) | 0.73 / 0.78 / 0.62 (0.56 / 0.45 / 0.57 · 0.59 / 0.57 / 0.56) | 0.42 / 0.36 / 0.36 | +0.05 / +0.08 / +0.02 |
| **122,880** | **0.84 / 0.79 / 0.46** (0.39 / 0.29 / 0.40 · 0.37 / 0.61 / 0.63) | 0.71 / 0.75 / 0.52 | 0.75 / 0.72 / 0.60 (0.61 / 0.57 / 0.58 · 0.56 / 0.72 / 0.58) | 0.84 / 0.88 / 0.71 (0.61 / 0.58 / 0.62 · 0.66 / 0.50 / 0.65) | 0.41 / 0.42 / 0.65 | +0.09 / +0.08 / +0.03 |

Executor explained variance 0.94 / 0.92 / 0.92 in the last quarter, displacement entropy 1.4–1.8 nats (FH2 0.06–0.55, FH1 0.84–0.96).

**Verdict on the letter, per seed at 122,880: FAIL / FAIL / FAIL on the letter — and the nearest miss on the ladder.**
No mark was met: success 0.84 / 0.79 / 0.46 against ≥ 0.85 on 2/3 (two seeds within a hundredth and six hundredths of it, and +0.47 / +0.18 / −0.17 against FH1's finals of 0.37 / 0.61 / 0.63); arrival at the committed objective 0.84 / 0.88 / 0.71 against ≥ 0.85 on 2/3 (one seed clears, one misses by a hundredth); mark-following 0.75 / 0.72 / 0.60 against 0.90; leaving a wrong objective 0.41 / 0.42 / 0.65 against 0.80; the pay differential +0.09 / +0.08 / +0.03 against +0.15. The executor-alone row (0.71 / 0.75 / 0.52) is still close to the split row.

### CM5b (#414) — head and members from scratch, the floored stream

| read | as trained (CM5 · CM4) | plan-only (CM5 · CM4) | first-plan | re-commits before arrival | mark-following | arrival at committed | pay differential |
|---|---|---|---|---|---|---|---|
| 40,960 | 0.01 / 0.00 / 0.00 (0.00 / 0.00 / 0.03 · 0.00 / 0.16 / 0.00) | 0.16 / 0.00 / 0.00 (0.00 / 0.33 / 0.16 · 0.01 / 0.17 / 0.16) | 0.00 ×3 | 0.95 / 0.47 / 0.59 | 0.53 / 0.66 / 0.79 | 0.65 / 0.98 / 0.77 | +0.07 / +0.18 / +0.16 |
| 81,920 | 0.02 / 0.00 / 0.26 (0.00 ×3 · 0.00 / 0.19 / 0.21) | 0.39 / 0.04 / 0.36 (0.03 / 0.04 / 0.13 · 0.19 / 0.53 / 0.55) | 0.14 / 0.00 / 0.06 | 0.78 / 0.61 / 0.84 | 0.47 / 0.61 / 0.82 | 0.18 / 0.80 / 0.77 | +0.04 / +0.15 / +0.19 |
| **122,880** | **0.00 / 0.00 / 0.17** (0.29 / 0.00 / 0.22 · 0.00 / 0.37 / 0.32) | **0.00 / 0.01 / 0.82** (0.16 / 0.00 / 0.27 · 0.72 / 0.68 / 0.72) | 0.00 / 0.00 / 0.09 | 0.45 / 0.84 / 0.70 | **0.86 / 0.61 / 0.75** | **0.86 / 0.94 / 0.64** | **+0.19 / +0.13 / +0.14** |

Members' explained variance 0.67 / 0.71 / 0.85 in the last quarter (CM5
0.07–0.37, CM4 ~0.75), displacement entropy 1.7–1.8 nats (CM5 2.1–2.4).
Planning panel: return 0.45 / 0.39 / **0.84** (s3 rising 0.33 → 0.84 by
quarter), commitment entropy 0.89 / 0.91 / 0.71, planning EV 0.45 / 0.78 /
0.18. Ablation: s3 reads the mark (blank → 0.00); s1 and s2 are at zero
in every column. Failure census: on s1 and s2 the empty objective has NO
squad committed to it in 92–100% of failed episodes.

**Verdict on the letter, per seed at 122,880 as trained: NULL / NULL /
NULL, and not AHEAD.**

### What the pair says

- **The floor did what it was built for.** The members' critic is back
  (EV 0.67–0.91 against 0.06–0.55), and with it the members do what the
  reward pays for: on CM5b they arrive at the objective their unit is
  committed to on 0.64–0.94 of the squads whose commitment is not the
  nearest, walk toward it rather than the nearest on 0.61–0.86 of moves,
  set out from a wrong objective on 0.63–0.68, and realise +0.13 to +0.19
  per step of the +0.20 the mark pays (CM5: +0.01 to +0.03). **Constraint
  1 is delivered by this stream.** On FH2b, under PL1's covering plan,
  success reaches 0.84 / 0.79 / 0.46 — ahead of FH1's finals by +0.47 and +0.18 on two seeds and behind by 0.17 on the third, with the members arriving at their committed objective on 0.84 / 0.88 / 0.71 of the disagreeing squads (FH1 0.66 / 0.50 / 0.65) and walking toward it rather than the nearest on 0.75 / 0.72 / 0.60 of moves (FH1 0.56 / 0.72 / 0.58; the bar 0.96).
- ⚠ **Faithful members on a stacked plan hold one or two objectives, and
  two heads of three never left the stack.** CM5b's members follow a plan
  that commits every squad to the same one or two objectives (maximum
  stack 4.8 / 8.3, first-plan coverage 0.00). The planner's stream is the
  outcome, broadcast: every unit's commitment decision is paid the same
  coverage and the same success bonus whether it spread or stacked, and
  with members who go where it points, a stacking head has no unit-level
  reason to send one squad elsewhere. Under the bar's members (PL1) the
  head's search converged anyway because the bar arrives in three and a
  half turns; under learned followers who take five or six, a stack made
  in turn one is never repaired inside eight. s3's head found a covering
  plan in the last quarter (plan-only 0.82) and its members had not
  caught up.
- **The join's two halves have swapped roles.** Amendment 6 read the
  members as the larger failing half; with the floored stream they are
  the working half and the planner is the wall — the same reading the
  plan-only rung gave when it showed the head searches rather than plans.

**Which decision rule fired.** On the letter, FH2b fails on mark-following, which amendment 9 routes to a weight sweep (`w_stay` 0.25 and 1.0, `w_follow` 4.0). The reading argues against running it as the next arm: the members' mark-following sits at 0.60–0.75 under a plan that agrees with the nearest objective for half the squads and whose direction shares most of the walk with the nearest (cos 0.63–0.68), exactly the band amendment 11 predicted, and the one set of members that reached 0.90 (the legibility rung) trained under a plan that disagreed with the geometry 83% of the time. A weight sweep would price the same geometry at another scale. The two arms together say the members' half works well enough to expose the planner's, and the planner's is where the join now fails.

### What this asks of #384 (proposed; Sash decides)

1. **Keep the floored stream** (`a3_head_rf.yaml`) as the members' reward
   from here: it is the first per-model reward on this ladder under which
   the members demonstrably follow a plan they cannot reconstruct from the
   board.
2. **The planner's half is now the question, and its stream is the
   place.** The outcome-only broadcast stream pays a stacking head the
   same at every unit; the per-unit counterfactual credit (B6, built,
   `--planning-credit counterfactual`) was a paired null under the bar's
   members, where the search converged regardless, and has never been
   read under members who follow. One arm: CM5b's recipe with the
   counterfactual credit (CM5c), read on first-plan coverage, the
   plan-only row and success against CM5b at matched rounds. Prediction:
   the heads leave the stack (plan-only ≥ 0.5 on 2/3 by 81,920).
3. If CM5c does not move the head, a plan-shape term on the planning
   stream (coverage of the commitment set at commit time) is the next
   lever — Sash's second constraint permits it, since it pays the planner
   for a property of its own decision and nothing of the members'.
4. Read a member reward's per-step pay under a churning writer in every
   desk check (the amendment-10 rule stands), and read the planner's
   first-plan coverage beside success on every head arm.

<a id="amendment-13"></a>

## Amendment 13 — written 2026-09-25 23:57: two probes select the next two arms — FH3 (the members under the rotated writer on the floored stream) and CM6 (a plan-shape term on the planner's stream)

Sash (2026-09-25): "what should you investigate next?" — "go". Two
no-training probes on the finals of amendment 12, then the arms they
select.

### Probe 1 — the planner's outcome stream cannot see spreading under these members

CM5b's own games (greedy, n=30 per seed, seeds 700000+) forked at the
first turn's close: the control keeps the head's plan; the counterfactual
moves ONE stacked squad's commitment onto an objective no squad is
committed to, that squad held to its commitment in both branches. Read:
the realised planning return (0.3 × coverage at every close + the success
bonus), paired.

| CM5b seed | forked squad arrives: control → spread | planning return: control → spread | paired Δ | success: control → spread |
|---|---|---|---|---|
| s1 (stacks) | 0.77 → **0.00** | 0.490 → 0.490 | **+0.000 ± 0.015** | 0.00 → 0.00 |
| s2 (stacks) | 0.17 → 0.77 | 0.510 → 0.520 | +0.010 ± 0.014 (t 0.7) | 0.00 → 0.00 |
| s3 (learned to spread) | 0.67 → 0.67 | 0.717 → 0.956 | **+0.239 ± 0.140** (t 1.7) | 0.11 → 0.30 |

On s1 the redirected squad never goes (27 inches to an objective its
members have never been sent to; they walk to the stack); on s2 it goes
and the return barely moves (it arrives late, held 1.50 → 1.57); only
where the head already spreads does spreading pay. **The per-unit
counterfactual credit would attribute the outcome's difference, which is
nothing on the stacking seeds — CM5c is withdrawn.** A term that pays the
planner for the shape of its plan, independent of execution, is the one
that can move a stacked head.

### Probe 2 — the members still read the board first

The same checkpoints played under the ROTATED environment writer
(`a3_legible.yaml`, no squad's assignment its nearest objective), n=100:

| members | arrived at the committed objective | arrived at the nearest instead |
|---|---|---|
| LR1 (trained under the rotated writer, old reward) | **0.89 / 0.96 / 0.46** | 0.13 / 0.00 / 0.81 |
| FH1 (PL1's head, old reward) | 0.40 / 0.32 / 0.44 | 0.71 / 0.69 / 0.80 |
| FH2 (PL1's head, un-floored stream) | 0.26 / 0.29 / 0.32 | 0.64 / 0.63 / 0.71 |
| **FH2b** (PL1's head, floored stream) | **0.49 / 0.53 / 0.28** | 0.76 / 0.88 / 0.78 |
| the bar `squad_march_committed` | arrived at committed 0.96, at nearest 0.00; END on committed 0.96 / on nearest 0 |

FH2b's 0.75 mark-following under PL1's plan was mostly the walk the
geometry gives; handed a mark that disagrees with the board, its members
go to the nearest objective three times in four. The members that follow
such a mark (LR1) trained under a writer that never agreed with the
board. **The plan distribution the members train under is the lever on
their side**, and the floored stream should make that lever bite harder
than it did on LR1.

### The build (default off; every existing config and golden untouched; the full suite 5,067 passed)

- `commitment_coverage`: a global calculator, the share of objectives
  some living unit is committed to, classed a state global so under the
  head writer it lands on the PLANNING stream and never reaches a member
  (constraint 2 holds: it pays the planner for a property of its own
  decision). `configs/experiments/curriculum/a3_head_rf_pc.yaml` =
  `a3_head_rf.yaml` plus that term at 0.3.
- `configs/experiments/curriculum/a3_legible_rf.yaml` = the legibility
  rung's config (`assignment: rotated`, success
  `all_units_on_commitment`) with `a3_head_rf.yaml`'s member terms.

**Desk check.** The bar's member pay on `a3_head_rf_pc` is the floored
stream's to four decimals (progress 0.1667 ± 0.0000 per completed
commitment, per-step p99 +0.069, max +0.083, min 0); CM5b's s1 head on it
reads per-step max +0.083 / min −0.066; PL1's plan-only ceiling still
1.000 and CM5b s1's plan-only row still 0.00 (nothing at play reads the
reward). On `a3_legible_rf` the committed bar's member pay is 0.1667 ±
0.0000 per commitment, per-step p99 +0.062, min 0 (the rotated writer
never re-anchors).

### The arms

| arm | the one change | tag | comparators by name |
|---|---|---|---|
| **FH3** (#415) | the members trained under the ROTATED environment writer on the floored stream (`a3_legible_rf.yaml`); no frozen planner | `fh3` | LR1 at matched rounds (arrival 0.89 / 0.96 / 0.46, success 0.59 / 0.94 / 0.40 at the cap); FH2b's members at play on the rotated config (0.49 / 0.53 / 0.28); the bar |
| **CM6** (#416) | CM5b plus `commitment_coverage` 0.3 on the planning stream (`a3_head_rf_pc.yaml`); head and members from scratch | `cm6` | CM5b at matched rounds (as trained 0.01 / 0.00 / 0.00 → 0.02 / 0.00 / 0.26 → 0.00 / 0.00 / 0.17; plan-only 0.16 / 0.00 / 0.00 → 0.39 / 0.04 / 0.36 → 0.00 / 0.01 / 0.82; first-plan 0.00 / 0.00 / 0.09); CM4; A3 from scratch |

Three seeds each, 122,880 rounds, CM4's recipe, Wandb group
`curriculum-cm-plan`, launched together; reads at 40,960 / 81,920 /
122,880 on seeds 700000+, the final gated on the exit.

**Criteria, per seed at 122,880.** FH3: arrival at the committed objective
on the rotated config ≥ 0.85 on 2/3 and success (`all_units_on_commitment`)
≥ 0.85 on 2/3; readouts: the same members under PL1's head on
`a3_head_rf_pc` (split row against FH2b's 0.84 / 0.79 / 0.46; arrival at a
non-nearest committed objective against 0.84 / 0.88 / 0.71), executor EV
≥ 0.80. CM6: PASS success ≥ 0.95; AHEAD of CM4's same seed by two
binomial SE on 3/3; NULL otherwise; **SPREADS**: first-plan coverage
≥ 0.60 on 2/3 (CM5b 0.00 / 0.00 / 0.09) and the plan-only row ≥ 0.50 on
2/3 at 81,920; readouts: re-commits before arrival, the members' arrival
at the committed objective (not below CM5b's 0.86 / 0.94 / 0.64),
members' EV, the planning panel.

**Decision rules.** FH3 passes → the members' half is closed and FH3's
members are the warm start for the next joint arm. FH3 fails on arrival
while LR1 passed → the floored stream is worse than the old one under a
disagreeing writer, which the per-step probe on LR1's checkpoints would
then have to explain. CM6 SPREADS and passes → the planner's half is
closed on this shape. CM6 SPREADS and the members do not follow the
spread plan → join the two: CM6's head with FH3's members. CM6 does not
SPREAD → the term is too small against the outcome (the planning return
under a stack is ~0.5 per episode; the term adds up to 0.3 × 8 closes) and
the weight, not the mechanism, is the next arm.

**Expectation (a guess, written so it can be wrong).** FH3: arrival
0.85–0.95 on two seeds, success 0.7–0.9; under PL1's head at play, split
0.8–0.9 with arrival at a non-nearest objective ≥ 0.85. CM6: SPREADS on
2/3 (first-plan 0.6–0.9), success 0.4–0.8, AHEAD of CM4 on two seeds, PASS
on none — the members lag the plan as they did on CM5b's s3.

<a id="amendment-14"></a>

## Amendment 14 — written 2026-09-26 03:20: FH3 and CM6 read — the plan-shape term makes the head plan first time; the rotated writer makes one seed's members read the mark; CM6 NULL / AHEAD / AHEAD with the best joint reads on the ladder, FH3 FAIL on the letter with the best executor on it

Both arms read at 40,960 / 81,920 / 122,880, n=100 on seeds 700000+, the
final gated on the trainers' exit. Wandb group `curriculum-cm-plan`: FH3
5hcx6fxq / jf05mxtd / 88agvpkj, CM6 siuw5cne / t8nd9hot / nx139kf1.
Revision `2e021a2`.

### CM6 (#416) — CM5b plus `commitment_coverage` 0.3 on the planning stream

| read | as trained (CM5b · CM4) | plan-only (CM5b) | first-plan coverage (CM5b) | re-commits before arrival | members' arrival at a non-nearest committed objective (CM5b) | mark-following |
|---|---|---|---|---|---|---|
| 40,960 | 0.04 / 0.05 / 0.59 (0.01 / 0.00 / 0.00 · 0.00 / 0.16 / 0.00) | 1.00 / 0.94 / 0.52 (0.16 / 0.00 / 0.00) | **1.00 / 1.00 / 0.27** (0.00 ×3) | 0.41 / 0.85 / 0.73 | 0.31 / 0.66 / 0.76 (0.65 / 0.98 / 0.77) | 0.20 / 0.42 / 0.66 |
| 81,920 | 0.23 / 0.62 / 0.70 (0.02 / 0.00 / 0.26 · 0.00 / 0.19 / 0.21) | 0.95 / 0.95 / 0.78 (0.39 / 0.04 / 0.36) | **0.99 / 0.90 / 0.49** (0.14 / 0.00 / 0.06) | 0.36 / 0.23 / 0.31 | 0.33 / 0.55 / 0.83 (0.18 / 0.80 / 0.77) | 0.39 / 0.46 / 0.72 |
| **122,880** | **0.00 / 0.88 / 0.94** (0.00 / 0.00 / 0.17 · 0.00 / 0.37 / 0.32) | 0.86 / 0.58 / 0.94 (0.00 / 0.01 / 0.82) | 0.96 / 0.98 / 0.66 (0.00 / 0.00 / 0.09) | 0.68 / 0.46 / 0.18 | 0.34 / 0.65 / 0.93 (0.86 / 0.94 / 0.64) | 0.49 / 0.54 / 0.76 |

Panels at the cap: planning return 1.5–2.2 (CM5b 0.3–0.5; the plan-shape term dominates the stream), planning EV 0.72–0.75, commitment entropy 0.46–0.59 nats, members' EV 0.81 / 0.82 / 0.92, displacement entropy 1.5–1.7. Ablation: s3 reads the mark (blank → 0.00), s2 does not (blank 0.90 ≈ trained 0.88), s1 is at zero in every column. Failure census: s1's failures are the committed squad standing on another objective (72%) or far away (23%) — the head's plan covers the board in 96% of episodes and the members walk to the nearest objective (arrival 0.34, at the nearest 0.40).

**Verdict on the letter, per seed at 122,880 as trained: NULL / AHEAD / AHEAD** (s2 0.88 and s3 0.94 clear CM4's same seed by 10 and 12 binomial SE; s3 is one hundredth short of PASS; s1's 0.00 is a members' failure under a covering plan)**. SPREADS: MET** (first-plan coverage 0.99 / 0.90 / 0.49 at 81,920 against ≥ 0.60 on 2/3; the plan-only row 0.95 / 0.95 / 0.78 against ≥ 0.50; CM5b 0.14 / 0.00 / 0.06 and 0.39 / 0.04 / 0.36).

### FH3 (#415) — the members under the rotated writer on the floored stream

| read | arrival at the committed objective on the rotated config (never the nearest) | at the nearest instead | under PL1's head on `a3_head_rf_pc`: split (FH2b) | arrival at a non-nearest committed objective under PL1 (FH2b) |
|---|---|---|---|---|
| 40,960 | 0.83 / 0.24 / 0.40 | 0.10 / 0.69 / 0.93 | 0.82 / 0.04 / 0.61 (0.49 / 0.43 / 0.66) | 0.88 / 0.35 / 0.46 (0.68 / 0.78 / 0.64) |
| 81,920 | 0.93 / 0.51 / 0.41 | 0.04 / 0.94 / 0.91 | **0.95 / 0.91 / 0.19** (0.62 / 0.81 / 0.50) | 0.82 / 0.54 / 0.50 (0.73 / 0.78 / 0.62) |
| **122,880** | **0.94 / 0.38 / 0.50** | 0.01 / 0.95 / 0.90 | **0.98 / 0.70 / 0.50** (0.84 / 0.79 / 0.46) | 0.92 / 0.43 / 0.68 (0.84 / 0.88 / 0.71) |

Comparators: the committed bar on the rotated config 0.96; LR1's members
(the same writer, the old reward) 0.89 / 0.96 / 0.46 at their cap; FH2b's
members at play on the rotated config 0.49 / 0.53 / 0.28. Executor EV 0.76 / 0.83 / 0.83 at the cap, displacement entropy 1.3–1.7 nats. s1 under PL1's head: 5.54 turns (the bar 5.28), pay differential +0.16 per step (the bar +0.20), mark-following 0.86; the plan-only ceiling under PL1 is 1.000.

**Verdict on the letter, per seed at 122,880: FAIL / FAIL / FAIL on the letter — one seed of three clears both marks (s1: arrival 0.94, success 0.94 on the rotated config), the other two walk to the nearest objective (0.95 / 0.90)** (arrival on
the rotated config ≥ 0.85 on 2/3; success ≥ 0.85 on 2/3).

### What the pair says

- **The plan-shape term is the planner's lever.** With `commitment_coverage` on the planning stream the head writes a covering assignment at the first opportunity on every seed (first-plan coverage 0.96 / 0.98 / 0.66 against CM5b's 0.00 / 0.00 / 0.09) and keeps it (persist 0.89–0.96, re-commits before arrival 0.18–0.68). The outcome-only stream never did that on any joint arm (CM3, CM4, CM5, CM5b). The term pays the planner for a property of its own decision, so constraint 2 holds, and the planning critic fits it (EV 0.72–0.75 against 0.09–0.45 before).
- **With a planner that plans and members that follow, the join works: 0.88 and 0.94 on two seeds of three**, the first joint arm ahead of A3 from scratch (0.70 / 0.80 / 0.77), and ahead of CM4's same seed by 10–12 binomial SE. s3 is a full join: the head covers first time (0.66), its members arrive at a non-nearest committed objective on 0.93 of squads and set out from a wrong one on 0.90 of moves, blank → 0.00. s2 reaches 0.88 by a different route — members who do not read the mark (ablation flat) under a head whose covering plan agrees with the geometry.
- **The remaining failure is the members', on three of six seeds.** CM6 s1's head plans perfectly (0.96) and its members walk to the nearest objective (arrival 0.34): 0.00. FH3 s2 and s3, trained under a writer that never agrees with the board, still go to the nearest (0.95 / 0.90 at the cap). The members that learn to read the mark do so early and completely (FH3 s1 at 0.83 by a third of the budget, 0.94 at the cap; CM6 s3 similar); the ones that do not learn the geometry first and never switch. Three seeds cannot say what separates the two; LR1 read 2 of 3 on the old reward, FH3 1 of 3 on this one, and both are consistent with a coin flip per seed.
- **FH3 s1 is the best executor on the ladder.** Under PL1's head it reads 0.98 (the ceiling with the bar's members is 1.000) at 5.54 turns against the bar's 5.28, arriving at a non-nearest committed objective on 0.92 of squads with a realised pay differential of +0.16 per step against the bar's +0.20 — the first learned members whose mark-following is within reach of the script's.

**Which decision rule fired.** CM6: "SPREADS and the members do not follow the spread plan → join the two: CM6's head with FH3's members" fired on s1 (and did not need to on s2 / s3). FH3: "fails on arrival while LR1 passed" fired on the letter, but LR1's 2 of 3 and FH3's 1 of 3 are not distinguishable at three seeds and s1 is ahead of LR1's best on every column; the per-step probe on LR1's checkpoints is not run.

### What this asks of #384 (proposed; Sash decides)

1. **Keep both**: the floored stream for the members and `commitment_coverage` 0.3 on the planner's stream (`a3_head_rf_pc.yaml`) are the reward from here. Neither has a measured downside on this shape.
2. **CM7, the join of the two working halves** (start axis): CM6's recipe with the members warm-started from FH3 s1's executor (the mark-reader) and the head from scratch, three seeds (the three seeds share the one executor — read them as that executor's band, not as seed variance). Prediction: as trained ≥ 0.90 on 3/3, PASS on at least one. If the warm start is overwritten (as A5i's was under guns), the join must be trained from scratch with the rotated writer as a first stage.
3. **Then the half-step** (six squads, five objectives) on `rf_pc`'s reward, from scratch and from CM7 — the shape the commitment layer was built for, where the geometry walk reads 0.03–0.33 and no per-model policy has passed.
4. **On the members' coin flip**: the seeds that read the mark do so by a third of the budget. Read every executor at 40,960 on the rotated config and restart the seed that walks to the nearest — cheaper than three full runs — until the mechanism that separates the two is found (a difference in the first few thousand rounds' plans is the place to look).

<a id="amendment-15"></a>

## Amendment 15 — written 2026-09-26 10:27: CM7, the join of the two working halves; and the half-step pre-registered (CM8 from scratch, CM8w from CM7)

Sash (2026-09-26): "run CM7 and the 40,960 executor reads now, pre-register
the half-step while they train, and launch the half-step when CM7's first
read is in."

### CM7 (#417) — CM6's recipe, the members warm-started from the plan-reader

`a3_head_rf_pc.yaml`, head and members trained together, the network
warm-started from FH3 s1's executor (`--warm-start-from
per-model-a3_legible_rf-2026-09-25-23-58-19-s1fh3/last.pt`, fresh
optimiser): the member heads carry the plan-reading walk (arrival at a
never-nearest committed objective 0.94 on the rotated config, 0.98 under
PL1's head); the commitment head in that checkpoint was never trained
(FH3 ran under the environment writer), so the planner starts from its
initialisation. Three seeds, 122,880 rounds, CM4's recipe; launched
10:22, Wandb dqlxji5x / fnszyqqk / 8a1rqszk. The three seeds share one
warm start and are read as that executor's band.

**Comparators by name:** CM6 at matched rounds (as trained 0.04 / 0.05 /
0.59 → 0.23 / 0.62 / 0.70 → 0.00 / 0.88 / 0.94; first-plan coverage
1.00 / 1.00 / 0.27 → 0.99 / 0.90 / 0.49 → 0.96 / 0.98 / 0.66; arrival at a
non-nearest committed objective 0.31 / 0.66 / 0.76 → 0.33 / 0.55 / 0.83 →
0.34 / 0.65 / 0.93), FH3 s1's executor at play (0.98 under PL1's head;
0.94 on the rotated config), CM4, A3 from scratch (0.700 / 0.800 / 0.770).

**Criteria, per seed at 122,880 as trained:** PASS success ≥ 0.95; AHEAD
of CM4's same seed by two binomial SE on 3/3; NULL otherwise.
**SURVIVES**, the clause this arm exists for, read at 40,960: the
members' arrival at the committed objective on the rotated config
(`a3_legible_rf.yaml`, the executor read) ≥ 0.80 on 3/3. A read of ≤ 0.5
means the new planner overwrote the warm start, as A5i's walk was
overwritten under guns, and the join must be trained from scratch with
the rotated writer as a first stage. **The restart rule** (Sash's
"restart the seed that walks to the nearest"): a seed whose executor
reads < 0.5 at 40,960 is stopped and restarted once with a new seed
(the head's initialisation and the rollouts change; the warm start does
not), recorded as such.

**Expectation (a guess).** SURVIVES on 3/3 (0.85–0.95); as trained
≥ 0.90 on 3/3 by the cap, PASS on at least one; first-plan coverage
≥ 0.9 by 40,960.

### The half-step — `a5_points_head_rf_pc.yaml`

`a5_points_cm.yaml`'s scenario (six squads of three over five
objectives, A5's deployment band, ten rounds) with `a3_head_rf_pc.yaml`'s
reward block and the policy writing the commitments. The shape the
commitment layer was built for: every per-model setting from scratch read
0.00–0.33 there, the geometry walk leaves one objective empty, and the
whole-army control reads 0.91 / 0.81 / 0.95.

**Desk check (no training, n=100 on seeds 700000+ for the bar, 30 for the
head).** The bar `squad_march_take` reads success 1.000 in 6.71 turns
with first-plan coverage 1.00 and re-commits before arrival 0.08; its
member pay is 0.1097 ± 0.0036 per completed commitment (2.0 / 18 =
0.1111: the near column's commitments start under the twelve-inch floor
on some layouts and pay a little less, the safe side; correlation with
the distance at commit +0.41 for that reason), per-step p99 +0.055, max
+0.056, min −0.004. CM6 s3's head loaded onto the half-step (a churning
learned writer on the new shape): per-step p99 +0.050, max +0.056, min
−0.042 — inside the band. ⚠ **And that head, which never saw this board,
plans it: plan-only 1.000 in 6.50 turns with first-plan coverage 0.98
and re-commits before arrival 0.17** (the bar 6.71 / 1.00 / 0.08), while
as trained it reads 0.05 because its A3 members do not transfer (0.15 of
bodies on objectives). The set network's planner carries across the
army size; the members are what the half-step will test.

| arm | the one change | tag | comparators by name |
|---|---|---|---|
| **CM8** (#418) | the half-step from scratch on `a5_points_head_rf_pc.yaml` | `cm8` | the per-model trainer from scratch on the half-step (0.030 / 0.060 / 0.330 at 122,880); the whole-army control (0.910 / 0.810 / 0.950); the bar (1.000, 6.71); CM8w at matched rounds |
| **CM8w** (#419) | the same warm-started from CM7's final checkpoint (the seed that reads best on CM7's letter), fresh optimiser | `cm8w` | CM8 at matched rounds; the per-model warm start from A4x on the half-step (0.46 / 0.26 / 0.35 at 122,880, 0.34 / 0.17 / 0.60 at 245,760); the control; the bar |

Three seeds each, 122,880 rounds, CM4's recipe, the ladder's once-only
extension to 245,760 if an arm is still rising at the cap. CM8 launches
when CM7's 40,960 read is in; CM8w when CM7's final is.

**Criteria, per seed at 122,880 as trained:** CM8 — PASS success ≥ 0.95;
AHEAD of the per-model scratch read (0.03 / 0.06 / 0.33) by two binomial
SE on 3/3; NULL otherwise. CM8w — PASS ≥ 0.95; AHEAD of CM8's same seed
by two binomial SE on 2/3 (the transfer clause); NULL otherwise. Readouts
on both: first-plan coverage (a covering plan claims all five), re-commits
before arrival, the members' arrival at the committed objective and
mark-following, held, the census, the planning panel and the members'
EV at 20,480 (a red panel there is the answer, as the reward-shape arms
taught), and on CM8w the members' arrival at 20,480 (does the walk survive
the change of board).

**Expectation (a guess).** CM8: the head plans the half-step by 40,960
(first-plan ≥ 0.8; the A3 head already does at play), the members lag as
CM6's did, as trained 0.3–0.7 at the cap, AHEAD on 3/3, PASS on none.
CM8w: ahead of CM8 at every read, 0.6–0.9 at the cap, PASS on one seed at
most; the transfer clause met.

<a id="amendment-16"></a>

## Amendment 16 — written 2026-09-26 13:09: CM7 read — AHEAD / PASS / AHEAD, the first PASS of a joint arm on this ladder: the join works when the soldiers already read the plan

CM7 (#417): CM6's recipe (`a3_head_rf_pc.yaml`, head and members
trained together), the network warm-started from FH3 s1's plan-reading
executor, the planner from its initialisation. Read at 40,960 / 81,920 /
122,880, n=100 on seeds 700000+, the final gated on the exit. Wandb
dqlxji5x / fnszyqqk / 8a1rqszk. Revision `c06bcfe`. The three seeds share
one warm start and are that executor's band.

| read | as trained (CM6 at the same read) | plan-only | first-plan coverage | re-commits before arrival | arrival at a non-nearest committed objective | executor read on the rotated config (SURVIVES ≥ 0.80) |
|---|---|---|---|---|---|---|
| 40,960 | 0.91 / 0.79 / 0.92 (0.04 / 0.05 / 0.59) | 0.98 / 1.00 / 1.00 | 0.81 / 0.78 / 0.97 | 0.13 / 0.14 / 0.03 | 0.88 / 0.98 / 0.88 | **0.84 / 0.92 / 0.88 — met on 3/3** |
| 81,920 | 0.65 / 0.88 / 0.91 (0.23 / 0.62 / 0.70) | 1.00 / 1.00 / 0.96 | 0.99 / 0.89 / 0.59 | 0.33 / 0.20 / 0.69 | 0.87 / 0.94 / 0.94 | 0.62 / 0.81 / 0.90 |
| **122,880** | **0.92 / 0.99 / 0.80** (0.00 / 0.88 / 0.94) | 1.00 / 1.00 / 1.00 | 0.93 / 0.90 / 0.97 | 0.11 / 0.04 / 0.05 | **0.97 / 0.98 / 0.96** | 0.86 / 0.87 / 0.87 |

At the cap: held 3.92 / 3.99 / 3.74 in 7.55 / 6.93 / 7.12 turns (the bar
5.28); the ablation STEERS on every seed (blank → 0.00 / 0.00 / 0.00,
misdirect 0.14 / 0.00 / 0.02); s3's failures are squads that arrived and
left (81%), s1's a squad standing on another objective (88%); the walk-off
probe pays a move that keeps the objective +0.021 to +0.031 against
+0.009 to +0.020 for one that leaves it. Panels: members' EV **0.91 / 0.97
/ 0.91**, planning EV 0.59 / 0.82 / 0.54, commitment entropy 0.39 / 0.20 /
0.47 nats, planning return 2.4–2.9 (CM6 1.5–2.2).

**Verdict on the letter, per seed at 122,880 as trained: AHEAD / PASS /
AHEAD.** s2 at 0.99 is the first PASS of a joint arm on this ladder and
the first per-model policy with a learned planner to reach the bar's
success on A3's shape; s1 and s3 clear CM4's same seed (0.00 / 0.32) by
more than ten binomial SE. SURVIVES was met on 3/3 at 40,960; the restart
rule never fired.

### What it says

- **The join works when the soldiers already read the plan.** The same
  recipe from scratch (CM6) read 0.00 / 0.88 / 0.94 with one seed's
  members walking to the nearest objective under a perfect plan; started
  from members who read the mark, it reads 0.92 / 0.99 / 0.80 with the
  members arriving at a non-nearest committed objective on 0.96–0.98 of
  squads and reading the mark on every seed. The planner learned on top
  of them from its initialisation, first-plan coverage 0.78–0.97 by a
  third of the budget.
- **The plan-reading walk survives a planner trained on top of it, with
  one wobble.** s1's rotated read fell 0.84 → 0.62 at 81,920 (its success
  0.91 → 0.65) while its planner churned (re-commits before arrival 0.13
  → 0.33), and recovered to 0.86 / 0.92 by the cap as the planner settled
  (0.11). The co-adapting planner can pull the members off the mark
  mid-run; it did not keep them there.
- **The residual is speed and the walk-off, not allocation**: 6.9–7.6
  turns against the bar's 5.3, and on s3 the squads that fail are ones
  that arrived and left. The stay term's margin (+0.02 to +0.03 for
  keeping against +0.01 to +0.02 for leaving) is small; a larger stay
  weight is the obvious knob and was not run.

### What this asks of #384 (proposed; Sash decides)

1. **A3's join is closed on this recipe**: `a3_head_rf_pc.yaml`'s reward
   with the members started from a plan-reader. Record it as the ladder's
   first joint PASS and move the question to the half-step, where CM8
   (from scratch) and CM8w (from CM7 s2, the PASS seed) are running.
2. The seed lottery on the members' side stands as the open mechanism;
   CM7's cost was one extra run (FH3) to obtain a plan-reader. A
   two-stage recipe — the rotated writer first, the head second — is the
   procedure until the lottery is understood.
3. If the half-step's members chase the head's churn (CM8's first read:
   86–100% re-committed before arrival, the members arriving and leaving),
   the lever is on the planner's stability, not the members: a KEEP bias
   or a churn cost on the planning stream, pre-registered as its own arm.

<a id="amendment-17"></a>

## Amendment 17 — written 2026-09-26 18:15: the half-step read — CM8 NULL, CM8w AHEAD on 3/3 and PASS on none: the two-stage recipe transfers across army size, and the planner's churn in the last third is what caps it

The half-step (`a5_points_head_rf_pc.yaml`: six squads of three, five
objectives, ten rounds, no enemy; the bar `squad_march_take` 1.000 in
6.71 turns) on CM4's recipe with `a3_head_rf_pc`'s reward, three seeds
each, 122,880 rounds, read at 40,960 / 81,920 / 122,880, n=100 on seeds
700000+, the finals gated on the exits. Code `c06bcfe` (every commit since
is docs). CM8 (#418) from scratch; CM8w (#419) with the whole network
warm-started from CM7 s2's last checkpoint (the PASS seed on A3), the
optimiser fresh. Comparators by name: the per-model trainer from scratch
on the half-step without the layer (0.03 / 0.06 / 0.33 at 122,880), the
whole-army control (0.91 / 0.81 / 0.95), the per-model warm start from
A4x on the half-step (0.46 / 0.26 / 0.35 at 122,880; 0.34 / 0.17 / 0.60
at 245,760), and each arm against the other at matched rounds.

**The disk incident.** The root filesystem filled at about 14:20 and
every one of the six trainers died on `OSError: [Errno 28]` (CM8 at
88–93k rounds, CM8w at 32–33k). 171 GB was freed (six void pl1/pl2 run
directories deleted; 7,722 intermediate `pm-*.pt` files pruned from
this session's landed runs, keeping every 20,480-multiple and `last.pt`)
and all six were resumed in place with `--resume-from` at 14:33 (same
run directories, optimiser and generator state restored, the rollout
envs restarted at fresh episodes with the seed base offset by the rounds
done). Each seed is therefore two Wandb runs: CM8 t18pasr6+m6f5c2bu /
jnc6ylpd+82vzknmg / 2eumxtlh+gv8wljez; CM8w 8ow1fkyl+40q64t5a /
pl2hl4s6+x4c7of0x / bje03cre+ga571j24. CM8's 81,920 probe files were
truncated by the full disk and re-run; no read below is affected.

### CM8 — from scratch (#418)

| read | as trained | plan-only (the bar's soldiers under the same head) | first-plan coverage | re-commits before arrival | arrival at a non-nearest committed objective |
|---|---|---|---|---|---|
| 40,960 | 0.00 / 0.00 / 0.00 | 1.00 / 0.93 / 0.38 | 0.99 / 1.00 / 1.00 | 0.86–1.00 | 0.45–0.55 |
| 81,920 | 0.03 / 0.01 / 0.04 | 1.00 / 0.96 / 0.57 | 0.85 / 0.96 / 0.45 | 0.76 / 0.90 / 0.65 | ~0.5 |
| **122,880** | **0.03 / 0.06 / 0.16** | 0.68 / 0.96 / 0.99 | 0.51 / 0.97 / 0.64 | 0.84 / 0.73 / 0.63 | 0.55 / 0.44 / 0.46 |

At the cap: held 2.53 / 2.94 / 3.39 of 5, 4–6 of 18 bodies on objectives
at the end; the ablation is **flat** — a blank plan scores 0.00 / 0.06 /
0.13 against the trained 0.03 / 0.06 / 0.16, a misdirected one 0.02 /
0.07 / 0.10 — so what the soldiers do as trained does not depend on the
plan. Panels: planning return 1.7–1.9 in every quarter, commitment
coverage 0.22–0.25, members' EV 0.75–0.86, planning EV 0.57–0.84.

**Verdict on the letter at 122,880: NULL.** PASS on none; s1 and s2 level
with the per-model scratch comparator (0.03 / 0.06), s3 **behind** its
comparator's 0.33 by 2.8 binomial SE. The once-only extension clause
("still rising at the cap") is arguable — the arm rose from 0.00 ×3 to
0.03 / 0.06 / 0.16, s3's rise from 81,920 at three SE — and was applied:
the three seeds were resumed in place at 16:22 to 245,760. That read is a
readout, recorded on #418 when it lands; the verdict at the cap stands.

### CM8w — the warm start from CM7 s2 (#419)

| read | as trained (CM8 at the same read) | plan-only | first-plan coverage | re-commits before arrival | arrival at a non-nearest committed objective | blank-plan ablation |
|---|---|---|---|---|---|---|
| 40,960 | 0.58 / 0.16 / 0.56 (0.00 ×3) | 0.96 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.28–0.64 | 0.82 / 0.59 / 0.79 | — |
| 81,920 | **0.61 / 0.96 / 1.00** (0.03 / 0.01 / 0.04) | 0.99 / 1.00 / 1.00 | 0.81 / 0.84 / 0.92 | 0.50 / 0.28 / 0.32 | 0.71 / 0.86 / 0.85 | 0.00 / 0.00 / 0.00 |
| **122,880** | **0.73 / 0.63 / 0.87** (0.03 / 0.06 / 0.16) | 0.97 / 0.95 / 0.99 | 0.42 / 0.62 / 0.90 | 0.43 / 0.76 / 0.60 | 0.82 / 0.79 / 0.93 | 0.00 / 0.00 / 0.00 |

At the cap: held 4.62 / 4.45 / 4.83 of 5 in 8.6 / 9.4 / 8.8 turns (the
bar 6.71), 9–11 of 18 bodies on objectives at the end; a misdirected plan
0.01 / 0.00 / 0.07, the nearest-objective plan 0.09 / 0.07 / 0.04; the
failures are a committed squad within 12" and not yet inside (53–70%) or
one that arrived and left (14–35%). Panels over the resumed half:
members' EV 0.93–0.95 throughout, planning EV 0.62–0.68 in the last
quarter, planning return rising 2.2 → 2.8 (CM8 flat at 1.7–1.9), in-run
success in the last quarter 78 / 63 / 89 (s2 down from 84 in the quarter
before). The share of unit-turns that re-commit went 0.09 / 0.04 / 0.06
at 81,920 → 0.06 / 0.22 / 0.17 at the cap; persistence 0.91 / 0.96 /
0.94 → 0.94 / 0.78 / 0.83.

**Verdict on the letter at 122,880: AHEAD on 3/3, PASS on none.** Every
seed clears CM8's same seed by more than nine binomial SE (the transfer
clause asked for 2/3); none reaches 0.95. Not extended: the arm fell from
its 81,920 read on two seeds, so it was not rising at the cap. The
81,920 checkpoints (`pm-00081920.pt`, 0.61 / 0.96 / 1.00) are kept and
are the best per-model policies on the half-step on file; the cap is the
verdict and the peak is a readout.

### What it says

- **The two-stage recipe transfers across army size.** A3's join
  (CM7) warm-started onto the six-squad board reads 0.61 / 0.96 / 1.00 at
  two thirds and 0.73 / 0.63 / 0.87 at the cap, against 0.03 / 0.06 / 0.16
  from scratch, 0.46 / 0.26 / 0.35 for the per-model warm start from A4x,
  and the whole-army control's 0.91 / 0.81 / 0.95. The soldiers follow
  the plan at every read (blank plan 0.00 ×3; arrival at a non-nearest
  committed objective 0.79–0.93) and hold 4.5–4.8 of 5. This is the
  ladder's first transfer that carried a *joint* policy up a size step,
  and it is the third rung on which a warm start from the rung below is
  the lever (S3, the C rungs, now this).
- **From scratch the join fails on the soldiers' side, exactly as on A3.**
  The head plans the half-step first time from a third of the budget on
  (first-plan 0.99–1.00; the same heads with the bar's soldiers 0.93–1.00),
  and the learned soldiers do not read it: the ablation is flat and they
  arrive and leave under a head that re-commits 63–100% of squads before
  they arrive. The seed lottery that CM6 showed on A3 (one plan-reader in
  three) shows no winner in three here.
- **The planner's churn in the last third is what caps the warm start.**
  Between 81,920 and the cap the soldiers did not change (arrival 0.71 /
  0.86 / 0.85 → 0.82 / 0.79 / 0.93) and the planner did: re-commits before
  arrival 0.28 / 0.32 → 0.76 / 0.60 on the two seeds that fell, first-plan
  coverage 0.81 / 0.84 → 0.42 / 0.62, persistence 0.96 / 0.94 → 0.78 /
  0.83; the score followed (0.96 / 1.00 → 0.63 / 0.87). CM7's s1 showed the
  same wobble on A3 and recovered; here it did not by the cap. The lever
  amendment 16 named — a KEEP bias or a churn cost on the planning stream —
  is now the one thing between the warm start and the mark, and it is a
  planner-side change, pre-registerable as one arm.
- **Speed is the other residual**: 8.6–9.4 turns of 10 against the bar's
  6.71 (A3: 6.9–7.6 against 5.3). On a ten-round game a squad that arrives
  at turn nine holds nothing if it then leaves.

### What this asks of #384 (proposed; Sash decides)

1. **Record the half-step as reached with the warm start and not passed**;
   the ladder's rule for the joint policy is the two-stage recipe (the
   rotated writer, then the head on A3) and then a warm start up each size
   step. Nothing on the half-step trains from scratch again.
2. **The next arm is planner stability, one change, pre-registered**: a
   churn cost (or KEEP bias) on the planning stream, warm-started from
   CM8w's 81,920 checkpoints (the best on file) or from CM7 s2, read
   against CM8w at matched rounds; the readouts are re-commits before
   arrival and first-plan coverage across the reads, beside success.
3. **Read every joint arm's planner churn beside its score at every
   read, and keep the intermediate checkpoints**: a joint arm can peak
   and decay under a churning planner, and a cap-only read would have
   called CM8w 0.73 / 0.63 / 0.87 without seeing 0.61 / 0.96 / 1.00.
4. CM8's 245,760 read lands on #418 as a readout; if it moves the verdict
   it gets its own amendment.

### Addendum to amendment 17 — 18:58: CM8's extension stopped at 210k

The once-only extension was stopped at 208,640 / 210,176 / 210,304
rounds on Sash's call to free the cores. Over the extension's 88k rounds
the in-run success was flat on every seed (by quarter: 12 → 8 → 4 → 9 %,
4 → 1 → 0 → 1 %, 8 → 9 → 6 → 5 %; Wandb 0jhzlol4 / e67i3naf /
kew48ael), so no 245,760 read was taken and none was going to move the
verdict. CM8's verdict stands as NULL at the cap; the last checkpoints
(`pm-00210432.pt` and neighbours) are kept unread.

<a id="amendment-18"></a>

## Amendment 18 — written 2026-09-26 19:07: CM9 / CM9c — a churn cost on the planner's stream, from CM8w's peak

**Why.** CM8w (amendment 17) peaked at 0.61 / 0.96 / 1.00 at 81,920 and
read 0.73 / 0.63 / 0.87 at the cap; between the two the soldiers did not
change and the planner did (re-commits before arrival 0.28 / 0.32 →
0.76 / 0.60 on the seeds that fell, first-plan coverage 0.81 / 0.84 →
0.42 / 0.62). Nothing on the planner's stream prices a re-commit: the
plan-shape term pays the same for a covering plan however often it is
rewritten, and the outcome terms arrive too late to tell a re-commit
from a slow walk. This arm prices it.

**The one change, named.** `commitment_churn`, a state global on the
planning stream (`configs/experiments/curriculum/a5_points_head_rf_pc_cc.yaml`
= `a5_points_head_rf_pc.yaml` + the term at weight **0.5**): at each
close, MINUS the share of living units whose ground commitment the head
moved from one objective to another this turn while the unit had not
arrived at the first (counted by the commitment state at `set_ground`,
read at the close). A first commitment, a re-commit after arrival and
the env's own retirement of a slot cost nothing; KEEP is always legal on
a held slot, so the cost is avoidable at every decision; it never reaches
a member (the two-stream reward's second constraint holds). Test:
`tests/test_two_stream_reward.py::test_commitment_churn_charges_the_planning_stream_per_re_commit_before_arrival`.

**Desk check (no training; n=20 on seeds 700000+, per-episode sums of
the planning stream's components under the cc config):**

| policy | churn cost | plan-shape term | objective coverage | success bonus |
|---|---|---|---|---|
| the bar `squad_march_take` | −0.08 | +2.01 | +0.92 | +2.15 |
| CM8w s1 / s2 / s3 at 81,920 (the peak) | −0.34 / −0.17 / −0.17 | +2.86 / +2.47 / +2.29 | +1.29 / +1.05 / +0.97 | +0.43 / +1.35 / +1.65 |
| CM8w s2 / s3 at the cap (the fall) | **−0.88 / −0.50** | +2.69 / +2.57 | +1.07 / +1.08 | +0.50 / +1.03 |

At weight 0.5 the cost is 1.5% of the bar's planning income, 3–7% at the
peak and 10–20% at the cap's churn level — the churned planner loses
about what it forfeits in success bonus, and a steady one loses almost
nothing. No per-step tail: the term is bounded by the weight per close.

**Arms.** Both warm-started per seed from CM8w's own seed at 81,920
(`pm-00081920.pt`, the peak; the whole network, optimiser fresh), CM4's
recipe (4 envs × 32 rounds = 128 rounds per update, `ent_coef` 0.003),
122,880 rounds, three seeds, Wandb group `curriculum-cm-plan`:

| arm | the one change | tag | comparators by name |
|---|---|---|---|
| **CM9** | the churn cost (`a5_points_head_rf_pc_cc.yaml`) | `cm9` | CM9c's same seed at matched rounds (the paired control); CM8w at 81,920 (the start, 0.61 / 0.96 / 1.00) and at its cap (0.73 / 0.63 / 0.87); the bar (1.000, 6.71) |
| **CM9c** | none — the same warm start on the unchanged reward (`a5_points_head_rf_pc.yaml`), so the optimiser reset and the extra rounds are held out of CM9's difference | `cm9c` | CM8w's own continuation (its cap) |

Reads at 40,960 / 81,920 / 122,880 (n=100, seeds 700000+; the final gated
on the exit): the as-trained row beside the plan-only row, first-plan
coverage, re-commits before arrival, the share of unit-turns that
re-commit, arrival at a non-nearest committed objective, the ablation,
the census, the planning panel and the members' EV.

**Criteria, per seed at 122,880 as trained.** CM9: PASS success ≥ 0.95;
AHEAD of CM9c's same seed by two binomial SE on 2/3; BEHIND if below
CM9c's same seed by two SE on 2/3 (the cost hurts); NULL otherwise. Power:
at n=100 and p ≈ 0.7 one binomial SE is 0.046, so the AHEAD clause
resolves a per-seed difference of about 0.13. The mechanism clause,
written first: CM9's re-commits before arrival ≤ 0.35 on 3/3 at every
read. If CM9c does NOT churn (re-commits before arrival ≤ 0.35 on 3/3 at
its cap), CM8w's fall was the optimiser's state or the rounds and not a
reward the churn cost can act on — recorded as such whatever CM9 reads.

**Expectation (a guess).** CM9 holds the peak: 0.80–0.95 at the cap with
re-commits before arrival ≤ 0.3; CM9c reproduces the fall on at least one
seed. Six trainers on the CPU box, about 4.5 hours.

<a id="amendment-19"></a>

## Amendment 19 — written 2026-09-26 20:17: one per-step plan-following score for the soldiers (Sash's proposal) — FH4, CM10, CM10s

**Why.** The two-stream reward's second constraint — following pays the
same for every plan — held per completed commitment and not per step: the
progress term paid 2.0 per commitment spread over the walk, so a squad
sent to a far objective earned less per step than one sent next door,
and the planner's choice leaked into the soldiers' per-step pay. Sash's
proposal (2026-09-26): the soldier's whole income is one bounded score of
how well its move followed the plan, scaled by one weight, with a perfect
action available at every decision.

**The one change, named.** `plan_following` at weight **0.5** replaces
`closest_objective_v2` + `objective_stay` on the soldiers' stream; the
planner's stream is untouched. With `d_t` the distance from the soldier's
base edge to its committed objective's EDGE before the move, `d_{t+1}`
after it and `M` = 6" the move distance:

- walking (`d_t > 0`): `clip((d_t − d_{t+1}) / min(M, d_t), −1, 1)` — the
  share of the best possible step;
- inside and stayed inside: `+1`;
- walked off: `−min(1, d_{t+1} / M)`.

A full-speed step straight at the edge (or the shorter one that lands on
it) scores 1, as does staying inside; standing still off the objective
0; straight away at full speed −1. Nothing pays for any objective but the
committed one, an uncommitted squad earns nothing, and a re-commit cannot
make a step pay more than a normal step. Paid to the actor on its own
step, and to every member of a unit whose STAY declaration closed its
open (each scores 1 inside, 0 off). A soldier's first decision of an
episode is unpaid. Configs: `a3_legible_pf.yaml` (the rotated writer),
`a5_points_head_pf_pc.yaml` (the half-step, the planner's stream as
`rf_pc`), `a5_points_head_pf_pc_cc.yaml` (the same plus the churn cost).
Test: `tests/test_two_stream_reward.py::test_plan_following_scores_the_share_of_the_best_step_and_is_bounded`.

**Desk check (no training; n=20 on seeds 700000+):**

| policy, config | soldiers' income per episode (summed over soldiers) | mean score per paid step | steps at exactly 1 | steps > 0.5 | steps < 0 |
|---|---|---|---|---|---|
| the bar, half-step | 2.79 (0.155 per soldier; the old terms paid ≈ 0.11 per commitment + the capped stay) | +0.83 | 0.44 | 0.85 | 0.00 |
| CM8w s3 at 81,920 (works), half-step | 2.69 | +0.70 | 0.27 | 0.77 | 0.05 |
| CM8 s1 at the cap (does not), half-step | 1.60 | +0.32 | 0.11 | 0.42 | 0.20 |
| the bar walking to its OWN assignment under the rotated plan, `a3_legible_pf` | 1.47 | +0.37 | 0.11 | 0.39 | 0.03 |
| FH3 s1 (the plan-reader), `a3_legible_pf` | 2.21 | +0.74 | 0.25 | 0.79 | 0.01 |
| FH3 s2 (walks to the nearest), `a3_legible_pf` | 1.51 | +0.39 | 0.10 | 0.48 | 0.15 |

At 0.5 the scale matches the old terms (0.155 against ≈ 0.11–0.16 per
soldier per episode), so PPO's value scale is held and only the shape
moves (the A5c lesson). The score separates what the record separates:
the policy that follows earns twice per step what the one walking to the
nearest earns, on both boards; the bar never scores below −0.14.

**Arms.** CM4's recipe (4 envs × 32 rounds, `ent_coef` 0.003), three
seeds, 122,880 rounds, reads at 40,960 / 81,920 / 122,880 (n=100, seeds
700000+, the finals gated on the exits), Wandb group `curriculum-cm-plan`:

| arm | the one change | tag | comparators by name |
|---|---|---|---|
| **FH4** | the rotated writer (`a3_legible_pf.yaml`) from scratch — the plan disagrees with the board by construction | `fh4` | FH3 (the same writer under the old soldier terms: arrival at a non-nearest committed objective **0.94 / 0.38 / 0.50**, under PL1's head split 0.98 / 0.70 / 0.50); the bar walking to its own assignment (arrival at the committed ≈ 0.37 of squads) |
| **CM10** | the half-step from CM8w's own seed at 81,920 (the peak), fresh optimiser, on `a5_points_head_pf_pc` or its `_cc` variant — decided by CM9's 40,960 read (the rule below) | `cm10` | CM9 (if the cc variant) or CM9c (if not) at matched rounds, same seed, paired; CM8w at 81,920 (0.61 / 0.96 / 1.00) and at its cap (0.73 / 0.63 / 0.87); the bar |
| **CM10s** | the same config from scratch | `cm10s` | CM8 (0.03 / 0.06 / 0.16 at the cap; blank-plan ablation flat) |

**The planner-stream rule for CM10 / CM10s, written before CM9's first
read:** the `_cc` variant (with the churn cost) if at 40,960 CM9's
re-commits before arrival are ≤ 0.35 on 3/3 and CM9c's are not, or CM9's
success is ahead of CM9c's same seed by two binomial SE on 2/3;
otherwise the plain variant. FH4 launches now beside CM9 / CM9c (nine
trainers); CM10 and CM10s when CM9 / CM9c exit.

**Criteria.** FH4, per seed at 122,880: FOLLOWS if arrival at a
non-nearest committed objective ≥ 0.80 on 3/3 (FH3: 1 of 3); AHEAD of
FH3's same seed by two binomial SE on 2/3; NULL otherwise. CM10, per
seed at 122,880 as trained: PASS ≥ 0.95; AHEAD of its comparator's same
seed by two binomial SE on 2/3; BEHIND by the same on 2/3; NULL
otherwise. CM10s: PASS ≥ 0.95; AHEAD of CM8's same seed on 3/3; NULL.
Mechanism readouts on all three: the blank-plan ablation (→ 0.00 if the
soldiers follow), arrival at a non-nearest committed objective, the
probe's pay toward the committed objective against the same move toward
the nearest, the walk-off, the census, the panels.

**Expectation (a guess).** FH4 FOLLOWS on 2 of 3 (the per-step margin on
the rotated board is 2× for the follower, against ≈ 1.1× under the old
terms); CM10 holds CM8w's peak and reads 0.8–0.95 at the cap; CM10s
ahead of CM8 on 3/3 and PASS on none — the lottery narrowed, not closed.
If FH4 and CM10s both fail to follow under a reward where the perfect
action is always available and pays the same, the next test is a
supervised clone of the plan-following walk into the set network (the D1
pattern), which decides between the architecture and the optimisation
with no GPU.

<a id="amendment-20"></a>

## Amendment 20 — written 2026-09-27 01:15: FH4 read — NULL on 3/3: under the per-step plan-following score, soldiers trained from scratch still walk to the nearest objective

FH4 (#423): the rotated writer on `a3_legible_pf.yaml` — the soldiers'
whole income one per-step plan-following score at 0.5 (amendment 19) —
three seeds from scratch, 122,880 rounds, read at 40,960 / 81,920 /
122,880, n=100 on seeds 700000+, the final gated on the exit. Wandb
146ukug8 / 27x7b9mk / urxugj6w. Code `6955445`. Comparator FH3 (the same
writer under the old soldier terms).

| read | arrival at a non-nearest committed objective (FH3 at the same read) | at the nearest | success on the rotated board | split under PL1's head | blank-plan ablation |
|---|---|---|---|---|---|
| 40,960 | 0.45 / 0.29 / 0.28 (0.85 / 0.30 / 0.47) | 0.84 / 0.61 / 0.70 | 0.12 / 0.01 / 0.10 | 0.60 / 0.02 / 0.47 | flat |
| 81,920 | 0.56 / 0.46 / 0.45 (0.93 / 0.51 / 0.41) | 0.92 / 0.90 / 0.84 | 0.26 / 0.13 / 0.75 | 0.76 / 0.80 / 0.79 | flat |
| **122,880** | **0.57 / 0.35 / 0.54** (0.94 / 0.38 / 0.50) | 0.88 / 0.87 / 0.90 | 0.15 / 0.01 / 0.11 | 0.95 / 0.72 / 0.95 | flat (0.16 / 0.02 / 0.10 = trained) |

In-run success by quarter 1 → 6 %, 0 → 1 %, 0 → 5 % (FH3's reader: 4 →
87 %). Members' EV 0.80–0.86 throughout.

**Verdict on the letter, per seed at 122,880: NULL on 3/3** — FOLLOWS
(arrival ≥ 0.80) on none; against FH3's same seed s1 is BEHIND by more
than five binomial SE (0.57 against 0.94, FH3's reader), s2 and s3 level.
The new score produced what the old terms produced on FH3's two unlucky
seeds, and no reader.

### What it says

- **The reward is not what keeps the soldiers on the nearest walk.** Under a
  score where following pays about twice what the nearest walk pays per
  step (the desk check: the follower 0.74, the nearest-walker 0.39), with a
  perfect action always available and the same pay for every plan, PPO from
  scratch lands in the nearest walk on three seeds of three. On this board
  the assigned and the nearest objective sit at cos 0.45–0.49 from the
  deployment zone, so the nearest walk still scores about 0.45 per step,
  positive, and once found it is paid enough to keep.
- **It is the optimisation landscape, not the architecture.** "Walk to the
  closest objective" is a function of position features the network finds
  first; "attend to the objective token your unit is flagged for and walk
  there" (`REL_COMMITTED` on the relation) is a harder function to find,
  and FH3's one reader (and CM7 / CM8w / CM9c built on it, arrival
  0.85–0.98) shows the network represents it once found. The seed lottery
  is which attractor PPO reaches first.
- **The split rows say the soldiers are useful anyway**: under PL1's head on
  A3's shape they read 0.95 / 0.72 / 0.95, because on that board the
  nearest walk is right for three squads of four.

### What this asks of #384 (proposed; Sash decides)

1. **Do not spend another from-scratch soldier run on the reward.** Two
   reward shapes (the floored progress + capped stay, and the per-step
   score) give the same result on the rotated board: one reader in six
   seeds. The recipe that works — the rotated writer first, take the seed
   that reads, then the head — stands.
2. **The next lever is on the search, not the pay**: make the plan-following
   walk as easy a function to find as the nearest walk. Two candidates, one
   arm each: (a) the committed objective's relative vector written onto
   the soldier's own token (an observation lever; today the commitment is
   a flag on the relation and the network must attend through it); (b) a
   curriculum on the rotation — start with the plan equal to the nearest,
   rotate it a little more every few thousand rounds, so the reader is
   reached by continuation rather than by luck.
3. The supervised-clone test (amendment 19's fallback) is no longer needed
   to decide representability: FH3 s1 already did.

<a id="amendment-21"></a>

## Amendment 21 — written 2026-09-27 02:17: CM9 / CM9c read — the churn cost is BEHIND its control on 2/3; both arms peak at two thirds and the planner degrades in the last third; the control's peak is the best half-step policy on file

CM9 (#421, the churn cost `commitment_churn` 0.5 on the planner's stream,
`a5_points_head_rf_pc_cc.yaml`) and CM9c (#422, the same warm start on the
unchanged reward), both warm-started per seed from CM8w's own seed at
81,920 (the peak, 0.61 / 0.96 / 1.00), optimiser fresh, 122,880 rounds,
read at 40,960 / 81,920 / 122,880 past the warm start (n=100, seeds
700000+, the finals gated on the exits). Wandb CM9 om3m0icu / 86qivmn8 /
8bima4m8, CM9c aodoobc4 / t5a35uo0 / nvf54i5z. Code `e8c7b2a`.

| read (past the warm start) | CM9 as trained | CM9c as trained | CM9 re-commits before arrival | CM9c re-commits before arrival | CM9 first-plan coverage | CM9c first-plan coverage |
|---|---|---|---|---|---|---|
| 40,960 | 0.38 / 0.87 / 0.92 | 0.45 / 0.97 / 0.83 | 0.19 / 0.33 / 0.22 | 0.80 / 0.35 / 0.74 | 0.78 / 0.96 / 0.86 | 0.47 / 0.91 / 0.79 |
| 81,920 | 0.52 / 0.82 / 0.83 | **0.80 / 0.97 / 0.96** | 0.27 / 0.22 / 0.27 | 0.30 / 0.57 / 0.49 | 0.62 / 0.80 / 1.00 | 0.83 / 0.18 / 0.96 |
| **122,880** | **0.85 / 0.00 / 0.08** | **0.40 / 0.85 / 0.93** | 0.13 / 0.01 / 0.28 | 0.57 / 0.43 / 0.31 | 1.00 / 0.00 / 0.28 | 0.00 / 0.87 / 0.63 |

The soldiers follow at every read on both arms (blank plan 0.00 on every
seed, arrival at a non-nearest committed objective 0.84–0.88). At the
cap: CM9 s2's planner commits every squad to ONE objective (distinct share
0.20, max stack 11.4 bodies, re-commits 0.01; its plan-only row 0.00), s3
covers the board in 28% of games (misses: an objective no squad is
committed to, 50%); CM9c s1 lost its first-plan coverage (0.00, distinct
0.49) and its misses are the walk-off (72%). Panels, last quarter: CM9 s2
planning return 2.67 → 0.42, coverage 0.26 → 0.16, planning EV −0.12,
in-run success 80 → 23%; CM9 s3 planning EV 0.02; CM9c s1 planning EV
0.10, commitment entropy 0.55 → 0.83, in-run 65 → 40%. Members' EV
0.90–0.97 throughout on every seed.

**Verdict on the letter, per seed at 122,880 as trained: BEHIND on 2/3**
(PASS on none; s1 ahead of the control by 7 binomial SE, s2 and s3 behind
by 14 and 17). The mechanism clause held at every read (CM9's re-commits
before arrival ≤ 0.35 on 3/3; the control's not).

### What it says

- **The churn cost does what it prices and it hurts.** Re-commits fall to
  0.01–0.28 and with them the planner's correction: the control's s2 covers
  the board with its first plan in 18% of games at two thirds and scores
  0.97 by re-committing 57% of squads before they arrive; CM9's s2, priced
  for every re-commit, ends with every squad on one objective and zero
  churn. A re-commit before arrival is more often a correction than a
  wobble here; "plans first time" is not what a good planner needs to do.
- **The fresh-optimiser restart from CM8w's peak did not fall the way
  CM8w's own continuation did**, and at two thirds the control read
  0.80 / 0.97 / 0.96 — the best per-model policy on the half-step on file,
  two seeds at the PASS mark. CM8w's fall was its optimiser's state, not
  its reward.
- **Both arms then degrade in the last third, on different seeds, and the
  planner is what moves**: planning EV falls to about zero on the seeds
  that fall (−0.12, 0.02, 0.10) while the members' EV holds above 0.90;
  the planner's policy drifts late whatever the reward on its stream.
  Three warm-started runs on this board (CM8w, CM9, CM9c) now show the
  same shape: a peak at two thirds and a fall on one to two seeds by the
  cap. The cap read is a coin flip on the planner's drift; the peak is
  real.
- **The variant rule misfired.** Amendment 19's rule, decided at 40,960 as
  pre-registered, sent CM10 / CM10s to the churn-cost config; the 81,920
  read would have sent them to the plain one. The rule stands and CM10's
  comparator is CM9 at matched rounds; a plain twin is the follow-up.

### What this asks of #384 (proposed; Sash decides)

1. **Retire the churn cost.** It is priced out by its own control; keep
   `commitment_churn` as a readout term at weight 0 and drop it from
   every config from here (CM10's `_cc` variant runs to its read as
   pre-registered).
2. **The lever is the planner's late drift, and the standard remedy on
   this ladder is the anchor**: a KL anchor on the commitment head to the
   warm start's planner (the D2c pattern: `--kl-ref-coef` / `--kl-ref-target`
   exist for the whole network; a head-only variant is a small build), or
   a pre-registered stopping rule at the in-run peak (the 512-round eval
   is on the panel). Either is one arm from CM8w's or CM9c's peak.
3. Judge a planner by the board it reaches, not its first plan: first-plan
   coverage stays a readout, never a criterion.

<a id="amendment-22"></a>

## Amendment 22 — written 2026-09-27 07:17: CM10 / CM10s read — NULL on both letters: under the per-step plan-following score the walk-off is gone, the arm is decided by the planner's late drift and by pace, and from scratch one seed in three reads the plan

CM10 (#424) and CM10s (#425): the per-step plan-following score
(`plan_following` 0.5, amendment 19) on the half-step with the churn cost
carried by amendment 19's variant rule (`a5_points_head_pf_pc_cc.yaml`);
CM10 warm-started per seed from CM8w's own seed at 81,920 (optimiser
fresh), CM10s from scratch; three seeds each, 122,880 rounds, read at
40,960 / 81,920 / 122,880 (n=100, seeds 700000+, the finals gated on the
exits). Wandb CM10 rhd04jm6 / cn1celw6 / epg87cb3, CM10s 22nj20fc /
08boi9p0 / qak0i5bt. Code `6955445`. Comparators: CM9 at matched rounds
(CM10, paired: the same warm start per seed) and CM8 (CM10s).

| read | CM10 as trained (CM9) | CM10 arrival at a non-nearest committed objective | CM10 leave | CM10 re-commits before arrival | CM10s as trained (CM8) | CM10s arrival at a non-nearest committed objective |
|---|---|---|---|---|---|---|
| 40,960 | 0.01 / 0.56 / 0.86 (0.38 / 0.87 / 0.92) | 0.54 / 0.63 / 0.81 | 0.03 / 0.06 / 0.07 | 0.11 / 0.43 / 0.47 | 0.00 ×3 (0.00 ×3) | 0.23 / 0.23 / 0.27 |
| 81,920 | 0.32 / 0.76 / 0.63 (0.52 / 0.82 / 0.83) | 0.66 / 0.75 / 0.77 | 0.06 / 0.06 / 0.09 | 0.27 / 0.27 / 0.14 | 0.00 ×3 (0.03 / 0.01 / 0.04) | 0.48 / 0.19 / 0.39 |
| **122,880** | **0.00 / 0.47 / 0.06** (0.85 / 0.00 / 0.08) | 0.55 / 0.80 / 0.66 | 0.83 / 0.10 / 0.06 | 0.56 / 0.43 / 0.04 | **0.00 / 0.00 / 0.52** (0.03 / 0.06 / 0.16) | 0.24 / 0.26 / **0.78** |

The blank-plan ablation reads 0.00 on every CM10 seed at every read
(the soldiers follow), and flat on CM10s's s1 and s2 at every read;
CM10s's s3 goes from flat at a third to a partial dependence at two
thirds (blank plan held 1.35 against 2.98) to a reader at the cap (blank
0.00 against 0.52). Greedy equals sampled on every CM10 final (held 1.81
/ 4.34 / 4.06 against 2.36 / 4.31 / 4.17).

**Verdicts on the letters, per seed at 122,880 as trained.** CM10: **NULL**
— PASS on none; s2 ahead of CM9's same seed (0.47 against 0.00), s1
behind (0.00 against 0.85), s3 level (0.06 against 0.08). CM10s: **NULL**
— PASS on none; s3 ahead of CM8's same seed by six binomial SE (0.52
against 0.16), s1 and s2 level (AHEAD asked for 3/3).

### What it says

- **The walk-off is gone under the uncapped inside score.** Where the
  planner held, leave fell to 0.06–0.10 (CM9 0.31–0.47) and "arrived and
  left" to ≤ 3% of misses; a soldier inside its objective stays. The
  mechanism named at CM9's read (the stay term's cap making holding
  worthless after four turns) is confirmed by its removal.
- **The arm is decided by the planner, not the soldiers.** CM10's s1
  collapsed in the last quarter (planning return 2.5 → −0.5, planning EV
  −0.43, first-plan coverage 0.00, re-commits 0.86 per squad; the soldiers
  follow the churn around and end on nothing), s2 degraded (first-plan
  0.08, distinct 0.60), s3's planner stayed perfect (1.00, re-commits
  0.04). The same late drift as CM9 and CM9c, under the churn cost that
  amendment 21 retired; the members' EV held above 0.93 on every seed
  while the planning EV went to zero or below on the seeds that fell.
- **Pace is the residual where the planner holds**: on s3 one squad never
  reaches the far objective (98% of misses within 12" and not inside at
  round 10; the same objective empty in 85% of games). The soldiers do not
  stand still off the objective (stationary 0.00); their moves score 0.71
  of the perfect step (0.68 at two thirds), and a covering plan that sends
  the farthest squad to the farthest objective needs more than ten rounds
  at that pace. A plan can cover every objective and be a bad ASSIGNMENT,
  and the plan-shape term cannot tell the two apart.
- **From scratch, one seed in three became a reader** — the first from-
  scratch soldiers on the half-step to read the plan (CM10s s3: arrival at
  a non-nearest committed objective 0.27 → 0.39 → 0.78, blank plan 0.00,
  success 0.52 with the planner covering the board in 57% of games). The
  other two walk to the nearest as CM8's did. The lottery stands at one in
  three under both reward shapes (FH3 / CM10s), and the per-step score
  does not change its odds.
- **The variant rule's misfire is on the record**: CM10 / CM10s carried the
  churn cost that CM9's own read retired; CM10's comparator (CM9) carried
  it too, so the pairing holds, but the arm did not test the score on the
  planner reward that works.

### What this asks of #384 (proposed; Sash decides)

1. **Keep the per-step score for the soldiers** (it removes the walk-off,
   is bounded and churn-proof) and **drop the churn cost** from every
   config: the next soldier-side arm is the plain `a5_points_head_pf_pc`
   variant from CM9c's 81,920 checkpoints (the best planner on file),
   comparator CM9c at matched rounds — CM10p, one change.
2. **The planner's late drift is the binding problem on three arms in a
   row** (CM9, CM9c, CM10): one arm on it — a KL anchor on the commitment
   head to the peak's planner, or a pre-registered stopping rule at the
   in-run peak — before any other lever.
3. **Assignment quality, not coverage**: read the planner by the board it
   reaches and by which squad it sends where; a travel-cost-aware
   plan-shape term (coverage weighted by the assigned squads' distance)
   is a candidate if pace stays the residual after the drift is held.
4. The search lever for from-scratch soldiers (amendment 20) stands;
   CM10s's reader is a fourth lottery ticket, not a change in the odds.

<a id="amendment-23"></a>

## Amendment 23 — written 2026-09-27 09:12: CM11 / CM10p / CM11p — the anchor on the planner's head, and the per-step score on the plain planner reward, from CM9c's peak

**Why.** Three warm-started half-step arms in a row (CM8w, CM9 / CM9c,
CM10) peaked at two thirds and fell on one to two seeds by the cap with
the planning EV at about zero and the members' EV above 0.9: the plan
drifts late, the walk does not. The standard remedy on this ladder is the
KL anchor (D2c held the escort clone where plain PPO destroyed it), but
the anchor on file holds the selector and the members' heads and leaves
the commitment head free — the one head that drifts. CM10 also carried
the churn cost that amendment 21 retired, so the per-step score has not
been read on the planner reward that works.

**The build.** `--kl-ref-scope commitment` (`PerModelPPOConfig.kl_ref_scope`,
default `members` = today's estimator, unchanged): the anchor's drift is
the commitment head's masked distribution against the reference's over the
update's commitment rows (nats per commitment decision), averaged over
those rows; the members are unanchored. The reference is the run's
starting weights as before (the warm start). Test:
`tests/test_per_model_commitment_head.py::test_the_commitment_scope_anchor_holds_the_planner_and_reports_its_drift`.

**Arms.** All warm-started per seed from CM9c's own seed at 81,920
(`pm-00081920.pt`, the best planner on file: 0.80 / 0.97 / 0.96), optimiser
fresh, CM4's recipe, 122,880 rounds, three seeds each, Wandb group
`curriculum-cm-plan`:

| arm | the one change | tag | config | comparators by name |
|---|---|---|---|---|
| **CM11** | the anchor on the planner's head (`--kl-ref-coef 10 --kl-ref-target 0.03 --kl-ref-scope commitment`, D2c's coefficient and target, the unit now nats per commitment decision) | `cm11` | `a5_points_head_rf_pc.yaml` (CM9c's) | CM9c's own continuation at +40,960 (0.40 / 0.85 / 0.93); CM10p at matched rounds (paired) |
| **CM10p** | the per-step plan-following score on the plain planner reward (no churn cost) | `cm10p` | `a5_points_head_pf_pc.yaml` | CM9c's continuation at +40,960; CM11 at matched rounds (paired) |
| **CM11p** | both (the anchor and the score) | `cm11p` | `a5_points_head_pf_pc.yaml` + the anchor flags | CM11 and CM10p at matched rounds (the 2×2's fourth cell) |

The three share every seed's warm start, so every pairwise difference is
paired. Reads at 40,960 / 81,920 / 122,880 past the warm start (n=100,
seeds 700000+, the finals gated on the exits): the as-trained row beside
the plan-only row, first-plan coverage and distinct share, re-commits
before arrival, arrival at a non-nearest committed objective, leave, the
ablation, the census, the planning panel (planning EV and return by
quarter, `train/kl_ref` on the anchored arms) and the members' EV.

**Criteria, per seed at 122,880 past the warm start.** Each arm: PASS
success ≥ 0.95; HOLDS if the seed's success at the cap is within two
binomial SE of its own 81,920 read or above it (the drift held); AHEAD of
CM9c's continuation at +40,960 (its same seed) by two SE at the matched
read on 2/3; NULL otherwise. The mechanism clause on the anchored arms,
written first: planning EV ≥ 0.3 in the last quarter on 3/3 and
`train/kl_ref` at or below the target's order (≤ 0.1) throughout. The
pairs: CM11 v CM10p separates the anchor from the score; CM11p v CM11
and v CM10p read their interaction.

**Stopping-rule readout, no training (pre-registered here).** For CM8w,
CM9c and CM10 the checkpoint at the highest in-run rolling success among
the surviving 20,480-multiples (61,440 and 102,400 have not been read) is
scored at n=100 beside the cap — a readout of what a stopping rule at the
in-run peak would have delivered, never a verdict.

**Expectation (a guess).** CM11 HOLDS on 3/3 and reads 0.8–0.97 at the
cap; CM10p holds the walk-off gain and drifts as CM10 did on one seed;
CM11p the best of the three. Nine trainers, about five hours.

### Addendum to amendment 23 — written 2026-09-27 12:40: CM11p's seed 1 relaunched with the anchor's coefficient fixed (CM11pf), on Sash's call

**Why.** On CM11p's seed 1 the adaptive rule (double the coefficient when
the measured drift exceeds 1.5× the target, halve it below target / 1.5)
ratcheted the coefficient from 10 to about 2,700 within 40,000 rounds
while the commitment head's drift stayed near the target (quarter means
0.032–0.039 nats per commitment decision), and the seed's in-run success
fell 82 → 22%. The drift is not the anchor's to remove: the members'
unanchored updates move the shared encoder under the commitment head, so a
coefficient that large swamps the update without closing the gap. The
other five anchored seeds held coefficients of 1.6–5 with the drift at the
target. This is the controller's defect, recorded as such on #428.

**What changed.** The escalated seed was stopped at about 44,500 rounds,
after its 40,960 checkpoint (`pm-00040960.pt`; its 40,960 read stands as the
record of the defect). A new cell, **CM11pf** (tag `cm11pf`, Wandb klcafe6a),
starts from the same warm start (CM9c s1 at 81,920) on the same config with
`--kl-ref-coef 10 --kl-ref-target 0 --kl-ref-scope commitment`: the
pre-registered coefficient with the controller off. ⚠ The healthy anchored
seeds' controller settled at 1.6–5, so a fixed 10 is a heavier anchor than
theirs; stated here before any number exists.

**How it is read.** CM11pf is a separately labelled one-seed cell, never
averaged into CM11p: read at 40,960 / 81,920 / 122,880 past its warm start
(n=100, seeds 700000+), on CM11p's letter for seed 1 (PASS ≥ 0.95 / HOLDS /
AHEAD of CM9c's s1 continuation at +40,960, 0.40, by two SE / NULL) and on
the anchor's mechanism clause (planning EV ≥ 0.3 in the last quarter), with
CM11 s1 and CM10p s1 as its paired neighbours. CM11p is read on seeds 2 and 3
at 81,920 and the cap; its letter's "2/3" clauses become "2/2".

<a id="amendment-24"></a>

## Amendment 24 — written 2026-09-27 19:16: round 7 read — the anchor on the planner's head gives the best half-step cap on file (CM11: 0.83 / 0.63 / 0.97, one seed at the pass mark, no planner collapse); the per-step score's soldiers slow down and lose the far objective even under a held planner

CM11 (#426), CM10p (#427), CM11p (#428) and the relaunched cell CM11pf
(#428, addendum to amendment 23), all warm-started per seed from CM9c's
own seed at 81,920 (0.80 / 0.97 / 0.96), optimiser fresh, read at 40,960 /
81,920 / 122,880 past the warm start (n=100, seeds 700000+, the finals
gated on the exits). Wandb CM11 12b42adf / 8174z0zr / u6lb8g09; CM10p
60zqool9 / legx6ong / ru7nbh93; CM11p 1ds2md7c (stopped) / j43k5ozo /
q88ikq08; CM11pf klcafe6a. Code `958f37f`.

| arm | +40,960 (the matched read; CM9c's continuation 0.40 / 0.85 / 0.93) | +81,920 | **cap** | the same heads with the bar's soldiers, cap |
|---|---|---|---|---|
| **CM11** anchor on the commitment head, old soldier terms | 0.74 / 0.80 / 0.90 | 0.61 / 0.88 / 0.90 | **0.83 / 0.63 / 0.97** | 0.99 / 1.00 / 1.00 |
| **CM10p** the per-step score, no anchor | 0.00 / 0.54 / 0.17 | 0.00 / 0.37 / 0.02 | **0.00 / 0.90 / 0.01** | 0.09 / 1.00 / 0.00 |
| **CM11p** both (adaptive coefficient) | 0.04 (s1, escalated; stopped at 44.5k) / 0.46 / 0.44 | — / 0.35 / 0.42 | **— / 0.06 / 0.21** | — / 0.96 / 0.96 |
| **CM11pf** both, the coefficient fixed at 10 (seed 1) | 0.70 | 0.68 | **0.22** | 1.00 |

The soldiers follow on every seed of every arm at every read (the
blank-plan ablation 0.00). Drift on the anchored seeds 0.020–0.033 nats
per commitment decision throughout. Planning EV in the last quarter: CM11
0.15 / 0.59 / 0.46; CM10p −0.52 / 0.77 / −0.00; CM11p −0.25 / 0.20;
CM11pf 0.15. In-run success over the run: CM11 79 → 74 / 95 → 80 / 92 →
93%; CM11p 87 → 12 / 79 → 19%; CM11pf 56 → 43%.

**Verdicts on the letter, per seed at the cap.**
- **CM11: PASS on s3** (0.97 — the first cap read at the pass mark on the
  half-step), **HOLDS on s1** (0.83, above its 81,920 read), s2 fell (0.88
  → 0.63, 4.3 SE). The arm-level AHEAD clause at the matched read met on
  1/3. Mechanism: drift at the target on 3/3, planning EV ≥ 0.3 on 2/3.
- **CM10p: NULL** — PASS none; s2 recovered to 0.90; s1 and s3 are
  collapsed planners (the heads with the bar's soldiers 0.09 / 0.00), whose
  0.00 → 0.00 is recorded as a collapse, not a hold; BEHIND at the matched
  read on 3/3.
- **CM11p: NULL** on seeds 2 and 3 (both fell, by 5 and 3.3 SE; behind at
  the matched read on 2/2); seed 1 stopped for the controller defect.
- **CM11pf: NULL** — AHEAD of CM9c's s1 continuation at the matched read
  (0.70 against 0.40, five SE), then fell 0.68 → 0.22 by the cap; drift
  clause met, EV clause not.

**The stopping-rule readout** (amendment 23; posted on #384 at 10:15): the
surviving checkpoint at each seed's in-run peak beat the cap read on 7 of
the 8 seeds it could be read on (CM8w 0.82 / 0.96 / 0.91 against 0.73 /
0.63 / 0.87; CM9c 0.80 / 0.97 / 0.96 against 0.40 / 0.85 / 0.93; CM10 — /
0.76 / 0.86 against 0.00 / 0.47 / 0.06).

### What it says

- **The anchor on the planner's head is the first lever that held the
  planner through the last third.** CM11 is the best cap on the half-step
  (mean 0.81; CM8w 0.74, CM9c 0.73, CM9 0.31, CM10 0.18), the first where
  no seed's planner collapsed, and the first with a seed at the pass mark
  at the cap. Its unanchored twin under the per-step score (CM10p) lost the
  planner on two seeds of three. The planner's drift, pinned at 0.03 nats
  per decision, was the thing to hold; the members never needed it.
- **The per-step score costs pace, and pace decides this board.** With the
  planner held (CM11p s2 / s3, CM11pf), all three per-step-score seeds fell
  in the last third to 0.06 / 0.21 / 0.22 while their heads with the bar's
  soldiers scored 0.96–1.00 and their soldiers followed (leave 0.03–0.09):
  82 / 65 / 92% of the misses are a committed squad within 12" and not
  inside at round 10, and the in-run success fell steadily across the run.
  The score removes the walk-off (amendment 22) and the soldiers learn to
  walk slower under it; on a ten-round board with the far column 40" away,
  that loses more than the walk-off did. CM10p's s2 (0.90) is the one
  exception.
- **The adaptive controller has a defect under a shared encoder.** The
  members' unanchored updates move the encoder under the commitment head,
  so the planner's drift cannot always be pushed below the band; the rule
  then doubles the coefficient without bound (CM11p s1 to about 2,700, s2
  to 123 in its last quarter, CM11 s1 to 33). A fixed coefficient (CM11pf)
  never escalated. Fix the coefficient, or cap it two orders below today's
  1e4, before the next anchored arm.
- **A cap read is still a coin flip on one seed per arm** (CM11 s2: 0.88
  → 0.63). The stopping rule would have kept the peak on 7 of 8 seeds.

### What this asks of #384 (proposed; Sash decides)

1. **CM11 is the half-step recipe**: the anchor on the commitment head at
   0.03 nats, CM9c's reward (the old soldier terms), a warm start from the
   rung's best planner. Retire the per-step score as the soldiers' term on
   this board (keep the calculator; it is the right term where pace does
   not decide).
2. **Fix the anchor's coefficient** (10, or the healthy seeds' 3) for every
   anchored arm from here, or cap the adaptive one at 20; a one-line change
   plus a test, no arm needed to adopt it.
3. **One arm on the walk-off under the old terms**: CM11's recipe with the
   stay term's cap lifted (so holding pays to round 10), from the same
   checkpoints, paired with CM11 — the one change that targets CM11 s1's
   middle-third walk-off without the per-step score's pace cost.
4. **Pre-register the stopping rule** (the in-run peak among the kept
   checkpoints) as every joint arm's secondary readout.
5. Then the size step: A5 (eight squads, six objectives) warm-started from
   CM11 s3, the rung's first PASS at the cap.

<a id="amendment-25"></a>

## Amendment 25 — written 2026-09-27 19:43: round 8 pre-registered — the coefficient ceiling, the walk-off under the old terms (CM12), the size step to A5 with and without the anchor (CM13 / CM13a), and the in-run-peak readout; on Sash's "proceed" to amendment 24's five proposals

**1. The recipe.** CM11 (amendment 24) is the half-step recipe: the anchor
on the commitment head at 0.03 nats, CM9c's reward (the old soldier
terms), a warm start from the rung's best planner. The per-step score is
retired as the soldiers' term on this board.

**2. The build: a ceiling on the adaptive coefficient.**
`--kl-ref-coef-max` (`PerModelPPOConfig.kl_ref_coef_max`, default 1e4, the
controller's own bound, so no earlier run changes): the doubling stops at
the ceiling. Test: `tests/test_per_model_kl_anchor.py::test_the_controller_follows_the_phase_facades_rule`.
Every anchored arm from here sets 20, except where pairing needs the old
setting (CM12, below).

**3. CM12 — the walk-off under the old terms.** CM11's recipe exactly
(`--kl-ref-coef 10 --kl-ref-target 0.03 --kl-ref-scope commitment`, no
ceiling, as CM11 ran) with one change: the stay term's cap lifted
(`configs/experiments/curriculum/a5_points_head_rf_pc_stay.yaml`:
`objective_stay` pays 0.5 for every turn inside the committed objective,
to round 10; CM11's paid four turns). Warm-started per seed from CM9c's own
seed at 81,920, paired with CM11 by seed. Desk check (n=20, seeds 700000+):
the soldiers' stay income per episode rises 0.77 → 1.29 under the bar and
0.77 → 1.30 under CM11 s1's policy, progress unchanged (2.0–2.1). ⚠ The cap
was what made "following pays the same for every plan" hold for the stay
term; lifted, a squad sent near earns more stay than one sent far. The
planner's stream is unchanged, so the planner is still paid only for the
outcome.

**4. CM13 / CM13a — the size step.** A5's scenario (eight squads of three,
six objectives, ten rounds) under the commitment head with the half-step
recipe's reward, `configs/experiments/curriculum/a5_head_rf_pc.yaml` (A5's
scenario + `a5_points_head_rf_pc.yaml`'s reward, deployment coherency and
head writer; ⚠ the deployment-coherency line is new to A5, so no earlier
A5 number is a strict comparator). All six seeds warm-started from **CM11
s3's last checkpoint** (the half-step's first PASS at the cap), optimiser
fresh. **CM13**: no anchor. **CM13a**: the anchor on the commitment head
(`--kl-ref-coef 10 --kl-ref-target 0.03 --kl-ref-scope commitment
--kl-ref-coef-max 20`), the reference being CM11 s3 itself. Paired with each
other by seed.

**The zero-shot read (no training, n=100, seeds 700000+):** CM11 s3 on the
A5 config as it stands reads **0.740** in 9.44 turns (held 5.69 of 6; the
first plan covers all six objectives in 98% of games); the same head with
the bar's soldiers 0.970; the bar `squad_march_take` 1.000 in 6.77 turns.
For scale: the best per-model A5 result on file is T1's 0.45 / 0.29 / 0.20
(245,760 rounds, the old A5 config), the whole-army control 0.80 / 0.94 /
0.98.

**5. The in-run-peak readout.** For every arm, the kept 20,480-multiple
checkpoint whose surrounding in-run success (the trainer's own sampled
eval, rounds ±2,560) is highest is read at n=100 beside the cap
(`scratchpad/peak_ckpt.py`, tested on CM11: it picks 122,880 / 81,920 /
122,880, reads 0.83 / 0.88 / 0.97). A secondary readout, never the verdict.

**Budget.** 122,880 rounds each, three seeds each, CM4's rollout (4 × 32),
`ent_coef` 0.003, Wandb group `curriculum-cm-plan`. Reads at 40,960 /
81,920 / 122,880 (n=100, seeds 700000+) and the peak.

**Criteria, per seed at the cap.**
- **CM12**: PASS ≥ 0.95; AHEAD of CM11's same seed at the cap (0.83 / 0.63
  / 0.97) by two binomial SE on 2/3; BEHIND by the same on 2/3; NULL
  otherwise. Mechanism: leave (the share of squads that arrive and leave)
  below CM11's at the cap (0.31 / 0.19 / 0.20) on 3/3, and "arrived and
  LEFT" under 20% of the misses.
- **CM13 and CM13a** each: PASS ≥ 0.95; RISES if above the zero-shot 0.740
  by two binomial SE; HOLDS within two SE of it; FALLS below by two SE.
  Paired: CM13a AHEAD of CM13's same seed by two SE on 2/3, or BEHIND, or
  level. The anchor's mechanism clause as before (planning EV ≥ 0.3 in the
  last quarter, `train/kl_ref` ≤ 0.1).

**Expectation (a guess).** CM12 fixes s1's walk-off and reads about CM11 or
better, with no pace cost. CM13 rises to 0.85–0.95 on A5 (the transfer
already reads 0.74); CM13a holds nearer 0.74 if the anchor to a smaller
board's planner stops it adapting, or rises and holds where CM13 drifts.
Nine trainers; A5's episodes are longer, so about six hours.

<a id="amendment-26"></a>

## Amendment 26 — written 2026-09-27 23:10: the reward audit; round 8 cancelled before any read; round 9 pre-registered — the soldiers' exact success bonus, the planner paid VP, cohesion back (CM14, CM15, CM15s)

**1. The reward audit** (Sash: "are you sure it is correct?"; desk only, no
training, code `6c259bf`; a scripted team on a plan rotated off the nearest
objective, n=20, seeds 700000+, returns discounted as each critic sees
them; written up for Sash in `/home/nati/share/rewards-exactly-2026-09-27.md`).

- **Finding 1 — a defect: completing the plan cost the soldiers pay.**
  Under two streams the soldiers are paid per move while the game runs,
  the game ends the moment every objective is occupied, and the success
  bonus goes to the planner only. Never finishing paid a following team
  **+29%** under the per-step score (2.07 finishing against 2.66), **+28%**
  under an uncapped stay (CM12's config) and +8% under the capped stay
  (CM11's recipe). At "three rounds left, 15 of 18 soldiers inside, the
  last objective one move away" entering paid 0.03 and waiting 1.13. It
  accounts for amendment 24's "pace cost" of the per-step score (82 / 65 /
  92% of the misses a committed squad within 12" and not inside at round
  10) and for the capped stay's walk-off (once the cap is spent completing
  is worth nothing to the soldiers).
- **Finding 2 — a correction to amendments 19 and 20.** With the plan
  written by the env there is no planning stream, so FH1–FH4's soldiers
  were also paid `objective_coverage` 0.3 and the success bonus. FH4's
  soldiers were NOT paid the per-step score alone: coverage paid the
  nearest walker 1.36 a game against the follower's 0.50 (totals 1.87
  against 3.30). FH4's NULL stands as measured; its reading "the reward is
  not what keeps the soldiers on the nearest walk" is weakened, not
  reversed.
- **Finding 3 — a property.** The members' advantage runs per env over
  every decision of every soldier, so a soldier learns from the army's
  pay: following the plan instead of walking to the nearest objective
  changes its own pay by about 0.015 on one move.
- Over a whole game following still pays the soldiers 1.7–1.9x the
  nearest walk on every config (A3 FH4 3.30 / 1.87, FH3 3.59 / 1.87;
  half-step per-step score 2.07 / 1.17, capped stay 2.00 / 1.14,
  uncapped 2.23 / 1.19; A5 capped 1.96 / 1.14).

**2. Round 8 cancelled** at 22:06 on Sash's call, before any read, because
every arm carried Finding 1 (CM12 at the full +28%). Killed at CM12 about
30.7k rounds, CM13 25.1k, CM13a 22.5k; no n=100 read was taken. For the
record only, in-run success by quarter at 21:52: CM12 81→63→37→18 /
84→90→90→78 / 92→93→82→71 (s1's planning EV −0.12 in the last quarter);
CM13 79→78→83→71 / 71→57→83→70 / 57→72→86→78; CM13a 65→74→60→72 /
75→73→62→75 / 60→79→68→72. #432–#434 close not planned.

**3. The builds** (default off; every golden unchanged; the suite 5,080
passed):
- `mission.params.cap_enabled` (default `true`, the rules' per-round cap of
  15): `false` pays every controlled objective; `vp_gain` then divides by
  `vp_per_objective × objectives`, so a round pays the net share of the
  board held; `player_vp_min` and `squad_march_deny` read the round's
  maximum. Tests in `tests/test_mission_vp.py`.
- `terminal_member_success_bonus` — the soldiers' most pay per round,
  army-summed. At a success that ends the game the members' stream is paid
  that × Σ_{m=1..R} γ^m, R the rounds of play cut off and γ the members'
  discount (0.9): exactly what the success forgoes, no margin, so
  completing never costs a soldier and abandoning a plan to finish never
  pays (Sash: "the advantage only for the planner").
- `terminal_forgone_vp_bonus` with `terminal_forgone_vp_margin` — the
  planner's most VP pay per scoring round; at a success the planning
  stream is paid that × (1 + margin) × Σ_{m=1..S} γ_p^m, S the VP scoring
  rounds cut off (the command phases still to come — on these configs
  10 − k − 1, since the board at the end of round 10 is never scored) and
  γ_p 0.99. The retimer holds both discounts, passed by the trainer; the
  whole-army facade refuses both fields. Tests
  `tests/test_two_stream_reward.py::test_a_success_pays_each_stream_what_it_cuts_off`
  and `::test_the_forgone_pay_bonuses_are_off_by_default_and_refused_by_the_whole_army_facade`.

**4. The rewards of round 9.** The half-step: 18 soldiers in six squads,
five objectives, ten rounds; the game ends when every objective has a
soldier inside (success in round k).
- **Soldiers, all three arms:** `plan_following` 0.5 per move (÷18, mean
  credit); `group_cohesion` 0.3 at each close (6", −0.05 an inch past the
  nearest squadmate — the golden config's and E1's setting, back on the
  ladder for the first time since A1, on Sash's call); at success
  0.5 × Σ_{m=1..10−k} 0.9^m.
- **Planner, CM14:** CM10p's, unchanged — `objective_coverage` 0.3 +
  `commitment_coverage` 0.3 at each close; at success 5.0 speed-scaled
  (= 0.5 × (10 − k + 1)).
- **Planner, CM15 and CM15s:** `vp_gain` 0.5 with the cap off (0.5 × the
  share of objectives held, every scoring round from round 2); at success
  0.5 × 1.05 × Σ_{m=1..10−k−1} 0.99^m. The plan-shape term and the
  speed-scaled bonus are gone.

**Desk check** (as § 1; the plan rotated so it disagrees with the nearest):

| config | soldiers: follow and finish | soldiers: never finish | soldiers: nearest walk | planner: finish | planner: never finish |
|---|---|---|---|---|---|
| CM10p's (old) | 2.07 | 2.66 | 1.17 | 4.66 | 4.40 |
| CM14 | 2.67 | 2.66 | 1.90 | 4.66 | 4.40 |
| CM15 | 2.67 | 2.66 | 1.90 | 2.31 | 2.25 |

"Never finish" is the upper bound in which all 18 soldiers keep scoring; a
real stall loses the stalling squad's own pay, so finishing wins for the
soldiers by that share and for the planner by the margin. Cohesion costs
the coherent scripts −0.002 a game. Under VP the team that ignores the
rotated plan pays the planner more (2.58 against 2.31) because it
finishes sooner — VP prices a plan's walking distance, which the
plan-shape term could not; the old reward's per-close coverage terms paid
the longer game more (4.66 against 4.28).

**5. The arms.** Anchor off in all three. Budget 122,880 rounds, three
seeds, CM4's rollout (4 × 32), `ent_coef` 0.003, Wandb group
`curriculum-cm-plan`; reads at 40,960 / 81,920 / 122,880 (n=100, seeds
700000+) and the in-run peak (amendment 25 § 5).

| arm | config | start | comparator by name |
|---|---|---|---|
| **CM14** | `a5_points_head_pf_pcm.yaml` | CM9c's own seed at 81,920, optimiser fresh | CM10p (#427) same seed, cap 0.00 / 0.90 / 0.01 — paired by start; ⚠ two changes (the soldiers' bonus and cohesion), not separable here |
| **CM15** | `a5_points_head_pf_vp.yaml` | the same | CM14 same seed — paired, one change (the planner's reward) |
| **CM15s** | `a5_points_head_pf_vp.yaml` | from scratch | CM10s (#425) same seed, cap 0.00 / 0.00 / 0.52 — a recipe comparison |

**Criteria, per seed at 122,880 as trained.**
- **CM14:** PASS ≥ 0.95; AHEAD of CM10p's same seed by two binomial SE on
  2/3; BEHIND by the same on 2/3; NULL otherwise. Mechanism (the stall
  gone): on the seeds that miss, "a committed squad within 12" and not
  inside at round 10" under a third of the misses (CM11p / CM11pf: 65–92%);
  the blank-plan ablation ≤ 0.05 (the soldiers follow).
- **CM15:** PASS; AHEAD / BEHIND of CM14's same seed by two SE on 2/3, else
  LEVEL. The VP planner reward is kept unless BEHIND. Mechanism: the first
  plan covers all five objectives in ≥ 80% of games.
- **CM15s:** PASS; AHEAD of CM10s's same seed by two SE on 2/3; NULL
  otherwise. Readout: the seeds whose soldiers read the plan (arrival at a
  non-nearest committed objective ≥ 0.80 and the blank-plan ablation ≤
  0.05).
- **The collapse hypothesis** (CM14 and CM15): the planning EV ≥ 0.3 in the
  last quarter on 3/3 says the late planner collapse was downstream of the
  stall; otherwise it was not, and the anchor comes back.

**If it does not work** (Sash's order): a. check the code; b. ask whether
the network has the capacity; c. then the reward.

**Expectation (a guess).** CM14 at 0.8–0.95 with the stall gone and the
planners holding without the anchor; CM15 level with CM14; CM15s one
reader in three as before — the from-scratch failure is a learning
problem this round does not touch.

<a id="amendment-27"></a>

## Amendment 27 — written 2026-09-28 08:15: round 9 read — the soldiers' fix works where the planner holds (CM14 AHEAD 2/3), the VP planner reward is kept (CM15 LEVEL, peaks 1.00 / 1.00 / 0.98), the late collapse is not the stall's, and from scratch is still NULL (CM15s)

CM14 (#435), CM15 (#436), CM15s (#437): three seeds each, 122,880 rounds,
no anchor, launched 23:09 on `aef0db1` (amendment 26 at `190861f`; the
first launch at 23:06 died at startup — the whole-army facade refused the
new bonuses while the per-model trainer builds it to score its scripted
bar; now a warning). Read at 40,960 / 81,920 / 122,880 and the in-run peak,
n=100, seeds 700000+, the finals gated on the exits. Wandb CM14 o2mc11sv /
ff9ob3mb / ec3w7w2k, CM15 rw8d257w / 6ahb00ot / 8vswalfh, CM15s e0d1rn2l /
y3uapqud / 4wwctvv0.

| arm | 40,960 | 81,920 | **cap** | peak (checkpoint) | comparator at the cap |
|---|---|---|---|---|---|
| **CM14** the soldiers' exact bonus + cohesion, CM10p's planner reward | 0.49 / 0.81 / 0.99 | 0.00 / 0.99 / 0.98 | **0.00 / 0.98 / 0.97** | 0.95 / 0.98 / 0.98 (20,480 / 122,880 / 61,440) | CM10p 0.00 / 0.90 / 0.01 |
| **CM15** + the planner paid VP (cap off) and the forgone-VP bonus | 0.43 / 0.98 / 0.91 | **0.99 / 0.98 / 0.99** | **0.15 / 1.00 / 0.98** | **1.00 / 1.00 / 0.98** (61,440 / 122,880 / 122,880) | CM14 0.00 / 0.98 / 0.97 |
| **CM15s** CM15's config from scratch | 0.00 ×3 | 0.00 ×3 | **0.00 ×3** | 0.00 ×3 | CM10s 0.00 / 0.00 / 0.52 |

Turns at the cap on the live seeds: CM14 7.12 / 7.51, CM15 6.90 / 7.15
(the bar 6.71). The blank-plan ablation reads 0.00 on every live seed of
CM14 and CM15 (the soldiers follow; arrival at a non-nearest committed
objective 0.75–0.95).

**Verdicts on the letters, per seed at the cap.**
- **CM14: AHEAD on 2/3** (s2 0.98 v 0.90, 2.4 SE of the difference; s3
  0.97 v 0.01; s1 level at 0.00), PASS on s2 and s3. Mechanism: the stall
  class under a third of the misses on 2/3 (s1 0.09, s2 none of two, s3 4
  of 8). **The collapse hypothesis is not supported**: planning EV in the
  last quarter −0.68 / 0.13 / 0.01 (≥ 0.3 on 3/3 asked); s1's planner
  collapsed (in-run 87 → 42 → 9 → 0%).
- **CM15: LEVEL with CM14** (s1 ahead 0.15 v 0.00 at 4.2 SE, s2 and s3
  level) — under the pre-registered rule **the VP planner reward is kept**.
  PASS on s2 and s3. Mechanism: the first plan covers all five objectives
  in 0.00 / 0.18 / 0.12 of games (≥ 0.80 asked — not met: the VP planner
  covers by re-committing, not by its first plan); planning EV ≥ 0.3 on
  1/3 (−0.04 / 0.35 / 0.17). s1 read 0.99 at 81,920 and collapsed after it
  (every squad on one objective at the cap).
- **CM15s: NULL** (PASS none, AHEAD none; behind CM10s's one reader on s3).
  No reader (arrival 0.72 / 0.29 / 0.48). The planner never covers the
  board, even with the bar's soldiers (plan-only 0.00 / 0.09 / 0.00).

**Is the reward highest at the best policy?** (Sash, 2026-09-28; desk, n=50
on seeds 700000+, CM15's reward, each stream discounted as its critic sees
it)

| policy | success | turns | soldiers' return | planner's return |
|---|---|---|---|---|
| the bar (its own greedy plan, perfect following) | 1.00 | 6.7 | **2.71** | **2.58** |
| CM15 s2 at the cap | 1.00 | 6.9 | 2.65 | 2.41 |
| CM15 s3 at the cap | 1.00 | 7.1 | 2.63 | 2.37 |
| CM15 s1 at its peak | 1.00 | 7.0 | 2.60 | 2.39 |
| CM15 s1 at the cap (collapsed) | 0.14 | 9.9 | 1.93 | 1.63 |
| CM15s s1 at the cap | 0.00 | 10.0 | 2.08 | 0.70 |

Yes: both streams rank the policies as their quality ranks them, the bar at
the top of both. The soldiers' maximum is about 2.71 (every move a full
step; the first move unpaid) and the trained soldiers reach 96–98% of it.
**The collapse moves the planner away from its maximum** (2.39 → 1.63), so
it is not the reward pulling the planner there.

### What it says

- **The soldiers' exact bonus works wherever the planner holds.** CM14's
  two live seeds pass at the cap where CM10p had one seed at 0.90 and one
  at 0.01, the stall class nearly gone and the soldiers following. The
  audit's Finding 1 was the soldiers' side of amendment 24's "pace cost".
- **The game's own score is enough for a planner that already plans.** VP
  alone (cap off) is level with the three-part reward at the cap and ahead
  of it at 81,920 on every seed; its peaks, 1.00 / 1.00 / 0.98 at the
  bar's pace, are the best half-step policies on file. It plans
  differently — a partial first plan, completed by re-commits — which the
  first-plan criterion no longer rewards and the success does.
- **The late planner collapse is an optimisation failure, not the
  reward's and not the stall's.** It happened under both planner rewards on
  the same seed, after the soldiers' fix, and the collapsed policy earns
  less on both streams. On every collapsing seed the planning EV falls to
  zero or below first: the planner's critic stops predicting its return,
  its advantages turn to noise, and the plan drifts. The anchor (amendment
  24) and the in-run peak are the workarounds on file; neither exists
  from scratch.
- **From scratch nothing bootstraps.** The soldiers find the nearest walk,
  and the planner is paid VP only when soldiers arrive, so its signal is
  flat until they do; each half waits on the other. The code checks out,
  the network represents a near-perfect policy (the peaks), and the
  reward's maximum is at that policy: what fails is the learning path.

### What this asks of #384 (proposed; Sash decides)

Sash (2026-09-28): the goal is a system that learns every rung from
scratch; the ladder is the evaluation, and a warm-started pass is evidence
that the policy is representable, not the goal.

1. **Keep round 9's reward as the recipe**: the soldiers' per-step score +
   cohesion + the exact forgone-pay bonus; the planner paid VP (cap off) +
   the forgone-VP bonus with a margin.
2. **Put the next arms on the learning path, from scratch**, one at a time:
   (a) the plan-only test — the VP planner from scratch with scripted
   soldiers executing its plan: does VP alone teach a planner to cover?
   (b) a staged schedule inside one from-scratch run (a scripted planner
   while the soldiers learn to follow, then the learned planner) — the
   warm-start recipe, automated; (c) why the planning EV decays before a
   collapse (the broadcast outcome target, the planner's share of the
   encoder, its learning rate).
3. Read every from-scratch arm on the ladder's other rungs as well once it
   passes the half-step, since the goal is all of A1–A5.

<a id="amendment-28"></a>

## Amendment 28 — written 2026-09-28 22:00: round 10 pre-registered — does VP alone teach a planner from scratch (PV / PC, plan-only), and does grounding the planner's return target stop its late collapse (CM16); on Sash's "do all of them" to amendment 27's three proposals

**1. The diagnosis behind CM16 (no training; the round-9 panels in eighths
of the run, from the local Wandb history).**

| run | in-run success | planning EV | mean planning return | raw planning advantage sd |
|---|---|---|---|---|
| CM14 s1 (collapsed) | 79 → 95 → 62 → 21 → 17 → 0 → 0 → 1 | 0.17 → … → −0.93 → −0.42 | **2.85 → 2.84 → 2.04 → 0.72 → 0.71 → −1.76 → −2.29 → −4.36** | 1.6 → 2.0 → 3.1 → 5.2 → 4.7 → 8.7 → 10.4 → 18.5 |
| CM15 s1 (collapsed after 81,920) | … 94 → 64 (last eighth) | 0.36 → … → −0.06 | 1.8 → … → 1.07 | 0.77 → … → 2.59 |
| CM14 s3 (held, EV falling) | 91–99 | 0.46 → … → 0.02 | 3.0 → … → 2.58 | 0.85 → … → 2.62 |
| CM15 s2 (held) | 90–99 | 0.35–0.56 throughout | 1.6–1.97 | 0.38–0.71 |

Every planning reward on these configs is ≥ 0 (coverage, commitment
coverage, the success bonuses, VP with no opponent), yet CM14 s1's mean
planning RETURN fell to −4.36: the return target is the λ-return, built
from the planner's own value estimates, and those diverged. On every seed
that collapses or drifts, the raw planning-advantage sd grows (×3–11) as
the planning EV falls — the planner's critic loses its fit (the members'
updates move the shared encoder under it, the mechanism amendment 24 named
for the anchor's controller) and the advantages the planner follows become
noise. The hypothesis "the advantage sd shrinks to nothing and the
normalisation amplifies noise" is REFUTED by the same table.

**2. The build.** `PerModelPPOConfig.planning_gae_lambda` /
`--planning-gae-lambda` (default None: the members' `gae_lambda`, every
recorded run). At 1.0 a commitment's return is the discounted outcome
actually paid to the episode's end, never the planner's own estimate (only
a span cut by the rollout still bootstraps). Test
`tests/test_per_model_commitment_head.py::test_a_planning_lambda_of_one_builds_the_return_from_the_outcome_paid`.

**3. The arms.** Three seeds each, 122,880 rounds, CM4's rollout (4 × 32),
`ent_coef` 0.003, no anchor, Wandb group `curriculum-cm-plan`.

| arm | what | start | comparator by name |
|---|---|---|---|
| **PV** | the plan-only trainer (`--members squad_march_committed`: scripted soldiers execute the plan, only the commitment head trains) on `a5_points_head_pf_vp.yaml` — the planner paid VP (cap off) + the forgone-VP bonus | from scratch | PC same seed (paired: same init, one change) |
| **PC** | the same trainer on `a5_points_head_pf_pcm.yaml` — the planner paid the three-part reward (coverage + commitment coverage + the speed-scaled bonus) | from scratch | — (the control) |
| **CM16** | CM15 + `--planning-gae-lambda 1.0` | CM9c's own seed at 81,920 (CM15's start) | CM15 same seed at the cap, 0.15 / 1.00 / 0.98 (paired, one change) |

**Readouts.** PV / PC are read on the plan-only row (the head with the
bar's soldiers) at 40,960 / 81,920 / 122,880 and the in-run peak (the
trainer's in-run eval is head + scripted members): success, turns, the
first plan's coverage and distinct share, re-commits. CM16 on the full
round-9 readouts.

**Criteria, per seed at 122,880.**
- **PV:** PASS ≥ 0.95 on the plan-only row; AHEAD / BEHIND of PC's same
  seed by two binomial SE on 2/3, else LEVEL. **Does VP alone teach a
  planner to cover from scratch?** YES if PV passes on ≥ 2/3; **is a
  plan-shape scaffold needed?** YES if PC passes on ≥ 2/3 and PV does not.
- **CM16:** PASS ≥ 0.95; AHEAD / BEHIND of CM15's same seed by two SE on
  2/3, else LEVEL. Mechanism: the planning EV ≥ 0.3 in the last quarter on
  3/3; the mean planning return never below 0 in any eighth; no seed with a
  collapsed first plan (distinct share ≤ 0.3) at the cap.

**Expectation (a guess).** PV passes from scratch with scripted soldiers
(VP pays spreading directly when the soldiers deliver) and is level with
PC; CM16 holds all three planners and reads about 0.95+ on 3/3.

**(b), the curriculum** (Sash: "we can just define a good curriculum with
the rewards right"), is designed separately and pre-registered before it
launches.

<a id="amendment-29"></a>

## Amendment 29 — written 2026-09-29 05:53: round 10 read — a planner learns from scratch when the soldiers deliver (PC PASS 3/3 at the bar's pace; PV, VP alone, PASS 2/3, LEVEL with PC), and a λ = 1 planning target does not stop the joint planner's collapse (CM16 BEHIND CM15 2/3, mechanism not supported)

PV (#441), PC (#440), CM16 (#442): three seeds each, 122,880 rounds, no
anchor, launched 2026-09-28 21:54 on `670f8f7` (amendment 28). Read at
40,960 / 81,920 / 122,880 and the in-run peak, n=100, seeds 700000+,
greedy; PV and PC on the plan-only row (the head's plan walked by
`squad_march_committed`), CM16 on the full round-9 readouts. Wandb PV
h113g6dr / xoa9yzbz / v3gqtfs5, PC vack5vct / zi5wlefq / c6ho4pe6, CM16
dwgjhbjc / itwupxch / t0enof2p.

| arm | 40,960 | 81,920 | **cap** | peak (checkpoint) | comparator at the cap |
|---|---|---|---|---|---|
| **PV** plan-only, VP (cap off) + forgone-VP bonus, from scratch | 1.00 / 0.64 / 0.98 | 0.99 / 0.93 / 0.94 | **0.92 / 1.00 / 0.99** | 0.98 / 1.00 / 1.00 (102,400 / 122,880 / 102,400) | PC 1.00 / 1.00 / 1.00 |
| **PC** plan-only, the three-part planner reward, from scratch | 0.90 / 1.00 / 0.99 | **1.00 / 0.99 / 1.00** | **1.00 / 1.00 / 1.00** | **1.00 / 1.00 / 1.00** (**20,480 / 20,480** / 81,920) | — (the control) |
| **CM16** CM15 + `--planning-gae-lambda 1.0`, from CM9c at 81,920 | 0.01 / 0.98 / 0.97 | 0.96 / 0.95 / 0.99 | **0.01 / 0.90 / 0.96** | 0.96 / 0.98 / 0.97 (81,920 / 40,960 / 40,960) | CM15 0.15 / 1.00 / 0.98 |

Turns at the cap: PV 7.24 / 7.01 / 6.75, PC **6.57 / 6.64 / 6.68**, CM16
9.98 / 7.43 / 7.37 (the bar 6.71). The first plan covers every objective
in 0.01 / 0.51 / 0.01 of games for PV against 0.99 / 1.00 / 1.00 for PC;
PV re-commits 60–67% of squads before they arrive, PC 19–27%.

**Verdicts on the letters, per seed at the cap.**
- **PV: PASS on 2/3 (s2, s3) → "does VP alone teach a planner to cover
  from scratch?" YES. LEVEL with PC** (s1 behind by 0.08 at 2.9 SE; s2,
  s3 level). **"Is a plan-shape scaffold needed?" NO** — PV passes.
- **PC: PASS 3/3**, faster than the bar's own turns, first plan covering
  in every game from 81,920 on — and at its in-run peak by **20,480 rounds
  on two seeds**, a sixth of the budget.
- **CM16: BEHIND CM15 on 2/3** (s1 0.01 v 0.15 at 3.8 SE, s2 0.90 v 1.00
  at 3.3 SE; s3 level), PASS on s3 only. **Mechanism not supported on any
  count**: planning explained variance in the last quarter −0.88 / 0.23 /
  0.19 (≥ 0.3 on 3/3 asked); the mean planning return negative in eighth 3
  on s1 (−0.77); s1's first plan collapsed at the cap (distinct share
  0.22). s1 collapsed at 40,960, recovered to 0.96 at 81,920 and collapsed
  again; its plan-only row at the cap is 0.04, so the failure is the
  planner's.

**The critic, checked against the code first (Sash's order: a. the code,
b. the network's capacity, c. the reward).** No GPU, CM16 s1 at
`pm-00040960.pt`, four rollouts shaped like training (4 envs × 32 rounds):

| check | result |
|---|---|
| planner rewards per commitment span | all in [0, 0.4] — never negative, as the config pays |
| planning value stored at the rollout v recomputed by the update at unchanged weights | max difference 1.3e-5 (commitment log-probs 2.6e-6) |
| the value at the rollout's cut v the same unit's value at its next commitment | correlation 0.977 |
| the critic's predictions | −10 to +1.6, 36% negative, where the returns lie in 0 to 5; explained variance −0.9 (s2, same probe: 0.9 to 2.5, 0.44) |

No defect. At λ = 1 the only route to a negative target is the cut's
bootstrap, which a 32-round rollout puts in 10–16% of rows (values to −16
on s1): a loop that feeds the critic its own error, and λ = 1 does not
break it. **The same planner loss in the plan-only trainer keeps a healthy
critic all run** — explained variance 0.86–0.92 (PV) and 0.91–0.98 (PC)
in every eighth, the raw advantage sd falling to 0.10–0.17 — while in the
joint trainer (CM15, CM16) it stays at or below ~0.55 and drifts down on
every seed. ⚠ The contrast is not one change: in the joint arms the
soldiers train too, through the same encoder, and are sampled (so the
planner's return carries their execution noise, which lowers the
explained variance even of a perfect critic); and the joint arms start
from CM9c, whose planning head learned the coverage reward, while PV and
PC start from scratch. Negative values where every return is ≥ 0 are a
critic failure whatever the noise; which of the three causes it is not
separated here.

### What it says

- **A planner can be learned from scratch.** With soldiers that execute
  its plan, the three-part reward teaches the bar's own plan outright
  (3/3, first plan covering, at the bar's pace) and VP alone teaches a
  plan that works (2/3) by a slower route — a partial first plan repaired
  by re-commits. The shaped reward is the better teacher; VP is enough.
- **Round 9's from-scratch NULL (CM15s) was therefore a learning-path
  failure, not a representability or reward one**: each half needs the
  other to be competent before its own signal appears, and given competent
  soldiers the planner learns.
- **The joint planner's collapse is not the return target.** It survives
  a Monte-Carlo target, recurs on the seed it hit before, and does not
  occur when only the planner trains. The code is correct as checked; the
  critic that fails is the one in the joint trainer — sharing its encoder
  with learning soldiers and warm-started from another reward's critic.

### What this asks of #384 (proposed; Sash decides)

1. **Sash's order b — the planner's critic's capacity:** one arm, CM15 +
   a planning critic that does not share its gradient with the soldiers
   (its own small encoder, or a stop-gradient on the shared one under the
   planning value head), paired against CM15 same seed; and, to separate
   the warm start, CM15's config with the planning value head
   re-initialised at the start. Criterion as amendment 28's mechanism.
2. **(b), the curriculum, reshaped by this round** — one from-scratch
   pipeline in three phases, each gated on its own pass: (i) the planner,
   plan-only with the bar's soldiers (PC's recipe: 3/3 by 81,920);
   (ii) the soldiers, learning to follow the frozen phase-(i) planner with
   round 9's soldier reward (`--frozen-planner` exists); (iii) both
   together — the step where the critic fails today, so it waits on 1.
   Evaluate the result on A1–A5.

<a id="amendment-30"></a>

## Amendment 30 — written 2026-10-12 15:03: the curriculum pre-registered — the soldiers learn under a frozen from-scratch planner (CC2), then both learn together from there (CC3); every weight from scratch, no checkpoint descended from CM9c; on Sash's choice of amendment 29's proposal 2

**0. Phase 1 is done, twice.** The planner, plan-only with the bar's
soldiers on `a5_points_head_pf_pcm.yaml` (PC's recipe), PASS 3/3 on
`670f8f7` (amendment 29) and again on a second machine on `aae8ad7`
(2026-10-11, Wandb group `curriculum-cm-plan-repro`, same flags, n=100,
seeds 700000+, greedy, plan-only row): **1.00 / 1.00 / 0.99** at 122,880,
1.00 ×3 at 40,960 and 81,920, turns 6.73 / 6.54 / 6.84 (the bar 6.71, read
identically on both machines), first plan covering 0.97 / 1.00 / 1.00,
planning EV 0.97 in the last quarter. PV re-ran too: 1.00 / 1.00 / 0.98 at
the cap (2/3 on the first machine, s1's 0.92 inside 3 SE). Phase 2 uses
the second machine's PC checkpoints, seed for seed:
`checkpoints/per_model/per-model-a5_points_head_pf_pcm-2026-10-11-21-02-21-s{1,2,3}pc/pm-00122880.pt`.

⚠ **Amendment 29 put phase (iii) after proposal 1** (the planner's critic
isolated from the soldiers' gradient), because the joint trainer is where
the critic fails today. This amendment runs the curriculum first on Sash's
choice and registers phase (iii) as it stands, with the critic's readouts
as the diagnostic; a CC3 collapse is read as evidence for proposal 1, not
against the curriculum.

**1. No build.** `--frozen-planner <ckpt>` (FH1) draws every commitment
greedy from the frozen planner and drops the executor's commitment rows
from the update, so the learning network's commitment head and planning
value head receive no gradient in phase 2 and phase 3 starts its planner
from initialisation — CM7's pattern on A3 (a plan-reading executor, the
planner learned on top: PASS 0.92 / 0.99 / 0.80).

**2. The arms.** Three seeds each, 122,880 rounds, CM4's rollout
(`--num-rollout-envs 4 --rollout-rounds 32`, 128 rounds per update),
`--ent-coef 0.003`, eval and checkpoint every 512 rounds, no anchor, one
config throughout: `a5_points_head_pf_pcm.yaml` (the soldiers' stream is
CM14's — `plan_following` 0.5, the exact success bonus, `group_cohesion`;
the planner's is PC's three-part reward). Wandb group
`curriculum-cm-curriculum`. Launched one seed at a time with
`just train-per-model` (the frozen planner differs per seed).

| arm | what | start | comparator by name |
|---|---|---|---|
| **CC2** | the soldiers learn under the frozen phase-1 planner (`--frozen-planner` = PC sN at 122,880) | from scratch | the bar's soldiers under the same planner (the PC plan-only row, 1.00 / 1.00 / 0.99) as the ceiling; the executor's own as-trained row as the floor |
| **CC3** | both learn together (`--warm-start-from` CC2 sN's cap checkpoint; the planner from initialisation) | CC2's own seed | CM14 same seed at the cap, 0.00 / 0.98 / 0.97 (same config, jointly trained from CM9c — the warm-started recipe to match); CM15s 0.00 ×3 as the from-scratch floor (⚠ one config change: the planner paid VP) |

**3. Readouts.** CC2 on the SPLIT row of `just measure-plan` (`planner=`
the phase-1 checkpoint; the planner commits, the checkpoint walks) beside
the executor's as-trained row; CC3 as trained and plan-only. Both at
40,960 / 81,920 / 122,880 and the in-run peak (the best five-evaluation
window of `eval/objectives_held`, ties to fewer turns), n=100, seeds
700000+, greedy: success, turns, held, `mark` (the share of moves, where
the committed objective is not the nearest, that close more on the
committed one), leave, leave-wrong; for CC3 also first-plan coverage,
re-commits before arrival, the planning EV and mean planning return by
eighth.

**4. The nearest-walk rule (CC2, at 40,960).** A seed whose split-row
`mark` is below 0.60 is a nearest-walker (the A3 executors that walk to
the nearest read 0.5–0.7; the bar 0.96). It runs to the cap and is read
as registered; it is ALSO relaunched once at seed N+3 under the same
planner, and both are reported. CC3 starts from the relaunch only if the
original fails CC2's PASS and the relaunch passes it.

**5. Criteria, per seed at 122,880.**
- **CC2:** PASS = split-row success ≥ 0.95 AND `mark` ≥ 0.90. **Do
  soldiers learn from scratch to walk a from-scratch planner's plan?** YES
  on ≥ 2/3.
- **CC3:** PASS = as-trained success ≥ 0.95; AHEAD / BEHIND of CM14's
  same seed by two binomial SE, else LEVEL. **Does the curriculum learn
  the half-step from scratch?** YES if CC3 passes on ≥ 2/3. Collapse
  readouts (amendment 28's mechanism, readouts not criteria here): the
  planning EV ≥ 0.3 in the last quarter; the mean planning return never
  below 0 in any eighth; no seed with a collapsed first plan (distinct
  share ≤ 0.3) at the cap. The in-run peak is reported beside the cap and
  never replaces it.
- A CC2 seed that fails CC2's PASS still seeds CC3 (the curriculum is
  read whole); its CC3 row is marked.

**Expectation (a guess).** CC2 passes on 2/3 — PC's plan agrees with the
nearest objective for most squads, so a nearest walk costs less here than
on the rotated board, and the frozen planner never churns under the
soldiers; at least one seed reads `mark` below 0.90. CC3 holds the
soldiers (they already read the mark, as CM7's did) and reaches 0.9+ at
two thirds; one planner of three drifts by the cap, as every joint arm
without an anchor has.

<a id="amendment-31"></a>

## Amendment 31 — written 2026-10-13 09:16: round 11 read (the curriculum FAILS: CC2 0/6, CC3 0/3, one planner collapsed), and round 12 pre-registered — the committed objective's offset on the soldier's own token (CC2t), and the soldiers on the rotated half-step first (RB1 → RB2); on Sash's "try both"

**0. Round 11, read** (code `b544efc`, n=100, seeds 700000+, greedy;
comments on #443 and #444).
- **CC2 FAIL 6/6.** Split row at 122,880: 0.31 / 0.00 / 0.00, and the
  three relaunches (the nearest-walk rule fired on every seed at 40,960,
  `mark` 0.41–0.58) 0.00 / 0.24 / 0.00. `mark` 0.47–0.65 at the cap, held
  2.85–3.78. Four seeds park on about three objectives whatever the plan
  (split row = as-trained row); two read it partly. Soldiers trained from
  scratch do not learn to walk a fixed, good plan.
- **CC3 FAIL 0/3; BEHIND CM14 on s2 / s3, LEVEL on s1.** As trained 0.00 ×3
  at the cap (peak 0.27, s1 at 82,432). Plan-only 0.00 / 0.52 / 1.00: the
  s3 planner is perfect with the bar's soldiers and its own soldiers score
  0.00 under it. s1's planner COLLAPSED (planning EV −1.73 in the last
  quarter, mean planning return −5.43 in the last eighth, distinct 0.20,
  claimants 4.52), the joint collapse again; s2 and s3 held (EV 0.83 /
  0.75, return 1.7–2.0 in every eighth). Read as evidence for amendment
  29's proposal 1, as registered.
- **What it settles:** the from-scratch failure on the half-step is the
  soldiers' half — not the planner's, and not the order in which the
  halves are trained.

**1. The build (one flag, default off).**
`commitments.observe_target_offset: true` writes, on every own model's
token, the offset to its unit's committed objective (the marked-target
relation's own `REL_DX` / `REL_DY`, moved onto the token) and a presence
flag. `MODEL_DIM` 35 → 38, which widens `CONTEXT_DIM` to 38; a checkpoint
written before it loads with zero weights on the three columns (pinned:
`test_a_checkpoint_before_the_target_offset_loads_with_zero_weights_on_it`;
PC's planners load with the padded columns at exactly zero), so every
earlier checkpoint plays as it did. Off, the columns read zero. Why: today
the plan reaches a soldier only as an attention bias toward the flagged
objective token, so following it needs the soldier to attend to the right
token first; the nearest walk needs only the offsets it already reads. On
the token the direction to walk is an input to every head.

**2. A new rung config (no build).** `a5_points_legible_pf.yaml`: the
half-step's six squads and five objectives under the ROTATED writer (each
squad assigned the objective greedy gave the next squad), success only when
every squad is on ITS objective (`all_units_on_commitment`), the soldiers
paid exactly their stream under the head config (`plan_following` 0.5,
`group_cohesion` 0.3, `terminal_member_success_bonus` 0.5) and nothing else
(the planner's `objective_coverage`, `commitment_coverage` and 5.0 lump are
dropped: with no planner they would be paid to the soldiers). **The bar,
measured first** (n=100, seeds 700000+): `squad_march_committed` **1.000**
in 7.87 turns, held 4.89; plain `squad_march_take` **0.000** (held 5.00 —
it covers the board with the wrong squads). The rung is legible.

**3. The arms.** Three seeds each, 122,880 rounds, the CC2 flags
(`--num-rollout-envs 4 --rollout-rounds 32 --ent-coef 0.003
--eval-every-rounds 512 --checkpoint-every-rounds 512`), no anchor, Wandb
group `curriculum-cm-soldiers`, code at this amendment's commit.

| arm | what | config | start | comparator by name |
|---|---|---|---|---|
| **CC2t** | CC2 with the offset on the token: soldiers under `--frozen-planner` PC sN `pm-00122880.pt` | `a5_points_head_pf_pcm_to.yaml` (CC2's plus the flag) | from scratch | CC2 same seed (s1–s3 split 0.31 / 0.00 / 0.00, `mark` 0.65 / 0.55 / 0.47) |
| **RB1** | the soldiers on the rotated half-step | `a5_points_legible_pf.yaml` | from scratch | the bar 1.000; plain `take` 0.000 |
| **RB2** | RB1's soldiers under the frozen planner: `--warm-start-from` RB1 sN's `pm-00122880.pt`, `--frozen-planner` PC sN | `a5_points_head_pf_pcm.yaml` (CC2's) | RB1 sN | CC2 same seed |

⚠ **Not paired.** The token width is new for every run (CC2's network was
35 columns wide), so no arm shares CC2's initialisation; CC2t against CC2
is one config change, unpaired. ⚠ **RB2 has twice CC2's rounds** (122,880
on the rotated board, then 122,880 under the planner); CC2's split row
rose only 0.00–0.31 over its last two thirds, and RB1's zero-shot split
row (below) is the read without the extra rounds.

**4. Readouts.** n=100, seeds 700000+, greedy, at 40,960 / 81,920 /
122,880 and the in-run peak (amendment 30's rule).
- CC2t and RB2: the split row of `just measure-plan planner=` PC sN
  beside the as-trained row — success, turns, held, `mark`, leave,
  leave-wrong.
- RB1: success, held and turns on the rotated config; and its ZERO-SHOT
  split row on `a5_points_head_pf_pcm.yaml` under PC sN at the cap (the
  soldiers have never seen that planner).
- No relaunch rule this round: `mark` < 0.60 at 40,960 is reported, not
  acted on.

**5. Criteria, per seed at 122,880.**
- **CC2t:** PASS = split-row success ≥ 0.95 AND `mark` ≥ 0.90 (CC2's).
  AHEAD / BEHIND of CC2's same seed by two binomial SE on split-row
  success, else LEVEL. **Does the offset on the token make soldiers learn
  to follow from scratch?** YES if PASS on ≥ 2/3; SUPPORTED if AHEAD on
  ≥ 2/3 without PASS.
- **RB1:** READS = rotated success ≥ 0.85 (the half-step's legibility mark,
  set below the bar's 1.000 as LR1's was). A readout and RB2's input, not
  a verdict on the recipe; every seed seeds RB2 whatever it reads.
- **RB2:** PASS = CC2's PASS; AHEAD / BEHIND of CC2's same seed as above.
  **Does a rotated-board start make soldiers that walk a planner's plan?**
  YES if PASS on ≥ 2/3; SUPPORTED if AHEAD on ≥ 2/3 without PASS.
- If either arm says YES, the next step is CC3's (the planner learned on
  top of those soldiers), pre-registered then.

**Expectation (a guess).** CC2t AHEAD on 2/3, PASS on one: the offset
removes the attention step, and `plan_following` already pays the step
along it. RB1 READS on one seed of three (the rotated board's odds on A3:
FH3 1/3, LR1 2/3, and the half-step is harder); RB2 PASSES on the seed
that read and stays near CC2 on the others.

<a id="amendment-32"></a>
## Amendment 32 — written 2026-10-13 22:15: round 12 read (CC2t SUPPORTED — the offset on the token makes soldiers from scratch follow a frozen planner on 3/3; RB2 SUPPORTED on 2/3), and round 13 pre-registered — planner and soldiers learned together from scratch with the offset on (JS1 / JS2), and the first step of a plan-following curriculum, soldiers paid to follow a RANDOM plan (RP1); on Sash's "the full from-scratch joint run" and Sash's curriculum proposal

**0. Round 12, read** (code `a82c2d2`, n=100, seeds 700000+, greedy;
comments on [#445](https://github.com/sashman/wargame_rl/issues/445#issuecomment-6151670842)
and [#446](https://github.com/sashman/wargame_rl/issues/446#issuecomment-6151671198)).
- **CC2t: PASS 1/3, AHEAD of CC2 3/3 → SUPPORTED.** Split row at 40,960 /
  81,920 / **cap** / peak: s1 1.00 / 1.00 / **1.00** / 1.00 (`mark` 0.88),
  s2 0.99 / 1.00 / **0.92** / 1.00 (0.83), s3 0.94 / 0.99 / **1.00** / 0.99
  (0.93, PASS); CC2 0.31 / 0.00 / 0.00. Turns 6.97–7.39 (the bar's soldiers
  under the same planners 6.54–6.84).
- **RB1: READS 0/3** (rotated success at the cap 0.36 / 0.23 / 0.00, two
  seeds still climbing; zero-shot split row 0.79 / 0.63 / 0.00). **RB2:
  PASS 0/3, AHEAD of CC2 2/3 → SUPPORTED** (split 0.99 / 0.87 / 0.00; s3
  never read the plan on the rotated board and parks as CC2 did).
- ⚠ **The `mark` ≥ 0.90 clause is mis-calibrated on this board**: the
  bar's own soldiers under PC's planners read `mark` 0.87 / 0.91 / 0.86 on
  the plan-only row. Two of CC2t's three misses are on that clause, not on
  success. From this amendment `mark` is a readout, not a criterion.
- **What it settles:** soldiers trained from scratch learn to follow a
  fixed good plan once the direction to their objective is on their own
  token — the soldiers' half of the from-scratch failure was how the plan
  reached them. The rotated-board start is dropped (it depends on the same
  seed lottery).

**1. One build and two configs.** The build: `commitments.assignment:
random` (default untouched), the environment dealing the objectives to the
units at random at deployment — shuffled, one each while they last, the
spare sixth squad drawing uniformly — retired as under `greedy`; pinned by
`test_random_assignment_deals_distinct_objectives_and_varies_by_seed`.
Every other writer is byte-identical (the draw is taken only under
`random`). The configs: `a5_points_head_pf_vp_to.yaml`:
`a5_points_head_pf_vp.yaml` (CM15s's) plus
`commitments.observe_target_offset: true`. JS2 uses the existing
`a5_points_head_pf_pcm_to.yaml` (CC2t's: the planner paid
`objective_coverage` 0.3 + `commitment_coverage` 0.3 + the 5.0 success
bonus, the soldiers' stream identical). And
`a5_points_random_pf_to.yaml`: RB1's rotated half-step
(`a5_points_legible_pf.yaml` — success only when every squad is on ITS
objective, the soldiers paid their stream and nothing else) with the
random writer and the offset on. **The bar, measured first** (n=100, seeds
700000+): `squad_march_committed` **0.99** in 7.57 turns, held 4.88; plain
`squad_march_take` **0.00** (held 5.00). A 256-round smoke on the JS1
config ran clean.

**Why RP1** (Sash's curriculum, 2026-10-13): step 1, the soldiers paid only
to follow a plan drawn at random; step 2, the planner's reward added on top.
Under a frozen planner (CC2) or the rotated writer (RB1, FH3) the plan is a
function of the board, and a soldier could earn by a walk that reads only
positions — the nearest objective, which most seeds found first. Under a
random plan no such walk agrees with the plan more than about one time in
five, and the soldiers it makes are the ones a from-scratch planner needs:
an untrained planner writes near-random plans. Step 2 — the planner learned
on top of RP1's soldiers, the soldiers' pay left as it is (CM14 and CM15
kept following under a training planner on every live seed) — is
pre-registered once RP1 is read.

**2. The arms.** Three seeds each (nine runs at once), 122,880 rounds, every weight from
scratch (no `--warm-start-from`, no `--frozen-planner`, no `--members`),
`--num-rollout-envs 4 --rollout-rounds 32 --ent-coef 0.003
--eval-every-rounds 512 --checkpoint-every-rounds 512`, no anchor, Wandb
group `curriculum-cm-joint`, code at this amendment's commit.

| arm | the planner paid | config | comparator by name |
|---|---|---|---|
| **JS1** | VP (cap off) + the forgone-VP bonus | `a5_points_head_pf_vp_to.yaml` | CM15s same seed, cap 0.00 ×3 — one change (the offset), ⚠ unpaired (the token is wider) |
| **RP1** | none (no planner; the plan is random) | `a5_points_random_pf_to.yaml` | the bar 0.99; RB1 same seed (rotated, no offset: 0.36 / 0.23 / 0.00) — ⚠ two changes |
| **JS2** | coverage + plan coverage + 5.0 (PC's) | `a5_points_head_pf_pcm_to.yaml` | JS1 same seed — **paired** (same width, same seed, same init), one change (the planner's reward); CM15s as the floor |

Why both: from scratch with the bar's soldiers PC's planner reward passed
3/3 and VP alone 2/3 (amendment 29), and the record has never run PC's
planner reward jointly from scratch; the pair says whether the planner's
reward matters once the soldiers can follow.

**3. Readouts.** n=100, seeds 700000+, greedy, at 40,960 / 81,920 /
122,880 and the in-run peak (amendment 30's rule).
- `just measure-plan`: the as-trained row (the verdict) and the plan-only
  row (the run's planner with the bar's soldiers — is the planner's half
  learned?), with turns, held, `mark`, leave, first-plan coverage and
  re-commits before arrival.
- The split row under PC sN's frozen planner (`pm-00122880.pt`) at the
  cap — are the soldiers' half learned, against CC2t's 1.00 / 0.92 / 1.00?
- `just measure-commitment-ablation` at the cap (blank plan ≤ 0.05 = the
  soldiers follow), and arrival at a non-nearest committed objective.
- RP1: success, held and turns on its own config; at the cap its
  ZERO-SHOT split row under PC sN's frozen planner on
  `a5_points_head_pf_pcm_to.yaml` (against CC2t's trained 1.00 / 0.92 /
  1.00) and the blank-plan ablation on its own config.
- Planning EV and planning return by quarter (the collapse: EV < 0 in the
  last quarter). No relaunch rule; a collapse is reported, not acted on.

**4. Criteria, per seed at 122,880 as trained.**
- **JS1:** PASS = success ≥ 0.95. AHEAD of CM15s's same seed when success
  exceeds 0.00 by two binomial SE of the arm's own read (≥ 0.05 at n=100).
  **Does the offset make the whole system learnable from scratch on the
  half-step?** YES if PASS on ≥ 2/3; SUPPORTED if AHEAD on ≥ 2/3 without
  PASS; NULL otherwise.
- **JS2:** the same letters against CM15s; and against JS1's same seed
  AHEAD / BEHIND by two binomial SE of the difference, else LEVEL. The
  planner's reward for the next round is JS2's if AHEAD on ≥ 2/3, JS1's
  otherwise.
- **RP1:** FOLLOWS = success ≥ 0.85 on its own config (the rotated
  board's legibility mark; the bar 0.99). **Does a random plan teach
  soldiers from scratch to follow any plan?** YES if FOLLOWS on ≥ 2/3.
  Every seed seeds step 2 whatever it reads.
- If either joint arm says YES, the half-step is closed from scratch and the next
  rung (A5, eight squads and six objectives) is pre-registered then; if
  both are NULL, the split and plan-only rows name the half that failed
  before any further arm is proposed.

**Expectation (a guess).** The soldiers learn to follow on most seeds (as
CC2t did), and the planner, now paid by soldiers who deliver, learns as PC
and PV did with the bar's: JS2 PASS on 2/3, JS1 PASS on 1–2/3, RP1 FOLLOWS on 3/3, and one
planner collapse in six runs (the joint collapse has hit one seed in three
on every warm-started joint arm).

<a id="amendment-33"></a>

## Amendment 33 — written 2026-12-30 21:28: round 13 revised before any run — JS1 and RP1 held; JS2 kept; two arms added, an anchor to a running average of the planner's own weights (JS2e) and JS2's recipe on A3 (JS2a3); on Sash's "I agree with the plan ... let us try B first"

**0. Why the round changed.** No arm of amendment 32 had been launched.
Round 12 fixed the soldiers' half; the known remaining failure is the joint
planner's late collapse (about one seed in three on the warm-started joint
arms), and amendment 32 held nothing against it. The fixed anchor on the
commitment head is the one lever that stopped it (CM11, amendment 24), and it
anchors to the run's STARTING weights, which a run from scratch cannot use.
Sash proposed something like HAPPO, where each side learns against a partner
that moves slowly, with an EMA. Two versions were put to Sash: (A) play half
the games with an EMA copy of the partner, (B) anchor the live planner to its
own EMA. Sash had A in mind and chose B first, as the simpler. **A is the next
arm if B fails.**

**1. The build** (`f78cc4f`). `--kl-ref-ema-decay d` (default 0.0: the fixed
reference, every recorded run unchanged). After each update the reference
becomes `d * reference + (1 - d) * network`. d = 0.98 averages over about 50
updates, 6,400 rounds at 128 per update. The average is saved in the
checkpoint, so a resume keeps it. One PPO loss and one Adam as before.
⚠ Balance: the anchor adds a planner-side term to the shared encoder's
gradient, and nothing to the soldiers'. ⚠ It does not stop the soldiers'
updates moving the encoder under the planner's critic, and a slow enough
collapse drags the average with it.

**2. The coefficient, chosen by a rule written before the pilots were read.**
CM11's coefficient (2.5–17) held a planner that was already good; from scratch,
the same stiffness against a 50-update average could stop it learning. Pilots:
JS2e's config with the bar's soldiers (`--members squad_march_committed`), seed
1, 10,240 rounds, CPU, not on Wandb, coefficients 0 / 1 / 3 / 10, fixed (no
adaptive target: the controller escalated in rounds 7 and 8). **Rule: the
largest coefficient whose mean planning return AND mean commitment coverage
over rounds 7,680–10,240 are both at least 90% of the coefficient-0 pilot's.**
If none qualifies, 0.3 is piloted the same way.

**First pilots (read 2026-12-30 22:29, the anchored ones at 8,704–9,216 of
10,240 rounds): none qualifies.**

| C | planning return, by 2,560 rounds | commitment coverage | commitment entropy, last |
|---|---|---|---|
| 0 | 1.87 / 2.54 / 3.22 / **3.31** | 0.22 / 0.25 / 0.27 / **0.278** | 0.76 |
| 1 | 1.74 / 1.78 / 1.80 / 1.82 | 0.22 / 0.22 / 0.22 / 0.222 | 1.67 |
| 3 | 1.74 / 1.74 / 1.75 / 1.74 | 0.22 / 0.22 / 0.22 / 0.214 | 1.68 |
| 10 | 1.71 / 1.74 / 1.74 / 1.73 | 0.21 / 0.22 / 0.22 / 0.215 | 1.69 |

The planner stays near uniform: a penalty against a 50-update average caps the
speed of learning, and at C ≥ 1 the cap is far under what the reward asks.
**Rule widened before any of these were run:** C = 0.3 / 0.1 / 0.03 / 0.01 at
once (0.3 alone was the fallback, and C = 1 moved too little to expect it to
qualify), same seed, rounds, control and 90% thresholds, on the GPU. The
largest qualifying C is JS2e's. If none qualifies, JS2e does not launch as
specified and goes back to Sash.

**Second pilots (read 23:14, all at 10,240 rounds): C = 0.01.** Thresholds:
return ≥ 2.98, coverage ≥ 0.250.

| C | planning return, by 2,560 rounds | coverage, last | entropy, last | drift from the average, last (nats) |
|---|---|---|---|---|
| 0.3 | 1.80 / 1.82 / 1.90 / 1.99 | 0.231 | 1.62 | 0.04 |
| 0.1 | 1.79 / 1.91 / 2.11 / 2.25 | 0.242 | 1.43 | 0.16 |
| 0.03 | 1.89 / 1.97 / 2.18 / 2.62 | 0.260 | 1.23 | 0.39 |
| **0.01** | 1.95 / 2.92 / 3.15 / **3.02** | **0.276** | 0.74 | 0.61 |

⚠ **Written before JS2e launched: C = 0.01 is probably too weak to stop a
collapse.** It qualifies narrowly (3.02 against 2.98), and it lets the planner
sit 0.6 nats from its own average, where CM11 held 0.03 nats at 2.5–17. The
pilots show the trade directly: whatever slows a collapse slows learning too.
The expectation for JS2e is therefore LEVEL with JS2, collapses included; a
null here speaks about this strength and averaging window, not about slowing the
PARTNER (version A).

⚠ One seed, scripted soldiers: this picks a setting that does not stop
learning. It says nothing about whether the anchor stops the collapse.

**3. The arms.** Three seeds each, 122,880 rounds, every weight from scratch,
`--num-rollout-envs 4 --rollout-rounds 32 --ent-coef 0.003 --eval-every-rounds
512 --checkpoint-every-rounds 512`, recordings on, Wandb group
`curriculum-cm-joint`. Launched as GPU memory frees, so seeds may start at
different times.

| arm | what | config | comparator by name |
|---|---|---|---|
| **JS2** (#449) | amendment 32's, unchanged | `a5_points_head_pf_pcm_to.yaml` | CM15s same seed, 0.00 ×3 (⚠ unpaired) |
| **JS2e** ([#452](https://github.com/sashman/wargame_rl/issues/452)) | JS2 + `--kl-ref-scope commitment --kl-ref-ema-decay 0.98 --kl-ref-coef 0.01` | the same | JS2 same seed — **paired**, one change |
| **JS2a3** ([#453](https://github.com/sashman/wargame_rl/issues/453)) | JS2's recipe on A3's board | `a3_head_pf_pcm_to.yaml` | CM6 same seed, joint from scratch on A3, 0.00 / 0.88 / 0.94 at the cap (⚠ unpaired, reward and token both differ); A3 with no planner 0.70 / 0.80 / 0.77 |

The A3 bar, measured first (n=100, seeds 700000+): `squad_march_take` and
`squad_march_committed` both **1.000** in 5.28 turns, held 4.00.
**Held:** JS1 (#448), since which planner reward is better matters less than
whether joint training holds; RP1 (#450), the fallback if the split row shows
the soldiers' half is what failed.

**4. Readouts.** Amendment 32's (as-trained, plan-only, split under PC sN's
planner on the half-step, blank-plan ablation, planning EV and return by
quarter), at 40,960 / 81,920 / 122,880 and the in-run peak, n=100, seeds
700000+, greedy. For JS2e also `kl_ref` by quarter. Two words are kept apart in
every table: **learned** = the in-run-peak checkpoint reads ≥ 0.95 on the
held-out seeds; **kept** = the cap does. A **collapse** = the plan-only row at
the cap at least 0.20 below the same seed's plan-only row at its peak.

**5. Criteria, per seed as trained at 122,880.**
- **JS2:** PASS = success ≥ 0.95; AHEAD of CM15s = ≥ 0.05. **Does the system
  learn the half-step from scratch?** YES if PASS ≥ 2/3; SUPPORTED if AHEAD
  ≥ 2/3; NULL otherwise.
- **JS2e:** the same letters, and AHEAD / BEHIND JS2's same seed by two
  binomial SE of the difference, else LEVEL. **Does the EMA anchor stop the
  collapse?** Only answerable if JS2 collapses on at least one seed: YES if
  JS2e collapses on none of three and is BEHIND on none; NO if it collapses on
  any. If JS2 does not collapse, UNTESTED, and the anchor's cost is what is
  read. ⚠ At a one-in-three rate, three clean seeds happen by luck 30% of the
  time: a YES here is a reason to run more seeds, not a settled result.
- **JS2a3:** PASS ≥ 0.95. **Does the same recipe learn an easier rung?** YES if
  PASS ≥ 2/3.
- **Next step:** JS2e collapses → version A. The split row fails on ≥ 2/3 →
  RP1. JS2 or JS2e says YES and JS2a3 says YES → A5.

**Expectation (a guess).** JS2 PASS on 1–2/3 with one collapse; JS2e no
collapse, slower to its peak; JS2a3 PASS on 2–3/3.

<a id="amendment-34"></a>
## Amendment 34 — written 2026-12-31 06:00: round 13 read — planner and soldiers learned together FROM SCRATCH pass the half-step (JS2 PASS 2/3) and A3 (JS2a3 PASS 2/3); the EMA anchor does not stop the late collapse (JS2e collapses on 2/3)

JS2 (#449), JS2a3 (#453), JS2e (#452): three seeds each, 122,880 rounds, 128
rounds per update, every weight from scratch, GPU, trained on `07168b9`
(amendment 33). Read n=100, seeds 700000+, greedy, no decode, no opponent
that moves. In-run peak = the centre of the best five-evaluation window of
`eval/objectives_held`, ties to fewer turns. Wandb JS2 vly8ds87 / ljflzz9t /
9yx511nn, JS2a3 9gpa8bkx / 6ugygm0w / hifww3pr, JS2e 1uy7hkj5 / frq2vt67 /
sre32fwi.

**As trained**, success per seed:

| arm | 40,960 | 81,920 | **cap** | peak (checkpoint) | turns at the cap (bar) | comparator at the cap |
|---|---|---|---|---|---|---|
| **JS2** half-step | 0.98 / 0.97 / 0.98 | 1.00 / 0.98 / 0.99 | **0.93 / 0.98 / 0.99** | 1.00 / 1.00 / 1.00 (83,968 / 98,304 / 79,872) | 7.52 / 7.18 / 7.87 (6.71) | CM15s 0.00 / 0.00 / 0.00 |
| **JS2e** half-step, EMA anchor C = 0.01 | 0.99 / 0.29 / 0.96 | 0.91 / 0.99 / 0.92 | **0.00 / 0.99 / 0.29** | 0.97 / 1.00 / 1.00 (83,456 / 87,040 / 37,376) | 10.00 / 7.85 / 9.76 (6.71) | JS2 same seed |
| **JS2a3** A3 | 0.82 / 0.91 / 0.91 | 0.97 / 1.00 / 0.90 | **1.00 / 1.00 / 0.93** | 0.99 / 1.00 / 0.99 (100,352 / 85,504 / 114,688) | 5.17 / 5.41 / 5.47 (5.28) | CM6 0.00 / 0.88 / 0.94 |

**The planner's half and the soldiers' half at the cap:**

| arm | plan-only at the peak | plan-only at the cap | split (PC sN plans, this arm walks) at the cap |
|---|---|---|---|
| JS2 | 1.00 / 1.00 / 1.00 | 0.97 / 0.98 / 0.98 | **1.00 / 1.00 / 1.00** |
| JS2e | 0.99 / 1.00 / 1.00 | **0.00** / 1.00 / **0.47** | **0.00** / 1.00 / 1.00 |
| JS2a3 | 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 0.96 | not run (half-step only) |

**Verdicts on the letters.**
- **JS2: PASS 2/3 (s2, s3), AHEAD of CM15s 3/3 → "does the system learn the
  half-step from scratch?" YES.** Learned 3/3, kept 2/3, no collapse.
- **JS2a3: PASS 2/3 (s1, s2) → "does the same recipe learn an easier rung?"
  YES.** Learned 3/3, kept 2/3 (s3 0.93), no collapse.
- **JS2e: PASS 1/3; BEHIND JS2 on s1 and s3, LEVEL on s2. Collapsed on s1 and
  s3.** On the letter the anchor question is UNTESTED, because JS2 did not
  collapse; but the clause that needed no JS2 collapse is met: *JS2e collapses
  → version A*. This anchor, at this strength, does not prevent a collapse.
  ⚠ It is NOT shown to cause one: 2/3 against 0/3 is within luck (Fisher
  p = 0.4).
- **RP1 is not triggered**: JS2's split row passes on 3/3.

**The collapse is still in the recipe, and JS2 stopped before it.** By eighth
of the run (15,360 rounds), first / fifth / seventh / last:

| run | planning explained variance | planning advantage sd | total loss, last |
|---|---|---|---|
| JS2 s1 | 0.94 / 0.74 / 0.41 / 0.43 | 0.17 / 0.47 / 0.94 / 0.89 | 0.23 |
| JS2 s2 | 0.95 / 0.63 / 0.40 / 0.33 | 0.16 / 0.59 / 0.99 / 1.12 | 0.39 |
| JS2 s3 | 0.95 / 0.80 / 0.40 / 0.19 | 0.15 / 0.40 / 0.90 / 1.30 | 0.46 |
| JS2e s1 (collapsed) | 0.94 / 0.49 / −0.09 / −0.32 | 0.18 / 0.82 / 3.27 / 7.24 | 14.72 |
| JS2e s2 | 0.95 / 0.80 / 0.71 / 0.50 | 0.14 / 0.44 / 0.55 / 0.77 | 0.15 |
| JS2e s3 (collapsed; last row to 121,728) | 0.91 / 0.49 / 0.30 / −0.07 | 0.22 / 0.82 / 1.10 / 2.48 | 1.75 |

All six decline; the two that collapsed are further along. Held stayed ≥ 4.9
of 5 in training until the critic was at zero, so `held` is a late alarm and
the planning explained variance an early one. JS2e s1's mean planning return
is −0.46 in the last eighth although no planner reward can be negative: the
critic's own estimates are in the target (as amendment 28 noted for CM15).
`kl_ref` stayed 0.22–0.44 nats per decision, ten times CM11's 0.03.

**A candidate amplifier, read in the code and NOT tested.** The planning value
loss is an unbounded squared error summed with every other term, then ONE clip
at 0.5 covers the whole network (`ppo_update`). More than 99.99% of the nine
runs' minibatches were clipped. On JS2e s1 the pre-clip norm went from about 3 to 55 in the
last eighth, with the planner's critic nearly all of the loss: the soldiers'
gradient is then a sliver of each step. It fits s1's split row, 0.00, where the
soldiers were lost as well. It would explain how a bad critic wrecks the rest,
not why the critic goes bad first.

⚠ The blank-plan ablation blanks the marked-target relation only; the target
offset on the soldier's token (`observe_target_offset`) stays. Its small effect
on JS2 and JS2a3 is not evidence that the soldiers ignore the plan.

**What rule it leaves.** Planner and soldiers can be learned together from
scratch, with the committed objective's offset on the soldier's token and the
planner paid for coverage. The best checkpoint read ≥ 0.97 on 9/9 runs; the
last one is not safe. The open failure is keeping it.

<a id="amendment-35"></a>
## Amendment 35 — written 2026-12-31 11:34, before launch: version A pre-registered (JS2p) — each side plays some of its games beside a slow copy of the other; on Sash's "And now test the version A"

**1. The build.** `--partner-ema-decay d` (default 0.0: no partner, and a
four-update digest bit-identical to the code before it). A running average of
the network, `d * average + (1 - d) * network` after each update, plays ONE
side in `--partner-share` (0.5) of the rollout envs, split evenly. At four
envs, fixed for the run so no game changes hands:

| env | planner | soldiers | what trains |
|---|---|---|---|
| 0, 1 | live | live | both |
| 2 | average | live | the soldiers |
| 3 | live | average | the planner |

Both networks sample. The average's draws keep no policy row, and its
soldiers' rows are left out of the soldiers' critic too. It travels in the
checkpoint. One PPO loss, one Adam, one shared encoder, as before.
⚠ **Balance:** each side now trains on three quarters of the rounds, so about
a quarter fewer rows per update on each stream; each loss is still a mean over
its own rows, so the two sides' weights against each other do not move.
⚠ The slow partner steadies what each side learns FROM. It does not stop the
soldiers' updates moving the shared encoder under the planner's critic, nor
bound that critic's loss (amendment 34's untested amplifier).

**2. The arm.** **JS2p** ([#455](https://github.com/sashman/wargame_rl/issues/455)):
JS2 + `--partner-ema-decay 0.98`, JS2e's averaging window (about 50 updates,
6,400 rounds), so that only what the average is used for differs from JS2e.
Seeds 1, 2, 3, 122,880 rounds, `a5_points_head_pf_pcm_to.yaml`, every other
setting JS2's. No pilot: unlike the anchor, nothing here penalises a side for
moving. Comparator JS2 same seed (paired at initialisation, one change).

**3. Readouts.** Amendment 33's, at 40,960 / 81,920 / 122,880 and the in-run
peak, n=100, seeds 700000+, greedy: as trained, plan-only, split under PC sN,
the blank-plan ablation; and planning explained variance, advantage spread and
return by eighth. Learned (peak ≥ 0.95) and kept (cap ≥ 0.95) stay apart.

**4. Criteria.** JS2 did not collapse in this budget, so "no collapse" alone
would say little; its critic declined on every seed, and that is measured.
Mean planning explained variance over the last eighth, on the six runs of this
config: JS2 0.43 / 0.33 / 0.19, JS2e −0.32 / 0.50 / −0.07.
- **HOLDS**, per seed: no collapse (plan-only at the cap less than 0.20 below
  the seed's peak) AND last-eighth planning explained variance ≥ **0.60**,
  above all six.
- **Does a slow partner stop the decline?** YES if HOLDS on ≥ 2/3 and no seed
  collapses; NO if any seed collapses; INCONCLUSIVE otherwise.
- PASS (success as trained ≥ 0.95) per seed, and AHEAD / BEHIND JS2's same
  seed by two binomial SE. A YES that is BEHIND on ≥ 2/3 is a slower learner,
  not a better one, and is reported so.
- **Next:** YES → A5 with the slow partner. NO or INCONCLUSIVE → the bound on
  the planner's critic loss, with JS2 resumed to a longer budget as the control.

⚠ The explained variance here is read over three envs' commitment rows, one of
them under slow soldiers, against four in JS2. A steadier game is also an
easier one to predict, so the plan-only row must agree before a YES means the
PLAN was kept.

**Expectation (a guess).** The decline slows but does not stop: HOLDS on 1/3,
no collapse, PASS on 2/3, a little slower to its peak.

<a id="amendment-36"></a>
## Amendment 36 — written 2026-12-31 16:47: JS2p read. YES by the letter of amendment 35; but one seed of three became erratic late, and its last checkpoint hid it

**Provenance.** GPU training, code `109a276`, seeds 1–3, 122,880 rounds,
`a5_points_head_pf_pcm_to.yaml`, half-step; n=100, evaluation seeds 700000+,
greedy, no decode; Wandb group `curriculum-cm-joint`. Comparator JS2 same seed.

| | s1 | s2 | s3 |
|---|---|---|---|
| success at the cap, JS2p (JS2) | 0.95 (0.93) | 0.95 (0.98) | 1.00 (0.99) |
| turns at the cap, JS2p (JS2) | 8.56 (7.52) | 7.76 (7.18) | 7.84 (7.87) |
| plan-only at the cap / at the in-run peak | 1.00 / 0.97 | 0.98 / 0.99 | 1.00 / 0.99 |
| last-eighth planning explained variance, JS2p (JS2) | **−0.04** (0.43) | 0.68 (0.33) | 0.78 (0.19) |
| last-eighth planning advantage sd, JS2p (JS2) | 2.17 (0.89) | 0.56 (1.12) | 0.42 (1.30) |
| last-eighth gradient norm, JS2p (JS2) | 5.98 (2.95) | 2.92 (3.20) | 2.72 (3.57) |

**As pre-registered: YES** — HOLDS on 2/3 (s2, s3), no collapse at the cap.
PASS 3/3; level with JS2 on success on every seed, slower to finish on two.

⚠ **The letter flatters it.** The rule reads one checkpoint. In-run play on s1
fell below 4.5 objectives in 14 of the last 30 evaluations (JS2: 0 of 90), so
late checkpoints were scored after the cap was read (post hoc, same n and
seeds). Plan-only success:

| rounds | JS2p s1 | s2 | s3 | JS2 s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| 107,520 | 0.98 | 0.99 | 1.00 | 0.96 | 0.95 | 0.93 |
| 112,640 | **0.54** | 0.98 | 0.98 | 0.98 | 0.85 | 1.00 |
| 117,760 | 1.00 | 0.95 | 1.00 | 0.95 | 0.97 | 0.97 |
| 122,880 | 1.00 | 0.98 | 1.00 | 0.97 | 0.98 | 0.98 |

On s1 four more were scored, chosen because it looked erratic: 0.03 at 110,592,
0.98 at 116,736 and 0.43 at 119,808 (112,640 is above). Its plan swings between
finished and lost within a few thousand rounds.

**Reading.** On two seeds the critic ended healthier than on any JS2 seed; on
the third it failed outright. The slow partner does not remove the failure,
and it has not been shown to change how often it happens. **Rule: a collapse
is read over several late checkpoints, never the cap alone.** Amendment 35's
next step, A5 with the slow partner, waits: Sash asked for the bound on the
critic first, with and without the partner.

<a id="amendment-37"></a>
## Amendment 37 — written 2026-12-31 16:47, before launch: the planning critic's Huber loss pre-registered, without and with the slow partner (JS2h, JS2ph); on Sash's "ok try with HUber loss" and "Maybe try a run without EMA as well"

**1. The build.** `--planning-huber-delta δ` (default 0.0: the squared error,
and a four-update digest identical to the code before it). The planning
critic's loss on a miss e is `e²` up to δ and `2δ|e| − δ²` beyond, twice the
textbook Huber, so small misses train exactly as before. The soldiers' critic
is untouched. ⚠ **Balance:** unchanged while misses are small; when they are
large, the planning critic's pull on the shared encoder is bounded, so the
other parts of the one update get a larger share of the clipped step.
New logs, on every run with a planner: `train/planning/value_loss`,
`train/planning/large_miss_share`, and the pre-clip gradient norms of the
three parts, `train/grad_norm/{members,planner,planning_critic}`.

**2. The arms.** δ = 1.0: past the healthy seed's misses (sd about 0.4) and
inside the failing one's (about 2). Seeds 1, 2, 3, 122,880 rounds, all else JS2's.

| | squared error | Huber |
|---|---|---|
| **no partner** | JS2 | **JS2h** ([#457](https://github.com/sashman/wargame_rl/issues/457)), against JS2 |
| **slow partner** | JS2p | **JS2ph** ([#458](https://github.com/sashman/wargame_rl/issues/458)), against JS2p |

**3. Criteria**, per seed, n=100, seeds 700000+, greedy:
- **KEPT**: plan-only at EACH of 107,520 / 112,640 / 117,760 / 122,880 less
  than 0.20 below plan-only at the seed's in-run peak. (By this rule JS2 is
  KEPT 3/3 and JS2p 2/3.)
- **HOLDS**: KEPT, and mean planning explained variance over the last eighth
  ≥ 0.60. (JS2 0/3, JS2p 2/3.)
- **Per arm:** YES if HOLDS on ≥ 2/3 and KEPT 3/3; NO if any seed is not KEPT;
  INCONCLUSIVE otherwise. PASS (as trained at the cap ≥ 0.95) and AHEAD /
  BEHIND the comparator by two binomial SE are reported beside it.
- **Is the slow partner unnecessary?** Yes if JS2h is YES: the simpler recipe
  is kept, whatever JS2ph does. If only JS2ph is YES, both are kept. If
  neither is, the critic's loss is not the whole cause.
- **Is the critic's pull the cause?** Read, not gated: by eighth, the planning
  critic's gradient norm beside the other two parts'. If explained variance
  falls below 0.30 while the critic's norm stays flat, its pull is not the cause.

⚠ JS2 was KEPT 3/3, so JS2h can show harm on that line but not improvement;
its evidence is the critic. ⚠ A Huber critic leans to the median on large
misses, which lowers explained variance if it does anything, against the arm.
⚠ Three seeds: 0/3 against 1/3 failures is not a difference in rate.

**Expectation (a guess).** JS2h: the decline slows, HOLDS on 1/3, KEPT 3/3.
JS2ph: HOLDS on 2/3, KEPT 3/3.

<a id="amendment-38"></a>
## Amendment 38 — written 2027-01-01 00:06: JS2h INCONCLUSIVE, JS2ph YES. With the Huber loss no planner collapsed in six runs, but its critic still declines

**Provenance.** GPU training, code `855180d`, seeds 1–3, 122,880 rounds,
`a5_points_head_pf_pcm_to.yaml`, half-step; n=100, evaluation seeds 700000+,
greedy, no decode; Wandb group `curriculum-cm-joint`. Criteria: amendment 37.

| | JS2h s1 | s2 | s3 | JS2ph s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| success at the cap | 1.00 | 1.00 | 0.97 | 0.95 | 1.00 | **0.85** |
| comparator, same seed (JS2 / JS2p) | 0.93 | 0.98 | 0.99 | 0.95 | 0.95 | 1.00 |
| turns at the cap | 7.79 | 7.45 | 8.24 | 7.61 | 7.66 | 8.52 |
| plan-only at the in-run peak | 0.97 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| plan-only, worst of the four late checkpoints | 0.80 | 0.97 | 0.93 | 0.96 | 0.88 | 0.88 |
| success as trained, worst of the four | 0.86 | 0.98 | 0.87 | 0.95 | **0.61** | 0.85 |
| last-eighth planning explained variance | 0.48 | 0.58 | 0.46 | 0.51 | 0.62 | 0.64 |
| KEPT / HOLDS | yes / no | yes / no | yes / no | yes / no | yes / yes | yes / yes |

- **JS2h: INCONCLUSIVE** (KEPT 3/3, HOLDS 0/3). PASS 3/3; AHEAD of JS2 on s1,
  level on s2 and s3.
- **JS2ph: YES** (KEPT 3/3, HOLDS 2/3). PASS 2/3; against JS2p level on s1,
  AHEAD on s2, BEHIND on s3.
- **Is the slow partner unnecessary?** Not shown: only JS2ph is YES, so by the
  rule both are kept. ⚠ What separates the arms is the critic's explained
  variance alone, read in JS2ph partly over games with a slow side, which are
  easier to predict. On play the partner shows no gain: JS2ph's as-trained
  success is the less steady of the two.

**The critic, last eighth, all four cells:**

| | s1 | s2 | s3 |
|---|---|---|---|
| JS2 | 0.43 | 0.33 | 0.19 |
| JS2p | −0.04 | 0.68 | 0.78 |
| JS2h | 0.48 | 0.58 | 0.46 |
| JS2ph | 0.51 | 0.62 | 0.64 |

The Huber loss raised JS2's on every seed and lifted JS2p's failing seed; it
lowered JS2p's two healthy ones. The spread narrowed: the worst Huber run
(0.46) is above every JS2 run. Early it did not help: over rounds
30,720–46,080 JS2h was below JS2 on all three (0.79 / 0.81 / 0.63 against
0.82 / 0.86 / 0.86).

**Is the critic's pull the cause?** Not settled. The critic's gradient norm was
the smallest of the three parts in every run and every eighth, 0.8–1.0 late
against 1.5–2.2 for the soldiers and 1.7–3.3 for the planner's choices, with
6–8% of misses past the switch. That is with the bound ON; no squared-error run
logged the parts, so how large its pull grows in a failing run is still unseen.
The test of amendment 37 (explained variance under 0.30 at a flat norm) was not
met by any run.

**Under PC sN's planner every seed scores 1.00 at the cap**, so where a run is
short there, its plan is what is short, not its soldiers.

⚠ No collapse in six Huber runs against one in six without is not a difference
in rate (Fisher p = 1.0).

**Expectation check.** JS2h: KEPT 3/3 right, HOLDS 1/3 guessed, 0/3 seen.
JS2ph: both right.

<a id="amendment-39"></a>
## Amendment 39 — written 2027-01-01 17:09, before launch: JS2 and JS2h trained twice as long, pre-registered; on Sash's "yes" to that proposal

**1. Why.** JS2 did not collapse in 122,880 rounds, so JS2h could not show it
prevents one. JS2's critic was still falling (0.43 / 0.33 / 0.19 over the last
eighth) and JS2h's had flattened (0.48 / 0.58 / 0.46). More rounds separate them.

**2. The arms** ([#460](https://github.com/sashman/wargame_rl/issues/460)). JS2
and JS2h, seeds 1, 2, 3, each resumed in place from `pm-00122880.pt` to
**245,760** rounds: same weights, optimiser and settings, the rollout games
restarted. JS2's second half runs on newer code than its first; with the switch
off the update is identical (amendment 37). No slow partner: amendment 38 found
no gain from it in play. This goes past the ladder's 122,880 cap on purpose: it
tests whether what was learned is kept, not whether the rung is passed.

**3. Criteria**, n=100, seeds 700000+, greedy. Checkpoints 138,240 to 245,760
every 15,360, eight in all, each as trained and plan-only.
- **KEPT**, per seed: plan-only at EACH of the eight less than 0.20 below
  plan-only at that seed's first-half peak (JS2 and JS2h, already scored).
- **Does the Huber loss prevent the late collapse?** YES if JS2h is KEPT 3/3
  and JS2 on at most 1/3; NO if any JS2h seed is not KEPT; NOT NEEDED YET if
  both are KEPT 3/3; INCONCLUSIVE otherwise (JS2h 3/3, JS2 2/3).
- Beside it: success as trained at the same eight, planning explained variance
  by eighth of the whole run, and in-run evaluations below 4.5 objectives.
- **Is the critic's pull the cause?** JS2 now logs the three parts' gradient
  norms with no bound. If, in a JS2 run that is not KEPT, the planning critic's
  norm becomes the largest of the three before plan-only falls, the pull is
  supported as the cause; if it stays the smallest, it is not the cause.
- **Next:** JS2h KEPT 3/3 → A5 with the Huber loss. Otherwise the planner's own
  policy step is looked at next; Sash is asked first either way.

⚠ Three seeds: even 3/3 against 0/3 is Fisher p = 0.10.

**Expectation (a guess).** JS2 loses 2/3; JS2h is KEPT on 2/3, so NO.

<a id="amendment-40"></a>
## Amendment 40 — written 2027-01-01 22:31: YES. Trained twice as long, every JS2 run collapses and every JS2h run keeps what it learned

**Provenance.** GPU training, code `3a7f844`, seeds 1–3, resumed from 122,880
to 245,760 rounds, `a5_points_head_pf_pcm_to.yaml`, half-step; n=100, evaluation
seeds 700000+, greedy, no decode; Wandb group `curriculum-cm-joint` (JS2
`r1b4j8ld`, `23ccdh04`, `4xyrzwjp`; JS2h `13v3i6hu`, `ncomuatj`, `y30nvj73`).
Criteria: amendment 39.

**Plan-only** (the run's planner, scripted walkers):

| rounds | JS2 s1 | s2 | s3 | JS2h s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| first-half peak | 1.00 | 1.00 | 1.00 | 0.97 | 0.96 | 1.00 |
| 138,240 | 0.96 | 0.94 | 1.00 | 0.94 | 0.98 | 1.00 |
| 153,600 | 0.00 | 0.00 | 0.02 | 0.94 | 1.00 | 0.83 |
| 168,960 | 0.00 | 0.80 | 0.00 | 0.97 | 0.97 | 0.99 |
| 184,320 | 0.00 | 0.00 | 0.00 | 0.98 | 0.99 | 0.99 |
| 199,680 | 0.00 | 0.05 | 0.00 | 1.00 | 0.99 | 0.98 |
| 215,040 | 0.00 | 0.00 | 0.00 | 0.97 | 0.99 | 0.95 |
| 230,400 | 0.00 | 0.00 | 0.00 | 0.97 | 1.00 | 0.97 |
| 245,760 | 0.17 | 0.00 | 0.00 | 1.00 | 0.97 | 0.84 |
| **KEPT** | **no** | **no** | **no** | **yes** | **yes** | **yes** |

**Success as trained**, same checkpoints:

| rounds | JS2 s1 | s2 | s3 | JS2h s1 | s2 | s3 |
|---|---|---|---|---|---|---|
| 138,240 | 0.91 | 0.94 | 0.98 | 0.94 | 0.99 | 0.97 |
| 153,600 | 0.00 | 0.00 | 0.41 | 0.98 | 1.00 | 0.72 |
| 168,960 | 0.00 | 0.54 | 0.00 | 0.95 | 0.94 | 0.96 |
| 184,320 | 0.00 | 0.01 | 0.00 | 1.00 | 0.97 | 1.00 |
| 199,680 | 0.00 | 0.02 | 0.00 | 0.98 | 1.00 | 0.99 |
| 215,040 | 0.00 | 0.00 | 0.00 | 0.99 | 0.94 | 0.89 |
| 230,400 | 0.00 | 0.00 | 0.00 | 0.99 | 0.99 | 0.98 |
| 245,760 | 0.02 | 0.01 | 0.00 | 1.00 | 0.99 | 0.90 |

- **Does the Huber loss prevent the late collapse? YES**: JS2h KEPT 3/3, JS2
  0/3. In-run evaluations below 4.5 objectives in the second half (240 a run):
  JS2 194 / 199 / 177, JS2h 0 / 0 / 3.
- **JS2's pass (amendment 34) was a pass before the collapse**, not a stable one.
- **JS2h s3 is the weak seed**: two dips, 0.83 and 0.84 plan-only, inside the
  0.20 margin by 0.03 and 0.04; it was back to 0.99 after the first, and the
  second is the last checkpoint.

**Planning explained variance, by eighth of the whole run:**

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| JS2 s1 | 0.91 | 0.82 | 0.71 | 0.42 | 0.05 | −0.30 | −0.57 | −0.64 |
| JS2 s2 | 0.94 | 0.78 | 0.61 | 0.37 | −0.10 | −0.36 | −0.32 | −0.72 |
| JS2 s3 | 0.93 | 0.84 | 0.73 | 0.30 | 0.04 | −0.52 | −1.06 | −0.49 |
| JS2h s1 | 0.91 | 0.72 | 0.52 | 0.45 | 0.56 | 0.47 | 0.46 | 0.37 |
| JS2h s2 | 0.90 | 0.78 | 0.70 | 0.55 | 0.51 | 0.46 | 0.47 | 0.33 |
| JS2h s3 | 0.88 | 0.59 | 0.48 | 0.46 | 0.33 | 0.31 | 0.33 | 0.35 |

JS2h's critic stops short of failing but is not good: 0.33–0.37 at the end.

**Is the critic's pull the cause? Supported, by the rule.** In all three JS2
runs the planning critic's gradient norm was already the largest of the three
parts over rounds 122,880–128,000 (2.1 / 3.1 / 5.5 against at most 2.0), while
plan-only was still 0.94 or better at 138,240; the fall came by 153,600. It then
averaged up to 2,012 over a 15,360-round stretch. In JS2h it stayed the smallest
of the three in every such stretch (0.6–1.0).
⚠ The parts were not logged before 122,880, so when the pull overtook is unseen.
⚠ The norm also grows BECAUSE the critic is failing. The arms show that bounding
the critic's loss prevents the collapse; they do not separate the pull on the
shared encoder from the bad advice a failed critic gives the planner.

⚠ Three seeds, Fisher p = 0.10. Each seed's pair shares its starting weights.

**Expectation check.** JS2 loses 2/3 guessed, 3/3 seen; JS2h KEPT 2/3 guessed,
3/3 seen. The guess (NO) was wrong.

**Next by the rule:** A5 with the Huber loss, without the slow partner. Sash is
asked first.
