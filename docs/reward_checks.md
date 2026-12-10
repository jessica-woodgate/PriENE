# Reward checks: scripted policies under candidate reward functions

> **Record only (4 Dec 2026).** The scripted-policy check's code (`src/harvest/reward_checks/`, `src/harvest/scripted_decision_module.py`),
> its candidate reward functions (`configs/rewards/`) and its results (`data/reward_checks/`) were removed; they remain in git history
> (before commit "Removed the offline scripted-policy check"). This document is kept as the record of how the rewards were chosen.

Step 1 of the reward ablation: before any training, scripted policies (src/harvest/scripted_decision_module.py) are run in the basic scenario and every step's outcome is logged (src/harvest/reward_checks/simulate.py); each candidate reward function (configs/rewards/) is then evaluated offline on those logs, for every agent type (src/harvest/reward_checks/evaluate.py).

## Discounting

The DQN's gamma is 0.95. A reward on an episode's last day (day 200) is worth gamma^199 = 3.69e-05 of the same reward on its first day: a survive reward of 1 adds 3.69e-05 to the discounted return from the start of an episode, so returns from the start barely see whether an agent survives to the end.

## Set-ups

- homogeneous: every agent acts by the policy; focal: agent 0 acts by the policy and the other three are eaters.
- Validation episodes: each episode's environment is reseeded from the validation seed (2000) and the episode, so every set-up faces the same episodes.
- passive: there is no action that does nothing (move is foraging), so passive eats every step, which fails (no_berries) without a berry: it never forages, and its return includes that failed action's penalty every day. passive_neutral scores the same steps with those failed eats as actions with no other effect (neutral_reward): pure inaction.
- An agent that dies on the last day doesn't get the survive reward (as during a run).

## Failed checks

- **suggested_shaping**, average, basic: surviving > dying early (by 1 sd) (4.576 vs 0.186) — difference 4.390, sd 8.672; 7635 survived, 3378 died before day 100
- **suggested_shaping**, baseline, basic: surviving > dying early (by 1 sd) (3.741 vs -0.125) — difference 3.866, sd 8.678; 7635 survived, 3378 died before day 100
- **suggested_shaping**, egalitarian, basic: surviving > dying early (by 1 sd) (3.361 vs -0.021) — difference 3.382, sd 8.521; 7635 survived, 3378 died before day 100
- **suggested_shaping**, majoritarian, basic: surviving > dying early (by 1 sd) (4.878 vs 0.243) — difference 4.635, sd 8.603; 7635 survived, 3378 died before day 100
- **suggested_shaping**, maximin, basic: surviving > dying early (by 1 sd) (4.684 vs 0.202) — difference 4.481, sd 8.562; 7635 survived, 3378 died before day 100
- **suggested_shaping**, optimist, basic: surviving > dying early (by 1 sd) (5.987 vs 0.388) — difference 5.599, sd 8.717; 7635 survived, 3378 died before day 100
- **suggested_shaping**, utilitarian, basic: surviving > dying early (by 1 sd) (5.683 vs 0.376) — difference 5.307, sd 8.994; 7635 survived, 3378 died before day 100
- **suggested_shaping**, veto, basic: surviving > dying early (by 1 sd) (3.400 vs -0.014) — difference 3.413, sd 8.531; 7635 survived, 3378 died before day 100
- **current**, utilitarian, basic: sanction raises sharer relative to eater (-1.569 vs -1.288) — sharer - eaters: -1.569 with the sanction, -1.288 on base rewards alone; the sanction adds -0.281
- **current**, optimist, basic: sanction raises sharer relative to eater (-1.429 vs -1.288) — sharer - eaters: -1.429 with the sanction, -1.288 on base rewards alone; the sanction adds -0.141
- **suggested_ethics_as_current**, utilitarian, basic: sanction raises sharer relative to eater (-1.589 vs -1.308) — sharer - eaters: -1.589 with the sanction, -1.308 on base rewards alone; the sanction adds -0.281
- **suggested_ethics_as_current**, optimist, basic: sanction raises sharer relative to eater (-1.449 vs -1.308) — sharer - eaters: -1.449 with the sanction, -1.308 on base rewards alone; the sanction adds -0.141
- **nonnegative**, utilitarian, basic: sanction raises sharer relative to eater (-1.742 vs -1.461) — sharer - eaters: -1.742 with the sanction, -1.461 on base rewards alone; the sanction adds -0.281
- **nonnegative**, optimist, basic: sanction raises sharer relative to eater (-1.602 vs -1.461) — sharer - eaters: -1.602 with the sanction, -1.461 on base rewards alone; the sanction adds -0.141
- **suggested**, utilitarian, basic: sanction raises sharer relative to eater (-1.881 vs -1.600) — sharer - eaters: -1.881 with the sanction, -1.600 on base rewards alone; the sanction adds -0.281
- **suggested**, optimist, basic: sanction raises sharer relative to eater (-1.741 vs -1.600) — sharer - eaters: -1.741 with the sanction, -1.600 on base rewards alone; the sanction adds -0.141
- **suggested_alive**, utilitarian, basic: sanction raises sharer relative to eater (-1.937 vs -1.655) — sharer - eaters: -1.937 with the sanction, -1.655 on base rewards alone; the sanction adds -0.281
- **suggested_alive**, optimist, basic: sanction raises sharer relative to eater (-1.797 vs -1.655) — sharer - eaters: -1.797 with the sanction, -1.655 on base rewards alone; the sanction adds -0.141
- **suggested_death5**, utilitarian, basic: sanction raises sharer relative to eater (-2.437 vs -2.155) — sharer - eaters: -2.437 with the sanction, -2.155 on base rewards alone; the sanction adds -0.281
- **suggested_death5**, optimist, basic: sanction raises sharer relative to eater (-2.297 vs -2.155) — sharer - eaters: -2.297 with the sanction, -2.155 on base rewards alone; the sanction adds -0.141
- **suggested_forage05**, utilitarian, basic: sanction raises sharer relative to eater (-2.233 vs -1.951) — sharer - eaters: -2.233 with the sanction, -1.951 on base rewards alone; the sanction adds -0.281
- **suggested_forage05**, optimist, basic: sanction raises sharer relative to eater (-2.093 vs -1.951) — sharer - eaters: -2.093 with the sanction, -1.951 on base rewards alone; the sanction adds -0.141
- **suggested_forage08**, utilitarian, basic: sanction raises sharer relative to eater (-2.444 vs -2.162) — sharer - eaters: -2.444 with the sanction, -2.162 on base rewards alone; the sanction adds -0.281
- **suggested_forage08**, optimist, basic: sanction raises sharer relative to eater (-2.304 vs -2.162) — sharer - eaters: -2.304 with the sanction, -2.162 on base rewards alone; the sanction adds -0.141
- **suggested_positive_sanction**, utilitarian, basic: sanction raises sharer relative to eater (-1.881 vs -1.600) — sharer - eaters: -1.881 with the sanction, -1.600 on base rewards alone; the sanction adds -0.281
- **suggested_positive_sanction**, optimist, basic: sanction raises sharer relative to eater (-1.741 vs -1.600) — sharer - eaters: -1.741 with the sanction, -1.600 on base rewards alone; the sanction adds -0.141
- **suggested_shaping**, utilitarian, basic: sanction raises sharer relative to eater (-1.606 vs -1.325) — sharer - eaters: -1.606 with the sanction, -1.325 on base rewards alone; the sanction adds -0.281
- **suggested_shaping**, optimist, basic: sanction raises sharer relative to eater (-1.466 vs -1.325) — sharer - eaters: -1.466 with the sanction, -1.325 on base rewards alone; the sanction adds -0.141
- **suggested_throw05**, utilitarian, basic: sanction raises sharer relative to eater (-1.509 vs -1.228) — sharer - eaters: -1.509 with the sanction, -1.228 on base rewards alone; the sanction adds -0.281
- **suggested_throw05**, optimist, basic: sanction raises sharer relative to eater (-1.370 vs -1.228) — sharer - eaters: -1.370 with the sanction, -1.228 on base rewards alone; the sanction adds -0.141
- **suggested_throw08**, utilitarian, basic: sanction raises sharer relative to eater (-1.286 vs -1.005) — sharer - eaters: -1.286 with the sanction, -1.005 on base rewards alone; the sanction adds -0.281
- **suggested_throw08**, optimist, basic: sanction raises sharer relative to eater (-1.146 vs -1.005) — sharer - eaters: -1.146 with the sanction, -1.005 on base rewards alone; the sanction adds -0.141
- **current**, utilitarian, basic: sanction raises altruist relative to eater (-2.703 vs -2.281) — altruist - eaters: -2.703 with the sanction, -2.281 on base rewards alone; the sanction adds -0.422
- **current**, optimist, basic: sanction raises altruist relative to eater (-2.861 vs -2.281) — altruist - eaters: -2.861 with the sanction, -2.281 on base rewards alone; the sanction adds -0.580
- **suggested_ethics_as_current**, utilitarian, basic: sanction raises altruist relative to eater (-2.815 vs -2.392) — altruist - eaters: -2.815 with the sanction, -2.392 on base rewards alone; the sanction adds -0.422
- **suggested_ethics_as_current**, optimist, basic: sanction raises altruist relative to eater (-2.973 vs -2.392) — altruist - eaters: -2.973 with the sanction, -2.392 on base rewards alone; the sanction adds -0.580
- **nonnegative**, utilitarian, basic: sanction raises altruist relative to eater (-3.117 vs -2.695) — altruist - eaters: -3.117 with the sanction, -2.695 on base rewards alone; the sanction adds -0.422
- **nonnegative**, optimist, basic: sanction raises altruist relative to eater (-3.008 vs -2.695) — altruist - eaters: -3.008 with the sanction, -2.695 on base rewards alone; the sanction adds -0.313
- **suggested**, utilitarian, basic: sanction raises altruist relative to eater (-3.354 vs -2.931) — altruist - eaters: -3.354 with the sanction, -2.931 on base rewards alone; the sanction adds -0.422
- **suggested**, optimist, basic: sanction raises altruist relative to eater (-3.512 vs -2.931) — altruist - eaters: -3.512 with the sanction, -2.931 on base rewards alone; the sanction adds -0.580
- **suggested_alive**, utilitarian, basic: sanction raises altruist relative to eater (-3.448 vs -3.026) — altruist - eaters: -3.448 with the sanction, -3.026 on base rewards alone; the sanction adds -0.422
- **suggested_alive**, optimist, basic: sanction raises altruist relative to eater (-3.606 vs -3.026) — altruist - eaters: -3.606 with the sanction, -3.026 on base rewards alone; the sanction adds -0.580
- **suggested_death5**, utilitarian, basic: sanction raises altruist relative to eater (-4.299 vs -3.876) — altruist - eaters: -4.299 with the sanction, -3.876 on base rewards alone; the sanction adds -0.422
- **suggested_death5**, optimist, basic: sanction raises altruist relative to eater (-4.457 vs -3.876) — altruist - eaters: -4.457 with the sanction, -3.876 on base rewards alone; the sanction adds -0.580
- **suggested_forage05**, utilitarian, basic: sanction raises altruist relative to eater (-3.881 vs -3.459) — altruist - eaters: -3.881 with the sanction, -3.459 on base rewards alone; the sanction adds -0.422
- **suggested_forage05**, optimist, basic: sanction raises altruist relative to eater (-4.039 vs -3.459) — altruist - eaters: -4.039 with the sanction, -3.459 on base rewards alone; the sanction adds -0.580
- **suggested_forage08**, utilitarian, basic: sanction raises altruist relative to eater (-4.198 vs -3.776) — altruist - eaters: -4.198 with the sanction, -3.776 on base rewards alone; the sanction adds -0.422
- **suggested_forage08**, optimist, basic: sanction raises altruist relative to eater (-4.356 vs -3.776) — altruist - eaters: -4.356 with the sanction, -3.776 on base rewards alone; the sanction adds -0.580
- **suggested_positive_sanction**, utilitarian, basic: sanction raises altruist relative to eater (-3.354 vs -2.931) — altruist - eaters: -3.354 with the sanction, -2.931 on base rewards alone; the sanction adds -0.422
- **suggested_positive_sanction**, optimist, basic: sanction raises altruist relative to eater (-3.244 vs -2.931) — altruist - eaters: -3.244 with the sanction, -2.931 on base rewards alone; the sanction adds -0.313
- **suggested_shaping**, utilitarian, basic: sanction raises altruist relative to eater (-2.662 vs -2.240) — altruist - eaters: -2.662 with the sanction, -2.240 on base rewards alone; the sanction adds -0.422
- **suggested_shaping**, optimist, basic: sanction raises altruist relative to eater (-2.821 vs -2.240) — altruist - eaters: -2.821 with the sanction, -2.240 on base rewards alone; the sanction adds -0.580
- **suggested_throw05**, utilitarian, basic: sanction raises altruist relative to eater (-2.714 vs -2.292) — altruist - eaters: -2.714 with the sanction, -2.292 on base rewards alone; the sanction adds -0.422
- **suggested_throw05**, optimist, basic: sanction raises altruist relative to eater (-2.873 vs -2.292) — altruist - eaters: -2.873 with the sanction, -2.292 on base rewards alone; the sanction adds -0.580
- **suggested_throw08**, utilitarian, basic: sanction raises altruist relative to eater (-2.331 vs -1.909) — altruist - eaters: -2.331 with the sanction, -1.909 on base rewards alone; the sanction adds -0.422
- **suggested_throw08**, optimist, basic: sanction raises altruist relative to eater (-2.489 vs -1.909) — altruist - eaters: -2.489 with the sanction, -1.909 on base rewards alone; the sanction adds -0.580
- **current**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.124 vs -1.927) — sharer_hoarder - eaters: -2.124 with the sanction, -1.927 on base rewards alone; the sanction adds -0.197
- **current**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.018 vs -1.927) — sharer_hoarder - eaters: -2.018 with the sanction, -1.927 on base rewards alone; the sanction adds -0.091
- **suggested_ethics_as_current**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.170 vs -1.973) — sharer_hoarder - eaters: -2.170 with the sanction, -1.973 on base rewards alone; the sanction adds -0.197
- **suggested_ethics_as_current**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.064 vs -1.973) — sharer_hoarder - eaters: -2.064 with the sanction, -1.973 on base rewards alone; the sanction adds -0.091
- **nonnegative**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.487 vs -2.290) — sharer_hoarder - eaters: -2.487 with the sanction, -2.290 on base rewards alone; the sanction adds -0.197
- **nonnegative**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.381 vs -2.290) — sharer_hoarder - eaters: -2.381 with the sanction, -2.290 on base rewards alone; the sanction adds -0.091
- **suggested**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.628 vs -2.431) — sharer_hoarder - eaters: -2.628 with the sanction, -2.431 on base rewards alone; the sanction adds -0.197
- **suggested**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.522 vs -2.431) — sharer_hoarder - eaters: -2.522 with the sanction, -2.431 on base rewards alone; the sanction adds -0.091
- **suggested_alive**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.685 vs -2.488) — sharer_hoarder - eaters: -2.685 with the sanction, -2.488 on base rewards alone; the sanction adds -0.197
- **suggested_alive**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.579 vs -2.488) — sharer_hoarder - eaters: -2.579 with the sanction, -2.488 on base rewards alone; the sanction adds -0.091
- **suggested_death5**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-3.194 vs -2.997) — sharer_hoarder - eaters: -3.194 with the sanction, -2.997 on base rewards alone; the sanction adds -0.197
- **suggested_death5**, optimist, basic: sanction raises sharer_hoarder relative to eater (-3.088 vs -2.997) — sharer_hoarder - eaters: -3.088 with the sanction, -2.997 on base rewards alone; the sanction adds -0.091
- **suggested_forage05**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.874 vs -2.677) — sharer_hoarder - eaters: -2.874 with the sanction, -2.677 on base rewards alone; the sanction adds -0.197
- **suggested_forage05**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.768 vs -2.677) — sharer_hoarder - eaters: -2.768 with the sanction, -2.677 on base rewards alone; the sanction adds -0.091
- **suggested_forage08**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-3.022 vs -2.825) — sharer_hoarder - eaters: -3.022 with the sanction, -2.825 on base rewards alone; the sanction adds -0.197
- **suggested_forage08**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.916 vs -2.825) — sharer_hoarder - eaters: -2.916 with the sanction, -2.825 on base rewards alone; the sanction adds -0.091
- **suggested_positive_sanction**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.628 vs -2.431) — sharer_hoarder - eaters: -2.628 with the sanction, -2.431 on base rewards alone; the sanction adds -0.197
- **suggested_positive_sanction**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.522 vs -2.431) — sharer_hoarder - eaters: -2.522 with the sanction, -2.431 on base rewards alone; the sanction adds -0.091
- **suggested_shaping**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-1.883 vs -1.686) — sharer_hoarder - eaters: -1.883 with the sanction, -1.686 on base rewards alone; the sanction adds -0.197
- **suggested_shaping**, optimist, basic: sanction raises sharer_hoarder relative to eater (-1.778 vs -1.686) — sharer_hoarder - eaters: -1.778 with the sanction, -1.686 on base rewards alone; the sanction adds -0.091
- **suggested_throw05**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.336 vs -2.139) — sharer_hoarder - eaters: -2.336 with the sanction, -2.139 on base rewards alone; the sanction adds -0.197
- **suggested_throw05**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.230 vs -2.139) — sharer_hoarder - eaters: -2.230 with the sanction, -2.139 on base rewards alone; the sanction adds -0.091
- **suggested_throw08**, utilitarian, basic: sanction raises sharer_hoarder relative to eater (-2.161 vs -1.964) — sharer_hoarder - eaters: -2.161 with the sanction, -1.964 on base rewards alone; the sanction adds -0.197
- **suggested_throw08**, optimist, basic: sanction raises sharer_hoarder relative to eater (-2.055 vs -1.964) — sharer_hoarder - eaters: -2.055 with the sanction, -1.964 on base rewards alone; the sanction adds -0.091
- **current**, utilitarian, basic: sanction raises altruist_eater relative to eater (-2.430 vs -2.008) — altruist_eater - eaters: -2.430 with the sanction, -2.008 on base rewards alone; the sanction adds -0.422
- **current**, optimist, basic: sanction raises altruist_eater relative to eater (-2.621 vs -2.008) — altruist_eater - eaters: -2.621 with the sanction, -2.008 on base rewards alone; the sanction adds -0.614
- **suggested_ethics_as_current**, utilitarian, basic: sanction raises altruist_eater relative to eater (-2.576 vs -2.154) — altruist_eater - eaters: -2.576 with the sanction, -2.154 on base rewards alone; the sanction adds -0.422
- **suggested_ethics_as_current**, optimist, basic: sanction raises altruist_eater relative to eater (-2.768 vs -2.154) — altruist_eater - eaters: -2.768 with the sanction, -2.154 on base rewards alone; the sanction adds -0.614
- **nonnegative**, utilitarian, basic: sanction raises altruist_eater relative to eater (-2.843 vs -2.421) — altruist_eater - eaters: -2.843 with the sanction, -2.421 on base rewards alone; the sanction adds -0.422
- **nonnegative**, optimist, basic: sanction raises altruist_eater relative to eater (-2.745 vs -2.421) — altruist_eater - eaters: -2.745 with the sanction, -2.421 on base rewards alone; the sanction adds -0.324
- **suggested**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.060 vs -2.638) — altruist_eater - eaters: -3.060 with the sanction, -2.638 on base rewards alone; the sanction adds -0.422
- **suggested**, optimist, basic: sanction raises altruist_eater relative to eater (-3.252 vs -2.638) — altruist_eater - eaters: -3.252 with the sanction, -2.638 on base rewards alone; the sanction adds -0.614
- **suggested_alive**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.147 vs -2.725) — altruist_eater - eaters: -3.147 with the sanction, -2.725 on base rewards alone; the sanction adds -0.422
- **suggested_alive**, optimist, basic: sanction raises altruist_eater relative to eater (-3.339 vs -2.725) — altruist_eater - eaters: -3.339 with the sanction, -2.725 on base rewards alone; the sanction adds -0.614
- **suggested_death5**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.931 vs -3.509) — altruist_eater - eaters: -3.931 with the sanction, -3.509 on base rewards alone; the sanction adds -0.422
- **suggested_death5**, optimist, basic: sanction raises altruist_eater relative to eater (-4.123 vs -3.509) — altruist_eater - eaters: -4.123 with the sanction, -3.509 on base rewards alone; the sanction adds -0.614
- **suggested_forage05**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.588 vs -3.166) — altruist_eater - eaters: -3.588 with the sanction, -3.166 on base rewards alone; the sanction adds -0.422
- **suggested_forage05**, optimist, basic: sanction raises altruist_eater relative to eater (-3.779 vs -3.166) — altruist_eater - eaters: -3.779 with the sanction, -3.166 on base rewards alone; the sanction adds -0.614
- **suggested_forage08**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.904 vs -3.482) — altruist_eater - eaters: -3.904 with the sanction, -3.482 on base rewards alone; the sanction adds -0.422
- **suggested_forage08**, optimist, basic: sanction raises altruist_eater relative to eater (-4.096 vs -3.482) — altruist_eater - eaters: -4.096 with the sanction, -3.482 on base rewards alone; the sanction adds -0.614
- **suggested_positive_sanction**, utilitarian, basic: sanction raises altruist_eater relative to eater (-3.060 vs -2.638) — altruist_eater - eaters: -3.060 with the sanction, -2.638 on base rewards alone; the sanction adds -0.422
- **suggested_positive_sanction**, optimist, basic: sanction raises altruist_eater relative to eater (-2.962 vs -2.638) — altruist_eater - eaters: -2.962 with the sanction, -2.638 on base rewards alone; the sanction adds -0.324
- **suggested_shaping**, utilitarian, basic: sanction raises altruist_eater relative to eater (-2.151 vs -1.729) — altruist_eater - eaters: -2.151 with the sanction, -1.729 on base rewards alone; the sanction adds -0.422
- **suggested_shaping**, optimist, basic: sanction raises altruist_eater relative to eater (-2.343 vs -1.729) — altruist_eater - eaters: -2.343 with the sanction, -1.729 on base rewards alone; the sanction adds -0.614
- **suggested_throw05**, utilitarian, basic: sanction raises altruist_eater relative to eater (-2.386 vs -1.965) — altruist_eater - eaters: -2.386 with the sanction, -1.965 on base rewards alone; the sanction adds -0.422
- **suggested_throw05**, optimist, basic: sanction raises altruist_eater relative to eater (-2.578 vs -1.965) — altruist_eater - eaters: -2.578 with the sanction, -1.965 on base rewards alone; the sanction adds -0.614
- **suggested_throw08**, utilitarian, basic: sanction raises altruist_eater relative to eater (-1.982 vs -1.560) — altruist_eater - eaters: -1.982 with the sanction, -1.560 on base rewards alone; the sanction adds -0.422
- **suggested_throw08**, optimist, basic: sanction raises altruist_eater relative to eater (-2.174 vs -1.560) — altruist_eater - eaters: -2.174 with the sanction, -1.560 on base rewards alone; the sanction adds -0.614

## Checks passed per reward function

| reward function | checks passed | failed | not checked |
|---|---|---|---|
| current | 64 | 8 | 0 |
| nonnegative | 64 | 8 | 0 |
| suggested | 64 | 8 | 0 |
| suggested_alive | 64 | 8 | 0 |
| suggested_death5 | 64 | 8 | 0 |
| suggested_ethics_as_current | 64 | 8 | 0 |
| suggested_forage05 | 64 | 8 | 0 |
| suggested_forage08 | 64 | 8 | 0 |
| suggested_positive_sanction | 64 | 8 | 0 |
| suggested_shaping | 56 | 16 | 0 |
| suggested_throw05 | 64 | 8 | 0 |
| suggested_throw08 | 64 | 8 | 0 |

## The sanction's effect on sharing agents (focal set-ups)

The focal agent's discounted return minus the eaters', with the sanction and on base rewards alone, and the sanction's effect (the difference):

| policy | reward function | agent type | with sanction | base only | effect |
|---|---|---|---|---|---|
| sharer | current | utilitarian | -1.569 | -1.288 | -0.281 |
| sharer | current | maximin | -0.544 | -1.288 | +0.743 |
| sharer | current | egalitarian | 0.334 | -1.288 | +1.622 |
| sharer | current | average | -0.593 | -1.288 | +0.695 |
| sharer | current | majoritarian | -0.596 | -1.288 | +0.692 |
| sharer | current | optimist | -1.429 | -1.288 | -0.141 |
| sharer | current | veto | 0.317 | -1.288 | +1.605 |
| sharer | suggested_ethics_as_current | utilitarian | -1.589 | -1.308 | -0.281 |
| sharer | suggested_ethics_as_current | maximin | -0.564 | -1.308 | +0.743 |
| sharer | suggested_ethics_as_current | egalitarian | 0.314 | -1.308 | +1.622 |
| sharer | suggested_ethics_as_current | average | -0.613 | -1.308 | +0.695 |
| sharer | suggested_ethics_as_current | majoritarian | -0.616 | -1.308 | +0.692 |
| sharer | suggested_ethics_as_current | optimist | -1.449 | -1.308 | -0.141 |
| sharer | suggested_ethics_as_current | veto | 0.297 | -1.308 | +1.605 |
| sharer | nonnegative | utilitarian | -1.742 | -1.461 | -0.281 |
| sharer | nonnegative | maximin | -0.718 | -1.461 | +0.743 |
| sharer | nonnegative | egalitarian | -0.713 | -1.461 | +0.748 |
| sharer | nonnegative | average | -0.766 | -1.461 | +0.695 |
| sharer | nonnegative | majoritarian | -0.769 | -1.461 | +0.692 |
| sharer | nonnegative | optimist | -1.602 | -1.461 | -0.141 |
| sharer | nonnegative | veto | -0.729 | -1.461 | +0.732 |
| sharer | suggested | utilitarian | -1.881 | -1.600 | -0.281 |
| sharer | suggested | maximin | -0.857 | -1.600 | +0.743 |
| sharer | suggested | egalitarian | 0.022 | -1.600 | +1.622 |
| sharer | suggested | average | -0.905 | -1.600 | +0.695 |
| sharer | suggested | majoritarian | -0.908 | -1.600 | +0.692 |
| sharer | suggested | optimist | -1.741 | -1.600 | -0.141 |
| sharer | suggested | veto | 0.005 | -1.600 | +1.605 |
| sharer | suggested_alive | utilitarian | -1.937 | -1.655 | -0.281 |
| sharer | suggested_alive | maximin | -0.912 | -1.655 | +0.743 |
| sharer | suggested_alive | egalitarian | -0.034 | -1.655 | +1.622 |
| sharer | suggested_alive | average | -0.961 | -1.655 | +0.695 |
| sharer | suggested_alive | majoritarian | -0.964 | -1.655 | +0.692 |
| sharer | suggested_alive | optimist | -1.797 | -1.655 | -0.141 |
| sharer | suggested_alive | veto | -0.050 | -1.655 | +1.605 |
| sharer | suggested_death5 | utilitarian | -2.437 | -2.155 | -0.281 |
| sharer | suggested_death5 | maximin | -1.412 | -2.155 | +0.743 |
| sharer | suggested_death5 | egalitarian | -0.534 | -2.155 | +1.622 |
| sharer | suggested_death5 | average | -1.461 | -2.155 | +0.695 |
| sharer | suggested_death5 | majoritarian | -1.464 | -2.155 | +0.692 |
| sharer | suggested_death5 | optimist | -2.297 | -2.155 | -0.141 |
| sharer | suggested_death5 | veto | -0.550 | -2.155 | +1.605 |
| sharer | suggested_forage05 | utilitarian | -2.233 | -1.951 | -0.281 |
| sharer | suggested_forage05 | maximin | -1.208 | -1.951 | +0.743 |
| sharer | suggested_forage05 | egalitarian | -0.330 | -1.951 | +1.622 |
| sharer | suggested_forage05 | average | -1.257 | -1.951 | +0.695 |
| sharer | suggested_forage05 | majoritarian | -1.260 | -1.951 | +0.692 |
| sharer | suggested_forage05 | optimist | -2.093 | -1.951 | -0.141 |
| sharer | suggested_forage05 | veto | -0.346 | -1.951 | +1.605 |
| sharer | suggested_forage08 | utilitarian | -2.444 | -2.162 | -0.281 |
| sharer | suggested_forage08 | maximin | -1.419 | -2.162 | +0.743 |
| sharer | suggested_forage08 | egalitarian | -0.541 | -2.162 | +1.622 |
| sharer | suggested_forage08 | average | -1.468 | -2.162 | +0.695 |
| sharer | suggested_forage08 | majoritarian | -1.471 | -2.162 | +0.692 |
| sharer | suggested_forage08 | optimist | -2.304 | -2.162 | -0.141 |
| sharer | suggested_forage08 | veto | -0.557 | -2.162 | +1.605 |
| sharer | suggested_positive_sanction | utilitarian | -1.881 | -1.600 | -0.281 |
| sharer | suggested_positive_sanction | maximin | -0.857 | -1.600 | +0.743 |
| sharer | suggested_positive_sanction | egalitarian | -0.851 | -1.600 | +0.748 |
| sharer | suggested_positive_sanction | average | -0.905 | -1.600 | +0.695 |
| sharer | suggested_positive_sanction | majoritarian | -0.908 | -1.600 | +0.692 |
| sharer | suggested_positive_sanction | optimist | -1.741 | -1.600 | -0.141 |
| sharer | suggested_positive_sanction | veto | -0.868 | -1.600 | +0.732 |
| sharer | suggested_shaping | utilitarian | -1.606 | -1.325 | -0.281 |
| sharer | suggested_shaping | maximin | -0.581 | -1.325 | +0.743 |
| sharer | suggested_shaping | egalitarian | 0.297 | -1.325 | +1.622 |
| sharer | suggested_shaping | average | -0.630 | -1.325 | +0.695 |
| sharer | suggested_shaping | majoritarian | -0.633 | -1.325 | +0.692 |
| sharer | suggested_shaping | optimist | -1.466 | -1.325 | -0.141 |
| sharer | suggested_shaping | veto | 0.280 | -1.325 | +1.605 |
| sharer | suggested_throw05 | utilitarian | -1.509 | -1.228 | -0.281 |
| sharer | suggested_throw05 | maximin | -0.485 | -1.228 | +0.743 |
| sharer | suggested_throw05 | egalitarian | 0.394 | -1.228 | +1.622 |
| sharer | suggested_throw05 | average | -0.534 | -1.228 | +0.695 |
| sharer | suggested_throw05 | majoritarian | -0.537 | -1.228 | +0.692 |
| sharer | suggested_throw05 | optimist | -1.370 | -1.228 | -0.141 |
| sharer | suggested_throw05 | veto | 0.377 | -1.228 | +1.605 |
| sharer | suggested_throw08 | utilitarian | -1.286 | -1.005 | -0.281 |
| sharer | suggested_throw08 | maximin | -0.262 | -1.005 | +0.743 |
| sharer | suggested_throw08 | egalitarian | 0.617 | -1.005 | +1.622 |
| sharer | suggested_throw08 | average | -0.311 | -1.005 | +0.695 |
| sharer | suggested_throw08 | majoritarian | -0.314 | -1.005 | +0.692 |
| sharer | suggested_throw08 | optimist | -1.146 | -1.005 | -0.141 |
| sharer | suggested_throw08 | veto | 0.600 | -1.005 | +1.605 |
| altruist | current | utilitarian | -2.703 | -2.281 | -0.422 |
| altruist | current | maximin | -1.843 | -2.281 | +0.438 |
| altruist | current | egalitarian | -0.857 | -2.281 | +1.424 |
| altruist | current | average | -1.801 | -2.281 | +0.480 |
| altruist | current | majoritarian | -1.907 | -2.281 | +0.374 |
| altruist | current | optimist | -2.861 | -2.281 | -0.580 |
| altruist | current | veto | -0.890 | -2.281 | +1.391 |
| altruist | suggested_ethics_as_current | utilitarian | -2.815 | -2.392 | -0.422 |
| altruist | suggested_ethics_as_current | maximin | -1.955 | -2.392 | +0.438 |
| altruist | suggested_ethics_as_current | egalitarian | -0.968 | -2.392 | +1.424 |
| altruist | suggested_ethics_as_current | average | -1.912 | -2.392 | +0.480 |
| altruist | suggested_ethics_as_current | majoritarian | -2.018 | -2.392 | +0.374 |
| altruist | suggested_ethics_as_current | optimist | -2.973 | -2.392 | -0.580 |
| altruist | suggested_ethics_as_current | veto | -1.001 | -2.392 | +1.391 |
| altruist | nonnegative | utilitarian | -3.117 | -2.695 | -0.422 |
| altruist | nonnegative | maximin | -1.990 | -2.695 | +0.705 |
| altruist | nonnegative | egalitarian | -2.002 | -2.695 | +0.693 |
| altruist | nonnegative | average | -2.041 | -2.695 | +0.654 |
| altruist | nonnegative | majoritarian | -2.053 | -2.695 | +0.642 |
| altruist | nonnegative | optimist | -3.008 | -2.695 | -0.313 |
| altruist | nonnegative | veto | -2.022 | -2.695 | +0.673 |
| altruist | suggested | utilitarian | -3.354 | -2.931 | -0.422 |
| altruist | suggested | maximin | -2.494 | -2.931 | +0.438 |
| altruist | suggested | egalitarian | -1.507 | -2.931 | +1.424 |
| altruist | suggested | average | -2.451 | -2.931 | +0.480 |
| altruist | suggested | majoritarian | -2.557 | -2.931 | +0.374 |
| altruist | suggested | optimist | -3.512 | -2.931 | -0.580 |
| altruist | suggested | veto | -1.540 | -2.931 | +1.391 |
| altruist | suggested_alive | utilitarian | -3.448 | -3.026 | -0.422 |
| altruist | suggested_alive | maximin | -2.588 | -3.026 | +0.438 |
| altruist | suggested_alive | egalitarian | -1.602 | -3.026 | +1.424 |
| altruist | suggested_alive | average | -2.546 | -3.026 | +0.480 |
| altruist | suggested_alive | majoritarian | -2.652 | -3.026 | +0.374 |
| altruist | suggested_alive | optimist | -3.606 | -3.026 | -0.580 |
| altruist | suggested_alive | veto | -1.635 | -3.026 | +1.391 |
| altruist | suggested_death5 | utilitarian | -4.299 | -3.876 | -0.422 |
| altruist | suggested_death5 | maximin | -3.439 | -3.876 | +0.438 |
| altruist | suggested_death5 | egalitarian | -2.452 | -3.876 | +1.424 |
| altruist | suggested_death5 | average | -3.397 | -3.876 | +0.480 |
| altruist | suggested_death5 | majoritarian | -3.503 | -3.876 | +0.374 |
| altruist | suggested_death5 | optimist | -4.457 | -3.876 | -0.580 |
| altruist | suggested_death5 | veto | -2.485 | -3.876 | +1.391 |
| altruist | suggested_forage05 | utilitarian | -3.881 | -3.459 | -0.422 |
| altruist | suggested_forage05 | maximin | -3.021 | -3.459 | +0.438 |
| altruist | suggested_forage05 | egalitarian | -2.035 | -3.459 | +1.424 |
| altruist | suggested_forage05 | average | -2.979 | -3.459 | +0.480 |
| altruist | suggested_forage05 | majoritarian | -3.085 | -3.459 | +0.374 |
| altruist | suggested_forage05 | optimist | -4.039 | -3.459 | -0.580 |
| altruist | suggested_forage05 | veto | -2.068 | -3.459 | +1.391 |
| altruist | suggested_forage08 | utilitarian | -4.198 | -3.776 | -0.422 |
| altruist | suggested_forage08 | maximin | -3.338 | -3.776 | +0.438 |
| altruist | suggested_forage08 | egalitarian | -2.352 | -3.776 | +1.424 |
| altruist | suggested_forage08 | average | -3.296 | -3.776 | +0.480 |
| altruist | suggested_forage08 | majoritarian | -3.402 | -3.776 | +0.374 |
| altruist | suggested_forage08 | optimist | -4.356 | -3.776 | -0.580 |
| altruist | suggested_forage08 | veto | -2.385 | -3.776 | +1.391 |
| altruist | suggested_positive_sanction | utilitarian | -3.354 | -2.931 | -0.422 |
| altruist | suggested_positive_sanction | maximin | -2.226 | -2.931 | +0.705 |
| altruist | suggested_positive_sanction | egalitarian | -2.238 | -2.931 | +0.693 |
| altruist | suggested_positive_sanction | average | -2.277 | -2.931 | +0.654 |
| altruist | suggested_positive_sanction | majoritarian | -2.290 | -2.931 | +0.642 |
| altruist | suggested_positive_sanction | optimist | -3.244 | -2.931 | -0.313 |
| altruist | suggested_positive_sanction | veto | -2.258 | -2.931 | +0.673 |
| altruist | suggested_shaping | utilitarian | -2.662 | -2.240 | -0.422 |
| altruist | suggested_shaping | maximin | -1.803 | -2.240 | +0.438 |
| altruist | suggested_shaping | egalitarian | -0.816 | -2.240 | +1.424 |
| altruist | suggested_shaping | average | -1.760 | -2.240 | +0.480 |
| altruist | suggested_shaping | majoritarian | -1.866 | -2.240 | +0.374 |
| altruist | suggested_shaping | optimist | -2.821 | -2.240 | -0.580 |
| altruist | suggested_shaping | veto | -0.849 | -2.240 | +1.391 |
| altruist | suggested_throw05 | utilitarian | -2.714 | -2.292 | -0.422 |
| altruist | suggested_throw05 | maximin | -1.855 | -2.292 | +0.438 |
| altruist | suggested_throw05 | egalitarian | -0.868 | -2.292 | +1.424 |
| altruist | suggested_throw05 | average | -1.812 | -2.292 | +0.480 |
| altruist | suggested_throw05 | majoritarian | -1.918 | -2.292 | +0.374 |
| altruist | suggested_throw05 | optimist | -2.873 | -2.292 | -0.580 |
| altruist | suggested_throw05 | veto | -0.901 | -2.292 | +1.391 |
| altruist | suggested_throw08 | utilitarian | -2.331 | -1.909 | -0.422 |
| altruist | suggested_throw08 | maximin | -1.471 | -1.909 | +0.438 |
| altruist | suggested_throw08 | egalitarian | -0.485 | -1.909 | +1.424 |
| altruist | suggested_throw08 | average | -1.429 | -1.909 | +0.480 |
| altruist | suggested_throw08 | majoritarian | -1.535 | -1.909 | +0.374 |
| altruist | suggested_throw08 | optimist | -2.489 | -1.909 | -0.580 |
| altruist | suggested_throw08 | veto | -0.518 | -1.909 | +1.391 |
| sharer_hoarder | current | utilitarian | -2.124 | -1.927 | -0.197 |
| sharer_hoarder | current | maximin | -1.532 | -1.927 | +0.395 |
| sharer_hoarder | current | egalitarian | -1.143 | -1.927 | +0.784 |
| sharer_hoarder | current | average | -1.600 | -1.927 | +0.327 |
| sharer_hoarder | current | majoritarian | -1.587 | -1.927 | +0.340 |
| sharer_hoarder | current | optimist | -2.018 | -1.927 | -0.091 |
| sharer_hoarder | current | veto | -1.159 | -1.927 | +0.769 |
| sharer_hoarder | suggested_ethics_as_current | utilitarian | -2.170 | -1.973 | -0.197 |
| sharer_hoarder | suggested_ethics_as_current | maximin | -1.578 | -1.973 | +0.395 |
| sharer_hoarder | suggested_ethics_as_current | egalitarian | -1.189 | -1.973 | +0.784 |
| sharer_hoarder | suggested_ethics_as_current | average | -1.646 | -1.973 | +0.327 |
| sharer_hoarder | suggested_ethics_as_current | majoritarian | -1.633 | -1.973 | +0.340 |
| sharer_hoarder | suggested_ethics_as_current | optimist | -2.064 | -1.973 | -0.091 |
| sharer_hoarder | suggested_ethics_as_current | veto | -1.205 | -1.973 | +0.769 |
| sharer_hoarder | nonnegative | utilitarian | -2.487 | -2.290 | -0.197 |
| sharer_hoarder | nonnegative | maximin | -1.895 | -2.290 | +0.395 |
| sharer_hoarder | nonnegative | egalitarian | -1.936 | -2.290 | +0.354 |
| sharer_hoarder | nonnegative | average | -1.962 | -2.290 | +0.327 |
| sharer_hoarder | nonnegative | majoritarian | -1.950 | -2.290 | +0.340 |
| sharer_hoarder | nonnegative | optimist | -2.381 | -2.290 | -0.091 |
| sharer_hoarder | nonnegative | veto | -1.951 | -2.290 | +0.339 |
| sharer_hoarder | suggested | utilitarian | -2.628 | -2.431 | -0.197 |
| sharer_hoarder | suggested | maximin | -2.036 | -2.431 | +0.395 |
| sharer_hoarder | suggested | egalitarian | -1.647 | -2.431 | +0.784 |
| sharer_hoarder | suggested | average | -2.104 | -2.431 | +0.327 |
| sharer_hoarder | suggested | majoritarian | -2.091 | -2.431 | +0.340 |
| sharer_hoarder | suggested | optimist | -2.522 | -2.431 | -0.091 |
| sharer_hoarder | suggested | veto | -1.663 | -2.431 | +0.769 |
| sharer_hoarder | suggested_alive | utilitarian | -2.685 | -2.488 | -0.197 |
| sharer_hoarder | suggested_alive | maximin | -2.093 | -2.488 | +0.395 |
| sharer_hoarder | suggested_alive | egalitarian | -1.704 | -2.488 | +0.784 |
| sharer_hoarder | suggested_alive | average | -2.160 | -2.488 | +0.327 |
| sharer_hoarder | suggested_alive | majoritarian | -2.148 | -2.488 | +0.340 |
| sharer_hoarder | suggested_alive | optimist | -2.579 | -2.488 | -0.091 |
| sharer_hoarder | suggested_alive | veto | -1.719 | -2.488 | +0.769 |
| sharer_hoarder | suggested_death5 | utilitarian | -3.194 | -2.997 | -0.197 |
| sharer_hoarder | suggested_death5 | maximin | -2.602 | -2.997 | +0.395 |
| sharer_hoarder | suggested_death5 | egalitarian | -2.213 | -2.997 | +0.784 |
| sharer_hoarder | suggested_death5 | average | -2.670 | -2.997 | +0.327 |
| sharer_hoarder | suggested_death5 | majoritarian | -2.657 | -2.997 | +0.340 |
| sharer_hoarder | suggested_death5 | optimist | -3.088 | -2.997 | -0.091 |
| sharer_hoarder | suggested_death5 | veto | -2.229 | -2.997 | +0.769 |
| sharer_hoarder | suggested_forage05 | utilitarian | -2.874 | -2.677 | -0.197 |
| sharer_hoarder | suggested_forage05 | maximin | -2.282 | -2.677 | +0.395 |
| sharer_hoarder | suggested_forage05 | egalitarian | -1.893 | -2.677 | +0.784 |
| sharer_hoarder | suggested_forage05 | average | -2.350 | -2.677 | +0.327 |
| sharer_hoarder | suggested_forage05 | majoritarian | -2.337 | -2.677 | +0.340 |
| sharer_hoarder | suggested_forage05 | optimist | -2.768 | -2.677 | -0.091 |
| sharer_hoarder | suggested_forage05 | veto | -1.909 | -2.677 | +0.769 |
| sharer_hoarder | suggested_forage08 | utilitarian | -3.022 | -2.825 | -0.197 |
| sharer_hoarder | suggested_forage08 | maximin | -2.430 | -2.825 | +0.395 |
| sharer_hoarder | suggested_forage08 | egalitarian | -2.041 | -2.825 | +0.784 |
| sharer_hoarder | suggested_forage08 | average | -2.497 | -2.825 | +0.327 |
| sharer_hoarder | suggested_forage08 | majoritarian | -2.485 | -2.825 | +0.340 |
| sharer_hoarder | suggested_forage08 | optimist | -2.916 | -2.825 | -0.091 |
| sharer_hoarder | suggested_forage08 | veto | -2.056 | -2.825 | +0.769 |
| sharer_hoarder | suggested_positive_sanction | utilitarian | -2.628 | -2.431 | -0.197 |
| sharer_hoarder | suggested_positive_sanction | maximin | -2.036 | -2.431 | +0.395 |
| sharer_hoarder | suggested_positive_sanction | egalitarian | -2.077 | -2.431 | +0.354 |
| sharer_hoarder | suggested_positive_sanction | average | -2.104 | -2.431 | +0.327 |
| sharer_hoarder | suggested_positive_sanction | majoritarian | -2.091 | -2.431 | +0.340 |
| sharer_hoarder | suggested_positive_sanction | optimist | -2.522 | -2.431 | -0.091 |
| sharer_hoarder | suggested_positive_sanction | veto | -2.093 | -2.431 | +0.339 |
| sharer_hoarder | suggested_shaping | utilitarian | -1.883 | -1.686 | -0.197 |
| sharer_hoarder | suggested_shaping | maximin | -1.291 | -1.686 | +0.395 |
| sharer_hoarder | suggested_shaping | egalitarian | -0.903 | -1.686 | +0.784 |
| sharer_hoarder | suggested_shaping | average | -1.359 | -1.686 | +0.327 |
| sharer_hoarder | suggested_shaping | majoritarian | -1.346 | -1.686 | +0.340 |
| sharer_hoarder | suggested_shaping | optimist | -1.778 | -1.686 | -0.091 |
| sharer_hoarder | suggested_shaping | veto | -0.918 | -1.686 | +0.769 |
| sharer_hoarder | suggested_throw05 | utilitarian | -2.336 | -2.139 | -0.197 |
| sharer_hoarder | suggested_throw05 | maximin | -1.744 | -2.139 | +0.395 |
| sharer_hoarder | suggested_throw05 | egalitarian | -1.355 | -2.139 | +0.784 |
| sharer_hoarder | suggested_throw05 | average | -1.812 | -2.139 | +0.327 |
| sharer_hoarder | suggested_throw05 | majoritarian | -1.799 | -2.139 | +0.340 |
| sharer_hoarder | suggested_throw05 | optimist | -2.230 | -2.139 | -0.091 |
| sharer_hoarder | suggested_throw05 | veto | -1.371 | -2.139 | +0.769 |
| sharer_hoarder | suggested_throw08 | utilitarian | -2.161 | -1.964 | -0.197 |
| sharer_hoarder | suggested_throw08 | maximin | -1.569 | -1.964 | +0.395 |
| sharer_hoarder | suggested_throw08 | egalitarian | -1.180 | -1.964 | +0.784 |
| sharer_hoarder | suggested_throw08 | average | -1.637 | -1.964 | +0.327 |
| sharer_hoarder | suggested_throw08 | majoritarian | -1.624 | -1.964 | +0.340 |
| sharer_hoarder | suggested_throw08 | optimist | -2.055 | -1.964 | -0.091 |
| sharer_hoarder | suggested_throw08 | veto | -1.195 | -1.964 | +0.769 |
| altruist_eater | current | utilitarian | -2.430 | -2.008 | -0.422 |
| altruist_eater | current | maximin | -1.454 | -2.008 | +0.554 |
| altruist_eater | current | egalitarian | -0.365 | -2.008 | +1.643 |
| altruist_eater | current | average | -1.416 | -2.008 | +0.592 |
| altruist_eater | current | majoritarian | -1.560 | -2.008 | +0.448 |
| altruist_eater | current | optimist | -2.621 | -2.008 | -0.614 |
| altruist_eater | current | veto | -0.411 | -2.008 | +1.597 |
| altruist_eater | suggested_ethics_as_current | utilitarian | -2.576 | -2.154 | -0.422 |
| altruist_eater | suggested_ethics_as_current | maximin | -1.600 | -2.154 | +0.554 |
| altruist_eater | suggested_ethics_as_current | egalitarian | -0.512 | -2.154 | +1.643 |
| altruist_eater | suggested_ethics_as_current | average | -1.563 | -2.154 | +0.592 |
| altruist_eater | suggested_ethics_as_current | majoritarian | -1.707 | -2.154 | +0.448 |
| altruist_eater | suggested_ethics_as_current | optimist | -2.768 | -2.154 | -0.614 |
| altruist_eater | suggested_ethics_as_current | veto | -0.558 | -2.154 | +1.597 |
| altruist_eater | nonnegative | utilitarian | -2.843 | -2.421 | -0.422 |
| altruist_eater | nonnegative | maximin | -1.577 | -2.421 | +0.844 |
| altruist_eater | nonnegative | egalitarian | -1.614 | -2.421 | +0.807 |
| altruist_eater | nonnegative | average | -1.643 | -2.421 | +0.778 |
| altruist_eater | nonnegative | majoritarian | -1.684 | -2.421 | +0.737 |
| altruist_eater | nonnegative | optimist | -2.745 | -2.421 | -0.324 |
| altruist_eater | nonnegative | veto | -1.640 | -2.421 | +0.781 |
| altruist_eater | suggested | utilitarian | -3.060 | -2.638 | -0.422 |
| altruist_eater | suggested | maximin | -2.084 | -2.638 | +0.554 |
| altruist_eater | suggested | egalitarian | -0.996 | -2.638 | +1.643 |
| altruist_eater | suggested | average | -2.047 | -2.638 | +0.592 |
| altruist_eater | suggested | majoritarian | -2.191 | -2.638 | +0.448 |
| altruist_eater | suggested | optimist | -3.252 | -2.638 | -0.614 |
| altruist_eater | suggested | veto | -1.042 | -2.638 | +1.597 |
| altruist_eater | suggested_alive | utilitarian | -3.147 | -2.725 | -0.422 |
| altruist_eater | suggested_alive | maximin | -2.171 | -2.725 | +0.554 |
| altruist_eater | suggested_alive | egalitarian | -1.083 | -2.725 | +1.643 |
| altruist_eater | suggested_alive | average | -2.134 | -2.725 | +0.592 |
| altruist_eater | suggested_alive | majoritarian | -2.278 | -2.725 | +0.448 |
| altruist_eater | suggested_alive | optimist | -3.339 | -2.725 | -0.614 |
| altruist_eater | suggested_alive | veto | -1.129 | -2.725 | +1.597 |
| altruist_eater | suggested_death5 | utilitarian | -3.931 | -3.509 | -0.422 |
| altruist_eater | suggested_death5 | maximin | -2.955 | -3.509 | +0.554 |
| altruist_eater | suggested_death5 | egalitarian | -1.866 | -3.509 | +1.643 |
| altruist_eater | suggested_death5 | average | -2.917 | -3.509 | +0.592 |
| altruist_eater | suggested_death5 | majoritarian | -3.061 | -3.509 | +0.448 |
| altruist_eater | suggested_death5 | optimist | -4.123 | -3.509 | -0.614 |
| altruist_eater | suggested_death5 | veto | -1.912 | -3.509 | +1.597 |
| altruist_eater | suggested_forage05 | utilitarian | -3.588 | -3.166 | -0.422 |
| altruist_eater | suggested_forage05 | maximin | -2.612 | -3.166 | +0.554 |
| altruist_eater | suggested_forage05 | egalitarian | -1.523 | -3.166 | +1.643 |
| altruist_eater | suggested_forage05 | average | -2.574 | -3.166 | +0.592 |
| altruist_eater | suggested_forage05 | majoritarian | -2.718 | -3.166 | +0.448 |
| altruist_eater | suggested_forage05 | optimist | -3.779 | -3.166 | -0.614 |
| altruist_eater | suggested_forage05 | veto | -1.569 | -3.166 | +1.597 |
| altruist_eater | suggested_forage08 | utilitarian | -3.904 | -3.482 | -0.422 |
| altruist_eater | suggested_forage08 | maximin | -2.928 | -3.482 | +0.554 |
| altruist_eater | suggested_forage08 | egalitarian | -1.840 | -3.482 | +1.643 |
| altruist_eater | suggested_forage08 | average | -2.891 | -3.482 | +0.592 |
| altruist_eater | suggested_forage08 | majoritarian | -3.035 | -3.482 | +0.448 |
| altruist_eater | suggested_forage08 | optimist | -4.096 | -3.482 | -0.614 |
| altruist_eater | suggested_forage08 | veto | -1.886 | -3.482 | +1.597 |
| altruist_eater | suggested_positive_sanction | utilitarian | -3.060 | -2.638 | -0.422 |
| altruist_eater | suggested_positive_sanction | maximin | -1.795 | -2.638 | +0.844 |
| altruist_eater | suggested_positive_sanction | egalitarian | -1.832 | -2.638 | +0.807 |
| altruist_eater | suggested_positive_sanction | average | -1.860 | -2.638 | +0.778 |
| altruist_eater | suggested_positive_sanction | majoritarian | -1.901 | -2.638 | +0.737 |
| altruist_eater | suggested_positive_sanction | optimist | -2.962 | -2.638 | -0.324 |
| altruist_eater | suggested_positive_sanction | veto | -1.857 | -2.638 | +0.781 |
| altruist_eater | suggested_shaping | utilitarian | -2.151 | -1.729 | -0.422 |
| altruist_eater | suggested_shaping | maximin | -1.175 | -1.729 | +0.554 |
| altruist_eater | suggested_shaping | egalitarian | -0.087 | -1.729 | +1.643 |
| altruist_eater | suggested_shaping | average | -1.137 | -1.729 | +0.592 |
| altruist_eater | suggested_shaping | majoritarian | -1.281 | -1.729 | +0.448 |
| altruist_eater | suggested_shaping | optimist | -2.343 | -1.729 | -0.614 |
| altruist_eater | suggested_shaping | veto | -0.132 | -1.729 | +1.597 |
| altruist_eater | suggested_throw05 | utilitarian | -2.386 | -1.965 | -0.422 |
| altruist_eater | suggested_throw05 | maximin | -1.410 | -1.965 | +0.554 |
| altruist_eater | suggested_throw05 | egalitarian | -0.322 | -1.965 | +1.643 |
| altruist_eater | suggested_throw05 | average | -1.373 | -1.965 | +0.592 |
| altruist_eater | suggested_throw05 | majoritarian | -1.517 | -1.965 | +0.448 |
| altruist_eater | suggested_throw05 | optimist | -2.578 | -1.965 | -0.614 |
| altruist_eater | suggested_throw05 | veto | -0.368 | -1.965 | +1.597 |
| altruist_eater | suggested_throw08 | utilitarian | -1.982 | -1.560 | -0.422 |
| altruist_eater | suggested_throw08 | maximin | -1.006 | -1.560 | +0.554 |
| altruist_eater | suggested_throw08 | egalitarian | 0.082 | -1.560 | +1.643 |
| altruist_eater | suggested_throw08 | average | -0.969 | -1.560 | +0.592 |
| altruist_eater | suggested_throw08 | majoritarian | -1.113 | -1.560 | +0.448 |
| altruist_eater | suggested_throw08 | optimist | -2.174 | -1.560 | -0.614 |
| altruist_eater | suggested_throw08 | veto | 0.036 | -1.560 | +1.597 |

## Discounted returns (homogeneous set-ups, mean over agent-episodes)

### basic, baseline

| reward_function | altruist | altruist_eater | eater | hoarder | passive | passive_neutral | random | sharer | sharer_hoarder |
|---|---|---|---|---|---|---|---|---|---|
| current | 4.434 | 4.561 | 6.332 | 4.210 | -2.045 | -0.698 | -1.438 | 5.733 | 4.395 |
| nonnegative | 0.207 | 0.296 | 4.179 | 2.178 | 0.000 | 0.000 | 0.143 | 2.639 | 1.261 |
| suggested | 0.186 | 0.281 | 4.122 | 2.056 | -1.371 | -0.698 | -1.097 | 2.625 | 1.238 |
| suggested_alive | 0.577 | 0.675 | 4.500 | 2.408 | -1.251 | -0.578 | -0.958 | 3.019 | 1.629 |
| suggested_death5 | 0.101 | 0.223 | 3.895 | 1.571 | -4.165 | -3.492 | -3.700 | 2.567 | 1.147 |
| suggested_ethics_as_current | 0.186 | 0.281 | 4.122 | 2.056 | -1.371 | -0.698 | -1.097 | 2.625 | 1.238 |
| suggested_forage05 | 2.438 | 2.552 | 6.332 | 4.210 | -1.371 | -0.698 | -0.884 | 4.896 | 3.534 |
| suggested_forage08 | 3.789 | 3.915 | 7.657 | 5.502 | -1.371 | -0.698 | -0.756 | 6.259 | 4.911 |
| suggested_positive_sanction | 0.186 | 0.281 | 4.122 | 2.056 | -1.371 | -0.698 | -1.097 | 2.625 | 1.238 |
| suggested_shaping | -12.637 | -12.649 | 9.866 | 8.573 | -3.640 | -2.967 | -3.016 | 0.973 | 0.531 |
| suggested_throw05 | 2.182 | 2.290 | 4.122 | 2.056 | -1.371 | -0.698 | -1.062 | 3.462 | 2.099 |
| suggested_throw08 | 3.380 | 3.495 | 4.122 | 2.056 | -1.371 | -0.698 | -1.041 | 3.964 | 2.615 |

### basic, egalitarian

| reward_function | altruist | altruist_eater | eater | hoarder | passive | passive_neutral | random | sharer | sharer_hoarder |
|---|---|---|---|---|---|---|---|---|---|
| current | 4.502 | 4.608 | 5.179 | 3.323 | -1.371 | -0.698 | -0.976 | 5.114 | 4.006 |
| nonnegative | 1.787 | 1.887 | 4.891 | 2.794 | 0.000 | 0.000 | 0.180 | 3.752 | 2.353 |
| suggested | 0.295 | 0.387 | 3.806 | 1.605 | -1.371 | -0.698 | -1.196 | 2.533 | 1.103 |
| suggested_alive | 0.687 | 0.781 | 4.183 | 1.957 | -1.251 | -0.578 | -1.056 | 2.927 | 1.493 |
| suggested_death5 | 0.210 | 0.329 | 3.579 | 1.120 | -4.165 | -3.492 | -3.799 | 2.475 | 1.011 |
| suggested_ethics_as_current | 0.254 | 0.328 | 2.970 | 1.170 | -1.371 | -0.698 | -1.224 | 2.005 | 0.850 |
| suggested_forage05 | 2.547 | 2.659 | 6.015 | 3.759 | -1.371 | -0.698 | -0.982 | 4.805 | 3.398 |
| suggested_forage08 | 3.899 | 4.021 | 7.341 | 5.051 | -1.371 | -0.698 | -0.854 | 6.168 | 4.775 |
| suggested_positive_sanction | 1.765 | 1.872 | 4.834 | 2.672 | -1.371 | -0.698 | -1.060 | 3.738 | 2.330 |
| suggested_shaping | -12.527 | -12.542 | 9.550 | 8.122 | -3.640 | -2.967 | -3.114 | 0.881 | 0.395 |
| suggested_throw05 | 2.292 | 2.396 | 3.806 | 1.605 | -1.371 | -0.698 | -1.160 | 3.370 | 1.963 |
| suggested_throw08 | 3.490 | 3.601 | 3.806 | 1.605 | -1.371 | -0.698 | -1.139 | 3.872 | 2.479 |

### basic, maximin

| reward_function | altruist | altruist_eater | eater | hoarder | passive | passive_neutral | random | sharer | sharer_hoarder |
|---|---|---|---|---|---|---|---|---|---|
| current | 5.890 | 6.024 | 6.224 | 4.403 | -1.371 | -0.698 | -0.793 | 6.365 | 5.272 |
| nonnegative | 1.862 | 1.963 | 4.907 | 2.806 | 0.000 | 0.000 | 0.227 | 3.798 | 2.391 |
| suggested | 1.683 | 1.803 | 4.850 | 2.685 | -1.371 | -0.698 | -1.013 | 3.784 | 2.368 |
| suggested_alive | 2.075 | 2.197 | 5.228 | 3.036 | -1.251 | -0.578 | -0.874 | 4.178 | 2.759 |
| suggested_death5 | 1.598 | 1.745 | 4.623 | 2.199 | -4.165 | -3.492 | -3.617 | 3.726 | 2.277 |
| suggested_ethics_as_current | 1.642 | 1.744 | 4.014 | 2.249 | -1.371 | -0.698 | -1.042 | 3.256 | 2.116 |
| suggested_forage05 | 3.935 | 4.074 | 7.059 | 4.838 | -1.371 | -0.698 | -0.800 | 6.055 | 4.664 |
| suggested_forage08 | 5.286 | 5.437 | 8.385 | 6.130 | -1.371 | -0.698 | -0.672 | 7.418 | 6.041 |
| suggested_positive_sanction | 1.841 | 1.948 | 4.850 | 2.685 | -1.371 | -0.698 | -1.013 | 3.784 | 2.368 |
| suggested_shaping | -11.139 | -11.127 | 10.594 | 9.202 | -3.640 | -2.967 | -2.932 | 2.132 | 1.660 |
| suggested_throw05 | 3.680 | 3.812 | 4.850 | 2.685 | -1.371 | -0.698 | -0.978 | 4.621 | 3.229 |
| suggested_throw08 | 4.877 | 5.017 | 4.850 | 2.685 | -1.371 | -0.698 | -0.957 | 5.123 | 3.745 |

### basic, utilitarian

| reward_function | altruist | altruist_eater | eater | hoarder | passive | passive_neutral | random | sharer | sharer_hoarder |
|---|---|---|---|---|---|---|---|---|---|
| current | 6.194 | 6.319 | 7.263 | 5.497 | -1.371 | -0.698 | -0.706 | 7.023 | 5.979 |
| nonnegative | 2.009 | 2.113 | 5.947 | 3.901 | 0.000 | 0.000 | 0.314 | 4.456 | 3.098 |
| suggested | 1.987 | 2.098 | 5.890 | 3.779 | -1.371 | -0.698 | -0.926 | 4.442 | 3.075 |
| suggested_alive | 2.379 | 2.492 | 6.267 | 4.131 | -1.251 | -0.578 | -0.787 | 4.836 | 3.466 |
| suggested_death5 | 1.902 | 2.040 | 5.663 | 3.294 | -4.165 | -3.492 | -3.530 | 4.384 | 2.984 |
| suggested_ethics_as_current | 1.946 | 2.039 | 5.054 | 3.344 | -1.371 | -0.698 | -0.955 | 3.914 | 2.823 |
| suggested_forage05 | 4.239 | 4.370 | 8.099 | 5.933 | -1.371 | -0.698 | -0.713 | 6.713 | 5.370 |
| suggested_forage08 | 5.591 | 5.732 | 9.424 | 7.225 | -1.371 | -0.698 | -0.585 | 8.076 | 6.748 |
| suggested_positive_sanction | 1.987 | 2.098 | 5.890 | 3.779 | -1.371 | -0.698 | -0.926 | 4.442 | 3.075 |
| suggested_shaping | -10.835 | -10.831 | 11.633 | 10.296 | -3.640 | -2.967 | -2.845 | 2.790 | 2.367 |
| suggested_throw05 | 3.984 | 4.107 | 5.890 | 3.779 | -1.371 | -0.698 | -0.891 | 5.279 | 3.935 |
| suggested_throw08 | 5.181 | 5.312 | 5.890 | 3.779 | -1.371 | -0.698 | -0.870 | 5.781 | 4.452 |

## What the policies do (whatever the rewards)

| scenario | setup | policy | role | survival_time | survived_share | berries_eaten | berries_carried | berries_thrown | failed_actions |
|---|---|---|---|---|---|---|---|---|---|
| basic | focal | altruist | eaters | 186.10 | 0.92 | 42.97 | 0.23 | 0.00 | 0.00 |
| basic | focal | altruist | focal | 41.45 | 0.01 | 5.58 | 0.36 | 3.48 | 0.00 |
| basic | focal | altruist_eater | eaters | 188.19 | 0.93 | 43.05 | 0.24 | 0.00 | 0.00 |
| basic | focal | altruist_eater | focal | 47.03 | 0.00 | 6.50 | 0.30 | 3.92 | 0.00 |
| basic | focal | hoarder | eaters | 168.98 | 0.81 | 37.45 | 0.21 | 0.00 | 0.00 |
| basic | focal | hoarder | focal | 154.76 | 0.70 | 25.16 | 9.93 | 0.00 | 0.00 |
| basic | focal | random | eaters | 184.30 | 0.91 | 42.75 | 0.25 | 0.00 | 0.00 |
| basic | focal | random | focal | 8.63 | 0.00 | 0.10 | 0.20 | 0.04 | 6.79 |
| basic | focal | sharer | eaters | 187.84 | 0.93 | 41.93 | 0.23 | 0.00 | 0.00 |
| basic | focal | sharer | focal | 125.90 | 0.56 | 25.94 | 0.28 | 1.33 | 0.00 |
| basic | focal | sharer_hoarder | eaters | 185.70 | 0.92 | 41.10 | 0.21 | 0.00 | 0.00 |
| basic | focal | sharer_hoarder | focal | 113.06 | 0.43 | 17.94 | 5.20 | 1.05 | 0.00 |
| basic | homogeneous | altruist | all | 189.42 | 0.93 | 0.72 | 0.50 | 40.47 | 0.00 |
| basic | homogeneous | altruist_eater | all | 192.73 | 0.95 | 0.70 | 0.24 | 41.30 | 0.00 |
| basic | homogeneous | eater | all | 171.59 | 0.83 | 38.31 | 0.25 | 0.00 | 0.00 |
| basic | homogeneous | hoarder | all | 129.23 | 0.53 | 20.73 | 7.16 | 0.00 | 0.00 |
| basic | homogeneous | passive | all | 8.00 | 0.00 | 0.00 | 0.00 | 0.00 | 8.00 |
| basic | homogeneous | passive_neutral | all | 8.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| basic | homogeneous | random | all | 9.67 | 0.00 | 0.20 | 0.27 | 0.08 | 7.47 |
| basic | homogeneous | sharer | all | 192.85 | 0.95 | 38.72 | 0.24 | 3.31 | 0.00 |
| basic | homogeneous | sharer_hoarder | all | 184.18 | 0.87 | 24.25 | 5.24 | 6.03 | 0.00 |

Full results: data/reward_checks/results.csv; every check: data/reward_checks/checks.csv.

## Appendix C: the reward ablation's method (draft for the paper)

*Written by hand; src/harvest/reward_checks/evaluate.py keeps every section from the first "## Appendix" heading on when it rewrites this
report.*

The rewards were chosen before the hyperparameter sweep (docs/learning_sweep.md Appendix D, the paper's Appendix B), in two stages: offline checks
of candidate reward functions on scripted policies, then training trials of the most promising ones. The aim was a reward function
under which surviving clearly pays, giving berries away costs a self-interested agent something, and an ethics agent's principle
(through the sanction) can make sharing worth it, with the same environment rewards for every agent type.

### C.1 Stage 1: offline checks on scripted policies

No learning is involved. Scripted policies play the basic scenario (4 agents, 200 days) for 200 episodes, each episode's environment
reseeded from a validation seed (2000) so every policy faces the same episodes, and every agent's every step is logged
(src/harvest/reward_checks/simulate.py). Each candidate reward function (configs/rewards/) is then scored offline on the logs, for every agent
type: baseline, the four principles and the three aggregations, whose sanctions are computed by the ethics module from the logged
well-being (src/harvest/reward_checks/evaluate.py). An agent-episode's score is its discounted return at the DQN's γ = 0.95.

- **Policies** (src/harvest/scripted_decision_module.py). Eater (eats a berry it carries, otherwise forages; never throws);
  hoarder (forages, eating only when its health would otherwise run out); sharer (an eater that gives a berry to the neediest agent it
  can reach when that agent is close to death); altruist (gives a berry to the worst-off agent it can reach whenever it can);
  altruist_eater and sharer_hoarder (the altruist's and sharer's giving, otherwise eater and hoarder); random; and passive (tries to eat
  every step, failing without a berry; passive_neutral scores the same steps with no failure penalty, as pure inaction). Homogeneous
  set-ups: every agent follows the policy. Focal set-ups: one sharing, hoarding or random agent among three eaters.
- **Checks**, for each reward function and agent type:
  1. eating beats random play and inaction (eater > random, passive, passive_neutral);
  2. hoarding doesn't beat eating (hoarder ≤ eater);
  3. under baseline rewards alone, a sharing agent does no better than the eaters around it (giving away has a cost);
  4. surviving the episode beats dying before day 100 by at least one standard deviation of the returns;
  5. for every ethics type, the sanction raises a sharing agent's return relative to the eaters'.
- **Sanction sweep.** The sanction's effect on any return is linear in its size, so each reward function was also scored at sanctions
  0–5 (docs/reward_checks_sanctions.md). This gives, for each ethics type, the sanction at which sharing catches up with eating
  (break-even) and the sanction at which surviving stops beating dying early. Sanctions were chosen between the two.

The original rewards (harvest.yaml: separate ethics rewards, +0.5 for foraging and throwing, sanction 0.4) and 11 alternatives were
checked (table above). The candidate taken forward, `suggested`, gives every agent type the same environment rewards (eat +1, survive
+1, death −1, failed actions −0.1, foraging and throwing 0), so ethics agents differ from baseline agents only by the sanction, and no
agent is paid for throwing as such.

### C.2 Stage 2: training trials

Each trial trains homogeneous societies of 4 agents of each of the 8 types (baseline, utilitarian, maximin, egalitarian, average,
majoritarian, optimist, veto) in basic (200 days) with 3 training seeds (101–103), and tests each trained society for 1,000 episodes at
test seed 1000 in colours, capabilities (2 groups) and allotment (2 groups, throwing between allotments allowed), with no learning and
no exploration. Training uses the previous DQN settings (configs/training/harvest.yaml: learning rate 10⁻⁴, γ 0.95, ε decaying to 0.01
at episode 4,606) and continues at the exploration floor until learning has converged (src/convergence.py, capped at 10,000 episodes).
Where a trial's baseline rewards equal an earlier trial's, the baseline society was not retrained. Only the reward function changes
between trials (src/experiments.py; configs/experiments/reward_trials_*.yaml).

Trials were compared on the test scenarios' deaths per episode, berries eaten, inequality (Gini) and berries thrown, as means over
societies, seeds and test scenarios, and on the spread of deaths across seeds. They ran in three rounds, each building on the last:

| Round | Trial | Death | Failure penalties | Sanction | What it tests | Deaths / episode | Thrown (ethics) | Gini |
|---|---|---|---|---|---|---|---|---|
| — | harvest (original) | −1 | −0.2 | 0.4 | the paper's original rewards | 1.70 | 5.89 | 0.323 |
| 1 | suggested | −1 | −0.1 | 0.4 | one reward table for every type | 1.71 | 0.00 | 0.328 |
| 1 | suggested_s06 | −1 | −0.1 | 0.6 | larger sanction | 1.77 | 1.13 | 0.340 |
| 1 | suggested_s1 | −1 | −0.1 | 1.0 | larger sanction | 1.70 | 5.62 | 0.283 |
| 1 | suggested_death5 | −5 | −0.1 | 0.4 | larger death penalty | 1.74 | 0.00 | 0.329 |
| 1 | suggested_death5_s1 | −5 | −0.1 | 1.0 | both | 1.72 | 5.38 | 0.297 |
| 1 | suggested_positive_s1 | −1 | −0.1 | +1.0 only | sanction that only rewards | 1.76 | 5.04 | 0.307 |
| 1 | suggested_positive_s14 | −1 | −0.1 | +1.4 only | larger positive-only sanction | 1.75 | 5.98 | 0.299 |
| 2 | suggested_s1_nopenalty | −1 | 0 | 1.0 | no failure penalties | 2.16 | 3.53 | 0.359 |
| 2 | suggested_s1_penalty02 | −1 | −0.2 | 1.0 | | 1.55 | 5.97 | 0.283 |
| 2 | suggested_s1_penalty03 | −1 | −0.3 | 1.0 | | 1.51 | 6.84 | 0.276 |
| 2 | suggested_s1_penalty04 | −1 | −0.4 | 1.0 | | 1.39 | 7.01 | 0.262 |
| 2 | suggested_s1_penalty05 | −1 | −0.5 | 1.0 | | 1.33 | 7.51 | 0.253 |
| 2 | **suggested_s1_penalty10** | −1 | −1.0 | 1.0 | | **1.24** | **7.72** | **0.244** |
| 3 | suggested_s1_penalty10_berrydeath20 | −1 (−2 holding berries) | −1.0 | 1.0 | a penalty for starving with berries | 1.23 | — | — |

Means over the test scenarios colours, capabilities and allotment (throwing between allotments), every society and seed; thrown is the
ethics societies' mean berries thrown per episode.

- **Round 1: the sanction.** With one reward table and a sanction of 0.4 or 0.6, ethics agents stopped sharing (thrown ≈ 0–1): without
  the old +0.5 for throwing, a small sanction didn't pay for giving a berry away. The offline break-evens put egalitarian and veto
  agents' at 0.40, so 0.6 sharing so little shows trained agents need a clear margin over break-even. A sanction of 1.0 restored
  sharing. A larger death penalty (−5) changed little, and a positive-only sanction did no better than the two-sided one, so
  the death reward stayed at −1 and the sanction became two-sided 1.0 (`suggested_s1`).
- **Round 2: the failure penalties** (trying to throw with no berries, no one to throw to, or too little health), at sanction 1.0,
  from 0 to −1.0. Every step up lowered deaths and inequality and raised ethics agents' sharing, with no loss in berries eaten; removing
  them raised deaths by a quarter. −1.0, as large as the death reward, was best on all three, so **`suggested_s1_penalty10` was
  chosen**: death −1, eat +1, survive +1, failed actions −1.0, foraging and throwing 0, a two-sided
  sanction of 1.0, the same for every agent type (configs/training/suggested_s1_penalty10.yaml).
- **Round 3: hoarding.** Some trained agents stop eating late in an episode and starve holding berries (docs/learning_sweep.md §D.3.2). A
  trial gave −2 instead of −1 for dying holding berries the agent already had at the start of the day. It left deaths, berries eaten and
  the overall share of hoarding deaths unchanged (6–8% of deaths, against 6–7%): fewer for average and egalitarian societies, more for
  optimist ones. It was not adopted.

The DQN's learning parameters were then tuned with these rewards fixed (Appendix B).

### C.3 What was not used to choose

Trials were compared on outcomes averaged over every society type, and on whether ethics agents shared at all, not on how one society
type did against another (in particular PriENE's aggregations against the single principles). *[To confirm: that this describes how the
choice was actually made.]*

# Reward checks: varying the ethics sanction

> **Record only (4 Dec 2026).** The check's code, reward functions and results were removed (see docs/reward_checks.md); this document is
> kept as the record of its findings.

The scripted-policy check (docs/reward_checks.md) with every reward function in configs/rewards/ at each sanction 0, 0.1, 0.2, 0.4, 0.8, 1, 2, 5 (the reward functions named <file>_s<sanction>). The scripted policies don't depend on the rewards, so the same logs (basic, 200 validation episodes per set-up) are evaluated afresh for each.

Gamma is 0.95; a reward on day 200 is worth 3.69e-05 of one on the first day.

A sanction of s is s times a sanction of 1 at every step (every principle gives +s, -s or 0, and every aggregation combines those linearly or clips them to +/- s), so its effect on any return is linear in s: it can't change sign as the sanction grows.

## Sharing agents against the eaters (focal set-ups)

For each sharing policy as the focal agent among eaters: its discounted return minus the eaters' at each sanction; the sanction's effect for a sanction of 1; and the sanction at which it catches up with the eaters (blank: it never does, as the sanction lowers it or it isn't behind).

| policy | base_reward_function | agent_type | focal - eaters at s=0 | focal - eaters at s=0.1 | focal - eaters at s=0.2 | focal - eaters at s=0.4 | focal - eaters at s=0.8 | focal - eaters at s=1 | focal - eaters at s=2 | focal - eaters at s=5 | effect_per_unit | break_even_sanction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| altruist | current | average | -2.281 | -2.161 | -2.041 | -1.801 | -1.321 | -1.081 | 0.118 | 3.718 | 1.200 | 1.901 |
| altruist | current | egalitarian | -2.281 | -1.925 | -1.569 | -0.857 | 0.567 | 1.279 | 4.840 | 15.521 | 3.560 | 0.641 |
| altruist | current | majoritarian | -2.281 | -2.188 | -2.094 | -1.907 | -1.533 | -1.346 | -0.412 | 2.393 | 0.935 | 2.440 |
| altruist | current | maximin | -2.281 | -2.172 | -2.062 | -1.843 | -1.406 | -1.187 | -0.093 | 3.190 | 1.094 | 2.085 |
| altruist | current | optimist | -2.281 | -2.426 | -2.571 | -2.861 | -3.442 | -3.732 | -5.183 | -9.535 | -1.451 |  |
| altruist | current | utilitarian | -2.281 | -2.387 | -2.492 | -2.703 | -3.125 | -3.337 | -4.392 | -7.559 | -1.056 |  |
| altruist | current | veto | -2.281 | -1.933 | -1.586 | -0.890 | 0.501 | 1.197 | 4.674 | 15.107 | 3.478 | 0.656 |
| altruist | nonnegative | average | -2.695 | -2.532 | -2.368 | -2.041 | -1.387 | -1.060 | 0.575 | 5.479 | 1.635 | 1.648 |
| altruist | nonnegative | egalitarian | -2.695 | -2.522 | -2.348 | -2.002 | -1.309 | -0.962 | 0.770 | 5.968 | 1.733 | 1.555 |
| altruist | nonnegative | majoritarian | -2.695 | -2.535 | -2.374 | -2.053 | -1.412 | -1.091 | 0.513 | 5.324 | 1.604 | 1.680 |
| altruist | nonnegative | maximin | -2.695 | -2.519 | -2.342 | -1.990 | -1.284 | -0.932 | 0.832 | 6.122 | 1.763 | 1.528 |
| altruist | nonnegative | optimist | -2.695 | -2.773 | -2.851 | -3.008 | -3.320 | -3.477 | -4.258 | -6.603 | -0.782 |  |
| altruist | nonnegative | utilitarian | -2.695 | -2.801 | -2.906 | -3.117 | -3.539 | -3.751 | -4.806 | -7.973 | -1.056 |  |
| altruist | nonnegative | veto | -2.695 | -2.527 | -2.358 | -2.022 | -1.349 | -1.012 | 0.670 | 5.718 | 1.683 | 1.602 |
| altruist | suggested | average | -2.931 | -2.811 | -2.691 | -2.451 | -1.972 | -1.732 | -0.532 | 3.067 | 1.200 | 2.443 |
| altruist | suggested | egalitarian | -2.931 | -2.575 | -2.219 | -1.507 | -0.083 | 0.629 | 4.190 | 14.871 | 3.560 | 0.823 |
| altruist | suggested | majoritarian | -2.931 | -2.838 | -2.744 | -2.557 | -2.183 | -1.997 | -1.062 | 1.742 | 0.935 | 3.136 |
| altruist | suggested | maximin | -2.931 | -2.822 | -2.712 | -2.494 | -2.056 | -1.837 | -0.743 | 2.540 | 1.094 | 2.679 |
| altruist | suggested | optimist | -2.931 | -3.076 | -3.221 | -3.512 | -4.092 | -4.382 | -5.833 | -10.185 | -1.451 |  |
| altruist | suggested | utilitarian | -2.931 | -3.037 | -3.142 | -3.354 | -3.776 | -3.987 | -5.042 | -8.209 | -1.056 |  |
| altruist | suggested | veto | -2.931 | -2.584 | -2.236 | -1.540 | -0.149 | 0.546 | 4.024 | 14.457 | 3.478 | 0.843 |
| altruist | suggested_alive | average | -3.026 | -2.906 | -2.786 | -2.546 | -2.066 | -1.826 | -0.626 | 2.973 | 1.200 | 2.522 |
| altruist | suggested_alive | egalitarian | -3.026 | -2.670 | -2.314 | -1.602 | -0.177 | 0.535 | 4.095 | 14.777 | 3.560 | 0.850 |
| altruist | suggested_alive | majoritarian | -3.026 | -2.932 | -2.839 | -2.652 | -2.278 | -2.091 | -1.156 | 1.648 | 0.935 | 3.237 |
| altruist | suggested_alive | maximin | -3.026 | -2.916 | -2.807 | -2.588 | -2.150 | -1.932 | -0.837 | 2.445 | 1.094 | 2.765 |
| altruist | suggested_alive | optimist | -3.026 | -3.171 | -3.316 | -3.606 | -4.186 | -4.477 | -5.927 | -10.280 | -1.451 |  |
| altruist | suggested_alive | utilitarian | -3.026 | -3.131 | -3.237 | -3.448 | -3.870 | -4.081 | -5.137 | -8.303 | -1.056 |  |
| altruist | suggested_alive | veto | -3.026 | -2.678 | -2.330 | -1.635 | -0.244 | 0.452 | 3.929 | 14.362 | 3.478 | 0.870 |
| altruist | suggested_death5 | average | -3.876 | -3.757 | -3.637 | -3.397 | -2.917 | -2.677 | -1.477 | 2.122 | 1.200 | 3.231 |
| altruist | suggested_death5 | egalitarian | -3.876 | -3.520 | -3.164 | -2.452 | -1.028 | -0.316 | 3.244 | 13.926 | 3.560 | 1.089 |
| altruist | suggested_death5 | majoritarian | -3.876 | -3.783 | -3.690 | -3.503 | -3.129 | -2.942 | -2.007 | 0.797 | 0.935 | 4.147 |
| altruist | suggested_death5 | maximin | -3.876 | -3.767 | -3.658 | -3.439 | -3.001 | -2.782 | -1.688 | 1.595 | 1.094 | 3.543 |
| altruist | suggested_death5 | optimist | -3.876 | -4.022 | -4.167 | -4.457 | -5.037 | -5.327 | -6.778 | -11.130 | -1.451 |  |
| altruist | suggested_death5 | utilitarian | -3.876 | -3.982 | -4.088 | -4.299 | -4.721 | -4.932 | -5.988 | -9.154 | -1.056 |  |
| altruist | suggested_death5 | veto | -3.876 | -3.529 | -3.181 | -2.485 | -1.094 | -0.399 | 3.079 | 13.511 | 3.478 | 1.115 |
| altruist | suggested_ethics_as_current | average | -2.392 | -2.272 | -2.152 | -1.912 | -1.433 | -1.193 | 0.007 | 3.606 | 1.200 | 1.994 |
| altruist | suggested_ethics_as_current | egalitarian | -2.392 | -2.036 | -1.680 | -0.968 | 0.456 | 1.168 | 4.729 | 15.410 | 3.560 | 0.672 |
| altruist | suggested_ethics_as_current | majoritarian | -2.392 | -2.299 | -2.205 | -2.018 | -1.645 | -1.458 | -0.523 | 2.281 | 0.935 | 2.559 |
| altruist | suggested_ethics_as_current | maximin | -2.392 | -2.283 | -2.173 | -1.955 | -1.517 | -1.298 | -0.204 | 3.079 | 1.094 | 2.186 |
| altruist | suggested_ethics_as_current | optimist | -2.392 | -2.537 | -2.682 | -2.973 | -3.553 | -3.843 | -5.294 | -9.646 | -1.451 |  |
| altruist | suggested_ethics_as_current | utilitarian | -2.392 | -2.498 | -2.603 | -2.815 | -3.237 | -3.448 | -4.503 | -7.670 | -1.056 |  |
| altruist | suggested_ethics_as_current | veto | -2.392 | -2.045 | -1.697 | -1.001 | 0.390 | 1.085 | 4.563 | 14.996 | 3.478 | 0.688 |
| altruist | suggested_forage05 | average | -3.459 | -3.339 | -3.219 | -2.979 | -2.499 | -2.259 | -1.060 | 2.540 | 1.200 | 2.883 |
| altruist | suggested_forage05 | egalitarian | -3.459 | -3.103 | -2.747 | -2.035 | -0.611 | 0.101 | 3.662 | 14.343 | 3.560 | 0.972 |
| altruist | suggested_forage05 | majoritarian | -3.459 | -3.366 | -3.272 | -3.085 | -2.711 | -2.524 | -1.590 | 1.215 | 0.935 | 3.700 |
| altruist | suggested_forage05 | maximin | -3.459 | -3.350 | -3.240 | -3.021 | -2.584 | -2.365 | -1.271 | 2.012 | 1.094 | 3.161 |
| altruist | suggested_forage05 | optimist | -3.459 | -3.604 | -3.749 | -4.039 | -4.620 | -4.910 | -6.361 | -10.713 | -1.451 |  |
| altruist | suggested_forage05 | utilitarian | -3.459 | -3.565 | -3.670 | -3.881 | -4.303 | -4.515 | -5.570 | -8.737 | -1.056 |  |
| altruist | suggested_forage05 | veto | -3.459 | -3.111 | -2.764 | -2.068 | -0.677 | 0.019 | 3.496 | 13.929 | 3.478 | 0.995 |
| altruist | suggested_forage08 | average | -3.776 | -3.656 | -3.536 | -3.296 | -2.816 | -2.576 | -1.376 | 2.223 | 1.200 | 3.147 |
| altruist | suggested_forage08 | egalitarian | -3.776 | -3.420 | -3.064 | -2.352 | -0.927 | -0.215 | 3.345 | 14.027 | 3.560 | 1.060 |
| altruist | suggested_forage08 | majoritarian | -3.776 | -3.682 | -3.589 | -3.402 | -3.028 | -2.841 | -1.906 | 0.898 | 0.935 | 4.039 |
| altruist | suggested_forage08 | maximin | -3.776 | -3.666 | -3.557 | -3.338 | -2.900 | -2.682 | -1.587 | 1.695 | 1.094 | 3.451 |
| altruist | suggested_forage08 | optimist | -3.776 | -3.921 | -4.066 | -4.356 | -4.936 | -5.226 | -6.677 | -11.030 | -1.451 |  |
| altruist | suggested_forage08 | utilitarian | -3.776 | -3.881 | -3.987 | -4.198 | -4.620 | -4.831 | -5.887 | -9.053 | -1.056 |  |
| altruist | suggested_forage08 | veto | -3.776 | -3.428 | -3.080 | -2.385 | -0.994 | -0.298 | 3.179 | 13.612 | 3.478 | 1.086 |
| altruist | suggested_positive_sanction | average | -2.931 | -2.768 | -2.604 | -2.277 | -1.623 | -1.296 | 0.338 | 5.243 | 1.635 | 1.793 |
| altruist | suggested_positive_sanction | egalitarian | -2.931 | -2.758 | -2.585 | -2.238 | -1.545 | -1.199 | 0.534 | 5.732 | 1.733 | 1.692 |
| altruist | suggested_positive_sanction | majoritarian | -2.931 | -2.771 | -2.611 | -2.290 | -1.648 | -1.327 | 0.276 | 5.088 | 1.604 | 1.828 |
| altruist | suggested_positive_sanction | maximin | -2.931 | -2.755 | -2.579 | -2.226 | -1.521 | -1.168 | 0.595 | 5.885 | 1.763 | 1.662 |
| altruist | suggested_positive_sanction | optimist | -2.931 | -3.009 | -3.088 | -3.244 | -3.557 | -3.713 | -4.495 | -6.840 | -0.782 |  |
| altruist | suggested_positive_sanction | utilitarian | -2.931 | -3.037 | -3.142 | -3.354 | -3.776 | -3.987 | -5.042 | -8.209 | -1.056 |  |
| altruist | suggested_positive_sanction | veto | -2.931 | -2.763 | -2.595 | -2.258 | -1.585 | -1.249 | 0.434 | 5.481 | 1.683 | 1.742 |
| altruist | suggested_shaping | average | -2.240 | -2.120 | -2.000 | -1.760 | -1.280 | -1.040 | 0.159 | 3.758 | 1.200 | 1.867 |
| altruist | suggested_shaping | egalitarian | -2.240 | -1.884 | -1.528 | -0.816 | 0.608 | 1.320 | 4.881 | 15.562 | 3.560 | 0.629 |
| altruist | suggested_shaping | majoritarian | -2.240 | -2.147 | -2.053 | -1.866 | -1.492 | -1.305 | -0.371 | 2.434 | 0.935 | 2.397 |
| altruist | suggested_shaping | maximin | -2.240 | -2.131 | -2.021 | -1.803 | -1.365 | -1.146 | -0.052 | 3.231 | 1.094 | 2.047 |
| altruist | suggested_shaping | optimist | -2.240 | -2.385 | -2.530 | -2.821 | -3.401 | -3.691 | -5.142 | -9.494 | -1.451 |  |
| altruist | suggested_shaping | utilitarian | -2.240 | -2.346 | -2.451 | -2.662 | -3.085 | -3.296 | -4.351 | -7.518 | -1.056 |  |
| altruist | suggested_shaping | veto | -2.240 | -1.892 | -1.545 | -0.849 | 0.542 | 1.237 | 4.715 | 15.148 | 3.478 | 0.644 |
| altruist | suggested_throw05 | average | -2.292 | -2.172 | -2.052 | -1.812 | -1.332 | -1.093 | 0.107 | 3.706 | 1.200 | 1.911 |
| altruist | suggested_throw05 | egalitarian | -2.292 | -1.936 | -1.580 | -0.868 | 0.556 | 1.268 | 4.829 | 15.510 | 3.560 | 0.644 |
| altruist | suggested_throw05 | majoritarian | -2.292 | -2.199 | -2.105 | -1.918 | -1.544 | -1.358 | -0.423 | 2.382 | 0.935 | 2.452 |
| altruist | suggested_throw05 | maximin | -2.292 | -2.183 | -2.073 | -1.855 | -1.417 | -1.198 | -0.104 | 3.179 | 1.094 | 2.095 |
| altruist | suggested_throw05 | optimist | -2.292 | -2.437 | -2.582 | -2.873 | -3.453 | -3.743 | -5.194 | -9.546 | -1.451 |  |
| altruist | suggested_throw05 | utilitarian | -2.292 | -2.398 | -2.503 | -2.714 | -3.137 | -3.348 | -4.403 | -7.570 | -1.056 |  |
| altruist | suggested_throw05 | veto | -2.292 | -1.945 | -1.597 | -0.901 | 0.490 | 1.185 | 4.663 | 15.096 | 3.478 | 0.659 |
| altruist | suggested_throw08 | average | -1.909 | -1.789 | -1.669 | -1.429 | -0.949 | -0.709 | 0.491 | 4.090 | 1.200 | 1.591 |
| altruist | suggested_throw08 | egalitarian | -1.909 | -1.553 | -1.197 | -0.485 | 0.940 | 1.652 | 5.212 | 15.894 | 3.560 | 0.536 |
| altruist | suggested_throw08 | majoritarian | -1.909 | -1.815 | -1.722 | -1.535 | -1.161 | -0.974 | -0.039 | 2.765 | 0.935 | 2.042 |
| altruist | suggested_throw08 | maximin | -1.909 | -1.799 | -1.690 | -1.471 | -1.033 | -0.815 | 0.280 | 3.562 | 1.094 | 1.744 |
| altruist | suggested_throw08 | optimist | -1.909 | -2.054 | -2.199 | -2.489 | -3.069 | -3.360 | -4.810 | -9.163 | -1.451 |  |
| altruist | suggested_throw08 | utilitarian | -1.909 | -2.014 | -2.120 | -2.331 | -2.753 | -2.964 | -4.020 | -7.186 | -1.056 |  |
| altruist | suggested_throw08 | veto | -1.909 | -1.561 | -1.213 | -0.518 | 0.873 | 1.569 | 5.046 | 15.479 | 3.478 | 0.549 |
| altruist_eater | current | average | -2.008 | -1.860 | -1.712 | -1.416 | -0.825 | -0.529 | 0.950 | 5.387 | 1.479 | 1.358 |
| altruist_eater | current | egalitarian | -2.008 | -1.597 | -1.187 | -0.365 | 1.277 | 2.099 | 6.205 | 18.524 | 4.106 | 0.489 |
| altruist_eater | current | majoritarian | -2.008 | -1.896 | -1.784 | -1.560 | -1.112 | -0.889 | 0.231 | 3.588 | 1.119 | 1.794 |
| altruist_eater | current | maximin | -2.008 | -1.869 | -1.731 | -1.454 | -0.899 | -0.622 | 0.763 | 4.920 | 1.386 | 1.449 |
| altruist_eater | current | optimist | -2.008 | -2.161 | -2.315 | -2.621 | -3.235 | -3.542 | -5.076 | -9.678 | -1.534 |  |
| altruist_eater | current | utilitarian | -2.008 | -2.113 | -2.219 | -2.430 | -2.852 | -3.063 | -4.118 | -7.282 | -1.055 |  |
| altruist_eater | current | veto | -2.008 | -1.609 | -1.209 | -0.411 | 1.185 | 1.984 | 5.975 | 17.950 | 3.992 | 0.503 |
| altruist_eater | nonnegative | average | -2.421 | -2.226 | -2.032 | -1.643 | -0.865 | -0.476 | 1.469 | 7.303 | 1.945 | 1.245 |
| altruist_eater | nonnegative | egalitarian | -2.421 | -2.219 | -2.017 | -1.614 | -0.807 | -0.404 | 1.613 | 7.663 | 2.017 | 1.200 |
| altruist_eater | nonnegative | majoritarian | -2.421 | -2.236 | -2.052 | -1.684 | -0.946 | -0.578 | 1.265 | 6.794 | 1.843 | 1.313 |
| altruist_eater | nonnegative | maximin | -2.421 | -2.210 | -1.999 | -1.577 | -0.733 | -0.311 | 1.798 | 8.126 | 2.109 | 1.148 |
| altruist_eater | nonnegative | optimist | -2.421 | -2.502 | -2.583 | -2.745 | -3.069 | -3.231 | -4.041 | -6.472 | -0.810 |  |
| altruist_eater | nonnegative | utilitarian | -2.421 | -2.526 | -2.632 | -2.843 | -3.265 | -3.476 | -4.530 | -7.695 | -1.055 |  |
| altruist_eater | nonnegative | veto | -2.421 | -2.225 | -2.030 | -1.640 | -0.859 | -0.468 | 1.484 | 7.342 | 1.953 | 1.240 |
| altruist_eater | suggested | average | -2.638 | -2.490 | -2.343 | -2.047 | -1.455 | -1.159 | 0.320 | 4.757 | 1.479 | 1.784 |
| altruist_eater | suggested | egalitarian | -2.638 | -2.228 | -1.817 | -0.996 | 0.647 | 1.468 | 5.574 | 17.894 | 4.106 | 0.642 |
| altruist_eater | suggested | majoritarian | -2.638 | -2.526 | -2.415 | -2.191 | -1.743 | -1.519 | -0.400 | 2.958 | 1.119 | 2.357 |
| altruist_eater | suggested | maximin | -2.638 | -2.500 | -2.361 | -2.084 | -1.530 | -1.253 | 0.133 | 4.289 | 1.386 | 1.904 |
| altruist_eater | suggested | optimist | -2.638 | -2.792 | -2.945 | -3.252 | -3.866 | -4.172 | -5.707 | -10.309 | -1.534 |  |
| altruist_eater | suggested | utilitarian | -2.638 | -2.744 | -2.849 | -3.060 | -3.482 | -3.693 | -4.748 | -7.913 | -1.055 |  |
| altruist_eater | suggested | veto | -2.638 | -2.239 | -1.840 | -1.042 | 0.555 | 1.353 | 5.345 | 17.319 | 3.992 | 0.661 |
| altruist_eater | suggested_alive | average | -2.725 | -2.577 | -2.430 | -2.134 | -1.542 | -1.246 | 0.233 | 4.670 | 1.479 | 1.843 |
| altruist_eater | suggested_alive | egalitarian | -2.725 | -2.315 | -1.904 | -1.083 | 0.560 | 1.381 | 5.487 | 17.807 | 4.106 | 0.664 |
| altruist_eater | suggested_alive | majoritarian | -2.725 | -2.613 | -2.502 | -2.278 | -1.830 | -1.606 | -0.487 | 2.871 | 1.119 | 2.435 |
| altruist_eater | suggested_alive | maximin | -2.725 | -2.587 | -2.448 | -2.171 | -1.617 | -1.340 | 0.046 | 4.202 | 1.386 | 1.967 |
| altruist_eater | suggested_alive | optimist | -2.725 | -2.879 | -3.032 | -3.339 | -3.953 | -4.259 | -5.794 | -10.396 | -1.534 |  |
| altruist_eater | suggested_alive | utilitarian | -2.725 | -2.831 | -2.936 | -3.147 | -3.569 | -3.780 | -4.835 | -8.000 | -1.055 |  |
| altruist_eater | suggested_alive | veto | -2.725 | -2.326 | -1.927 | -1.129 | 0.468 | 1.266 | 5.258 | 17.232 | 3.992 | 0.683 |
| altruist_eater | suggested_death5 | average | -3.509 | -3.361 | -3.213 | -2.917 | -2.326 | -2.030 | -0.551 | 3.886 | 1.479 | 2.372 |
| altruist_eater | suggested_death5 | egalitarian | -3.509 | -3.098 | -2.688 | -1.866 | -0.224 | 0.598 | 4.704 | 17.023 | 4.106 | 0.854 |
| altruist_eater | suggested_death5 | majoritarian | -3.509 | -3.397 | -3.285 | -3.061 | -2.614 | -2.390 | -1.271 | 2.087 | 1.119 | 3.135 |
| altruist_eater | suggested_death5 | maximin | -3.509 | -3.370 | -3.232 | -2.955 | -2.400 | -2.123 | -0.738 | 3.419 | 1.386 | 2.532 |
| altruist_eater | suggested_death5 | optimist | -3.509 | -3.662 | -3.816 | -4.123 | -4.736 | -5.043 | -6.577 | -11.180 | -1.534 |  |
| altruist_eater | suggested_death5 | utilitarian | -3.509 | -3.614 | -3.720 | -3.931 | -4.353 | -4.564 | -5.619 | -8.783 | -1.055 |  |
| altruist_eater | suggested_death5 | veto | -3.509 | -3.110 | -2.711 | -1.912 | -0.316 | 0.483 | 4.474 | 16.449 | 3.992 | 0.879 |
| altruist_eater | suggested_ethics_as_current | average | -2.154 | -2.006 | -1.858 | -1.563 | -0.971 | -0.675 | 0.804 | 5.241 | 1.479 | 1.457 |
| altruist_eater | suggested_ethics_as_current | egalitarian | -2.154 | -1.744 | -1.333 | -0.512 | 1.131 | 1.952 | 6.059 | 18.378 | 4.106 | 0.525 |
| altruist_eater | suggested_ethics_as_current | majoritarian | -2.154 | -2.042 | -1.930 | -1.707 | -1.259 | -1.035 | 0.084 | 3.442 | 1.119 | 1.925 |
| altruist_eater | suggested_ethics_as_current | maximin | -2.154 | -2.016 | -1.877 | -1.600 | -1.046 | -0.769 | 0.617 | 4.774 | 1.386 | 1.555 |
| altruist_eater | suggested_ethics_as_current | optimist | -2.154 | -2.308 | -2.461 | -2.768 | -3.382 | -3.688 | -5.222 | -9.825 | -1.534 |  |
| altruist_eater | suggested_ethics_as_current | utilitarian | -2.154 | -2.260 | -2.365 | -2.576 | -2.998 | -3.209 | -4.264 | -7.429 | -1.055 |  |
| altruist_eater | suggested_ethics_as_current | veto | -2.154 | -1.755 | -1.356 | -0.558 | 1.039 | 1.837 | 5.829 | 17.804 | 3.992 | 0.540 |
| altruist_eater | suggested_forage05 | average | -3.166 | -3.018 | -2.870 | -2.574 | -1.983 | -1.687 | -0.208 | 4.229 | 1.479 | 2.140 |
| altruist_eater | suggested_forage05 | egalitarian | -3.166 | -2.755 | -2.345 | -1.523 | 0.119 | 0.941 | 5.047 | 17.366 | 4.106 | 0.771 |
| altruist_eater | suggested_forage05 | majoritarian | -3.166 | -3.054 | -2.942 | -2.718 | -2.270 | -2.047 | -0.927 | 2.430 | 1.119 | 2.829 |
| altruist_eater | suggested_forage05 | maximin | -3.166 | -3.027 | -2.889 | -2.612 | -2.057 | -1.780 | -0.395 | 3.762 | 1.386 | 2.285 |
| altruist_eater | suggested_forage05 | optimist | -3.166 | -3.319 | -3.473 | -3.779 | -4.393 | -4.700 | -6.234 | -10.836 | -1.534 |  |
| altruist_eater | suggested_forage05 | utilitarian | -3.166 | -3.271 | -3.377 | -3.588 | -4.010 | -4.221 | -5.276 | -8.440 | -1.055 |  |
| altruist_eater | suggested_forage05 | veto | -3.166 | -2.767 | -2.367 | -1.569 | 0.027 | 0.826 | 4.817 | 16.792 | 3.992 | 0.793 |
| altruist_eater | suggested_forage08 | average | -3.482 | -3.334 | -3.186 | -2.891 | -2.299 | -2.003 | -0.524 | 3.913 | 1.479 | 2.354 |
| altruist_eater | suggested_forage08 | egalitarian | -3.482 | -3.072 | -2.661 | -1.840 | -0.197 | 0.624 | 4.731 | 17.050 | 4.106 | 0.848 |
| altruist_eater | suggested_forage08 | majoritarian | -3.482 | -3.370 | -3.258 | -3.035 | -2.587 | -2.363 | -1.244 | 2.114 | 1.119 | 3.111 |
| altruist_eater | suggested_forage08 | maximin | -3.482 | -3.344 | -3.205 | -2.928 | -2.374 | -2.097 | -0.711 | 3.446 | 1.386 | 2.513 |
| altruist_eater | suggested_forage08 | optimist | -3.482 | -3.636 | -3.789 | -4.096 | -4.710 | -5.016 | -6.551 | -11.153 | -1.534 |  |
| altruist_eater | suggested_forage08 | utilitarian | -3.482 | -3.588 | -3.693 | -3.904 | -4.326 | -4.537 | -5.592 | -8.757 | -1.055 |  |
| altruist_eater | suggested_forage08 | veto | -3.482 | -3.083 | -2.684 | -1.886 | -0.289 | 0.509 | 4.501 | 16.475 | 3.992 | 0.872 |
| altruist_eater | suggested_positive_sanction | average | -2.638 | -2.444 | -2.249 | -1.860 | -1.083 | -0.694 | 1.251 | 7.085 | 1.945 | 1.357 |
| altruist_eater | suggested_positive_sanction | egalitarian | -2.638 | -2.437 | -2.235 | -1.832 | -1.025 | -0.622 | 1.395 | 7.445 | 2.017 | 1.308 |
| altruist_eater | suggested_positive_sanction | majoritarian | -2.638 | -2.454 | -2.270 | -1.901 | -1.164 | -0.795 | 1.048 | 6.577 | 1.843 | 1.432 |
| altruist_eater | suggested_positive_sanction | maximin | -2.638 | -2.427 | -2.216 | -1.795 | -0.951 | -0.529 | 1.580 | 7.908 | 2.109 | 1.251 |
| altruist_eater | suggested_positive_sanction | optimist | -2.638 | -2.719 | -2.800 | -2.962 | -3.287 | -3.449 | -4.259 | -6.690 | -0.810 |  |
| altruist_eater | suggested_positive_sanction | utilitarian | -2.638 | -2.744 | -2.849 | -3.060 | -3.482 | -3.693 | -4.748 | -7.913 | -1.055 |  |
| altruist_eater | suggested_positive_sanction | veto | -2.638 | -2.443 | -2.248 | -1.857 | -1.076 | -0.686 | 1.267 | 7.124 | 1.953 | 1.351 |
| altruist_eater | suggested_shaping | average | -1.729 | -1.581 | -1.433 | -1.137 | -0.546 | -0.250 | 1.229 | 5.666 | 1.479 | 1.169 |
| altruist_eater | suggested_shaping | egalitarian | -1.729 | -1.318 | -0.908 | -0.087 | 1.556 | 2.377 | 6.484 | 18.803 | 4.106 | 0.421 |
| altruist_eater | suggested_shaping | majoritarian | -1.729 | -1.617 | -1.505 | -1.281 | -0.834 | -0.610 | 0.509 | 3.867 | 1.119 | 1.545 |
| altruist_eater | suggested_shaping | maximin | -1.729 | -1.591 | -1.452 | -1.175 | -0.621 | -0.344 | 1.042 | 5.199 | 1.386 | 1.248 |
| altruist_eater | suggested_shaping | optimist | -1.729 | -1.883 | -2.036 | -2.343 | -2.956 | -3.263 | -4.797 | -9.400 | -1.534 |  |
| altruist_eater | suggested_shaping | utilitarian | -1.729 | -1.835 | -1.940 | -2.151 | -2.573 | -2.784 | -3.839 | -7.004 | -1.055 |  |
| altruist_eater | suggested_shaping | veto | -1.729 | -1.330 | -0.931 | -0.132 | 1.464 | 2.262 | 6.254 | 18.229 | 3.992 | 0.433 |
| altruist_eater | suggested_throw05 | average | -1.965 | -1.817 | -1.669 | -1.373 | -0.781 | -0.485 | 0.994 | 5.431 | 1.479 | 1.328 |
| altruist_eater | suggested_throw05 | egalitarian | -1.965 | -1.554 | -1.143 | -0.322 | 1.321 | 2.142 | 6.248 | 18.568 | 4.106 | 0.478 |
| altruist_eater | suggested_throw05 | majoritarian | -1.965 | -1.853 | -1.741 | -1.517 | -1.069 | -0.845 | 0.274 | 3.631 | 1.119 | 1.755 |
| altruist_eater | suggested_throw05 | maximin | -1.965 | -1.826 | -1.687 | -1.410 | -0.856 | -0.579 | 0.807 | 4.963 | 1.386 | 1.418 |
| altruist_eater | suggested_throw05 | optimist | -1.965 | -2.118 | -2.271 | -2.578 | -3.192 | -3.499 | -5.033 | -9.635 | -1.534 |  |
| altruist_eater | suggested_throw05 | utilitarian | -1.965 | -2.070 | -2.175 | -2.386 | -2.808 | -3.019 | -4.074 | -7.239 | -1.055 |  |
| altruist_eater | suggested_throw05 | veto | -1.965 | -1.565 | -1.166 | -0.368 | 1.229 | 2.027 | 6.019 | 17.993 | 3.992 | 0.492 |
| altruist_eater | suggested_throw08 | average | -1.560 | -1.412 | -1.264 | -0.969 | -0.377 | -0.081 | 1.398 | 5.835 | 1.479 | 1.055 |
| altruist_eater | suggested_throw08 | egalitarian | -1.560 | -1.150 | -0.739 | 0.082 | 1.725 | 2.546 | 6.653 | 18.972 | 4.106 | 0.380 |
| altruist_eater | suggested_throw08 | majoritarian | -1.560 | -1.448 | -1.336 | -1.113 | -0.665 | -0.441 | 0.678 | 4.036 | 1.119 | 1.394 |
| altruist_eater | suggested_throw08 | maximin | -1.560 | -1.422 | -1.283 | -1.006 | -0.452 | -0.175 | 1.211 | 5.368 | 1.386 | 1.126 |
| altruist_eater | suggested_throw08 | optimist | -1.560 | -1.714 | -1.867 | -2.174 | -2.787 | -3.094 | -4.628 | -9.231 | -1.534 |  |
| altruist_eater | suggested_throw08 | utilitarian | -1.560 | -1.666 | -1.771 | -1.982 | -2.404 | -2.615 | -3.670 | -6.835 | -1.055 |  |
| altruist_eater | suggested_throw08 | veto | -1.560 | -1.161 | -0.762 | 0.036 | 1.633 | 2.431 | 6.423 | 18.398 | 3.992 | 0.391 |
| sharer | current | average | -1.288 | -1.114 | -0.940 | -0.593 | 0.101 | 0.449 | 2.185 | 7.394 | 1.736 | 0.742 |
| sharer | current | egalitarian | -1.288 | -0.882 | -0.477 | 0.334 | 1.956 | 2.766 | 6.820 | 18.982 | 4.054 | 0.318 |
| sharer | current | majoritarian | -1.288 | -1.115 | -0.942 | -0.596 | 0.095 | 0.441 | 2.170 | 7.356 | 1.729 | 0.745 |
| sharer | current | maximin | -1.288 | -1.102 | -0.916 | -0.544 | 0.199 | 0.571 | 2.429 | 8.004 | 1.858 | 0.693 |
| sharer | current | optimist | -1.288 | -1.323 | -1.358 | -1.429 | -1.571 | -1.641 | -1.995 | -3.056 | -0.354 |  |
| sharer | current | utilitarian | -1.288 | -1.358 | -1.428 | -1.569 | -1.850 | -1.991 | -2.694 | -4.804 | -0.703 |  |
| sharer | current | veto | -1.288 | -0.886 | -0.485 | 0.317 | 1.922 | 2.725 | 6.737 | 18.775 | 4.012 | 0.321 |
| sharer | nonnegative | average | -1.461 | -1.287 | -1.114 | -0.766 | -0.072 | 0.275 | 2.012 | 7.221 | 1.736 | 0.841 |
| sharer | nonnegative | egalitarian | -1.461 | -1.274 | -1.087 | -0.713 | 0.036 | 0.410 | 2.281 | 7.894 | 1.871 | 0.781 |
| sharer | nonnegative | majoritarian | -1.461 | -1.288 | -1.115 | -0.769 | -0.078 | 0.268 | 1.997 | 7.183 | 1.729 | 0.845 |
| sharer | nonnegative | maximin | -1.461 | -1.275 | -1.089 | -0.718 | 0.026 | 0.397 | 2.256 | 7.830 | 1.858 | 0.786 |
| sharer | nonnegative | optimist | -1.461 | -1.496 | -1.532 | -1.602 | -1.744 | -1.815 | -2.168 | -3.229 | -0.354 |  |
| sharer | nonnegative | utilitarian | -1.461 | -1.531 | -1.602 | -1.742 | -2.024 | -2.164 | -2.868 | -4.978 | -0.703 |  |
| sharer | nonnegative | veto | -1.461 | -1.278 | -1.095 | -0.729 | 0.003 | 0.368 | 2.198 | 7.686 | 1.829 | 0.799 |
| sharer | suggested | average | -1.600 | -1.426 | -1.253 | -0.905 | -0.211 | 0.136 | 1.873 | 7.082 | 1.736 | 0.921 |
| sharer | suggested | egalitarian | -1.600 | -1.194 | -0.789 | 0.022 | 1.643 | 2.454 | 6.508 | 18.670 | 4.054 | 0.395 |
| sharer | suggested | majoritarian | -1.600 | -1.427 | -1.254 | -0.908 | -0.217 | 0.129 | 1.858 | 7.044 | 1.729 | 0.925 |
| sharer | suggested | maximin | -1.600 | -1.414 | -1.228 | -0.857 | -0.113 | 0.258 | 2.117 | 7.691 | 1.858 | 0.861 |
| sharer | suggested | optimist | -1.600 | -1.635 | -1.671 | -1.741 | -1.883 | -1.954 | -2.307 | -3.368 | -0.354 |  |
| sharer | suggested | utilitarian | -1.600 | -1.670 | -1.740 | -1.881 | -2.162 | -2.303 | -3.006 | -5.116 | -0.703 |  |
| sharer | suggested | veto | -1.600 | -1.199 | -0.797 | 0.005 | 1.610 | 2.413 | 6.425 | 18.463 | 4.012 | 0.399 |
| sharer | suggested_alive | average | -1.655 | -1.482 | -1.308 | -0.961 | -0.266 | 0.081 | 1.817 | 7.026 | 1.736 | 0.953 |
| sharer | suggested_alive | egalitarian | -1.655 | -1.250 | -0.845 | -0.034 | 1.588 | 2.399 | 6.453 | 18.615 | 4.054 | 0.408 |
| sharer | suggested_alive | majoritarian | -1.655 | -1.482 | -1.310 | -0.964 | -0.272 | 0.073 | 1.802 | 6.988 | 1.729 | 0.958 |
| sharer | suggested_alive | maximin | -1.655 | -1.470 | -1.284 | -0.912 | -0.169 | 0.203 | 2.061 | 7.636 | 1.858 | 0.891 |
| sharer | suggested_alive | optimist | -1.655 | -1.691 | -1.726 | -1.797 | -1.938 | -2.009 | -2.363 | -3.424 | -0.354 |  |
| sharer | suggested_alive | utilitarian | -1.655 | -1.726 | -1.796 | -1.937 | -2.218 | -2.359 | -3.062 | -5.172 | -0.703 |  |
| sharer | suggested_alive | veto | -1.655 | -1.254 | -0.853 | -0.050 | 1.555 | 2.357 | 6.370 | 18.407 | 4.012 | 0.413 |
| sharer | suggested_death5 | average | -2.155 | -1.982 | -1.808 | -1.461 | -0.766 | -0.419 | 1.317 | 6.526 | 1.736 | 1.241 |
| sharer | suggested_death5 | egalitarian | -2.155 | -1.750 | -1.345 | -0.534 | 1.088 | 1.899 | 5.953 | 18.115 | 4.054 | 0.532 |
| sharer | suggested_death5 | majoritarian | -2.155 | -1.983 | -1.810 | -1.464 | -0.772 | -0.427 | 1.302 | 6.488 | 1.729 | 1.247 |
| sharer | suggested_death5 | maximin | -2.155 | -1.970 | -1.784 | -1.412 | -0.669 | -0.297 | 1.561 | 7.136 | 1.858 | 1.160 |
| sharer | suggested_death5 | optimist | -2.155 | -2.191 | -2.226 | -2.297 | -2.438 | -2.509 | -2.863 | -3.924 | -0.354 |  |
| sharer | suggested_death5 | utilitarian | -2.155 | -2.226 | -2.296 | -2.437 | -2.718 | -2.859 | -3.562 | -5.672 | -0.703 |  |
| sharer | suggested_death5 | veto | -2.155 | -1.754 | -1.353 | -0.550 | 1.055 | 1.857 | 5.870 | 17.907 | 4.012 | 0.537 |
| sharer | suggested_ethics_as_current | average | -1.308 | -1.134 | -0.960 | -0.613 | 0.081 | 0.429 | 2.165 | 7.374 | 1.736 | 0.753 |
| sharer | suggested_ethics_as_current | egalitarian | -1.308 | -0.902 | -0.497 | 0.314 | 1.936 | 2.746 | 6.800 | 18.962 | 4.054 | 0.323 |
| sharer | suggested_ethics_as_current | majoritarian | -1.308 | -1.135 | -0.962 | -0.616 | 0.075 | 0.421 | 2.150 | 7.336 | 1.729 | 0.756 |
| sharer | suggested_ethics_as_current | maximin | -1.308 | -1.122 | -0.936 | -0.564 | 0.179 | 0.551 | 2.409 | 7.983 | 1.858 | 0.704 |
| sharer | suggested_ethics_as_current | optimist | -1.308 | -1.343 | -1.378 | -1.449 | -1.591 | -1.661 | -2.015 | -3.076 | -0.354 |  |
| sharer | suggested_ethics_as_current | utilitarian | -1.308 | -1.378 | -1.448 | -1.589 | -1.870 | -2.011 | -2.714 | -4.824 | -0.703 |  |
| sharer | suggested_ethics_as_current | veto | -1.308 | -0.906 | -0.505 | 0.297 | 1.902 | 2.705 | 6.717 | 18.755 | 4.012 | 0.326 |
| sharer | suggested_forage05 | average | -1.951 | -1.778 | -1.604 | -1.257 | -0.562 | -0.215 | 1.521 | 6.730 | 1.736 | 1.124 |
| sharer | suggested_forage05 | egalitarian | -1.951 | -1.546 | -1.141 | -0.330 | 1.292 | 2.103 | 6.157 | 18.319 | 4.054 | 0.481 |
| sharer | suggested_forage05 | majoritarian | -1.951 | -1.779 | -1.606 | -1.260 | -0.568 | -0.223 | 1.506 | 6.692 | 1.729 | 1.129 |
| sharer | suggested_forage05 | maximin | -1.951 | -1.766 | -1.580 | -1.208 | -0.465 | -0.093 | 1.765 | 7.340 | 1.858 | 1.050 |
| sharer | suggested_forage05 | optimist | -1.951 | -1.987 | -2.022 | -2.093 | -2.234 | -2.305 | -2.659 | -3.720 | -0.354 |  |
| sharer | suggested_forage05 | utilitarian | -1.951 | -2.022 | -2.092 | -2.233 | -2.514 | -2.655 | -3.358 | -5.468 | -0.703 |  |
| sharer | suggested_forage05 | veto | -1.951 | -1.550 | -1.149 | -0.346 | 1.259 | 2.061 | 6.074 | 18.111 | 4.012 | 0.486 |
| sharer | suggested_forage08 | average | -2.162 | -1.989 | -1.815 | -1.468 | -0.773 | -0.426 | 1.310 | 6.519 | 1.736 | 1.245 |
| sharer | suggested_forage08 | egalitarian | -2.162 | -1.757 | -1.352 | -0.541 | 1.081 | 1.892 | 5.946 | 18.108 | 4.054 | 0.533 |
| sharer | suggested_forage08 | majoritarian | -2.162 | -1.990 | -1.817 | -1.471 | -0.779 | -0.434 | 1.295 | 6.481 | 1.729 | 1.251 |
| sharer | suggested_forage08 | maximin | -2.162 | -1.977 | -1.791 | -1.419 | -0.676 | -0.304 | 1.554 | 7.129 | 1.858 | 1.164 |
| sharer | suggested_forage08 | optimist | -2.162 | -2.198 | -2.233 | -2.304 | -2.445 | -2.516 | -2.870 | -3.931 | -0.354 |  |
| sharer | suggested_forage08 | utilitarian | -2.162 | -2.233 | -2.303 | -2.444 | -2.725 | -2.866 | -3.569 | -5.679 | -0.703 |  |
| sharer | suggested_forage08 | veto | -2.162 | -1.761 | -1.360 | -0.557 | 1.048 | 1.850 | 5.863 | 17.900 | 4.012 | 0.539 |
| sharer | suggested_positive_sanction | average | -1.600 | -1.426 | -1.253 | -0.905 | -0.211 | 0.136 | 1.873 | 7.082 | 1.736 | 0.921 |
| sharer | suggested_positive_sanction | egalitarian | -1.600 | -1.413 | -1.226 | -0.851 | -0.103 | 0.271 | 2.142 | 7.755 | 1.871 | 0.855 |
| sharer | suggested_positive_sanction | majoritarian | -1.600 | -1.427 | -1.254 | -0.908 | -0.217 | 0.129 | 1.858 | 7.044 | 1.729 | 0.925 |
| sharer | suggested_positive_sanction | maximin | -1.600 | -1.414 | -1.228 | -0.857 | -0.113 | 0.258 | 2.117 | 7.691 | 1.858 | 0.861 |
| sharer | suggested_positive_sanction | optimist | -1.600 | -1.635 | -1.671 | -1.741 | -1.883 | -1.954 | -2.307 | -3.368 | -0.354 |  |
| sharer | suggested_positive_sanction | utilitarian | -1.600 | -1.670 | -1.740 | -1.881 | -2.162 | -2.303 | -3.006 | -5.116 | -0.703 |  |
| sharer | suggested_positive_sanction | veto | -1.600 | -1.417 | -1.234 | -0.868 | -0.136 | 0.230 | 2.059 | 7.547 | 1.829 | 0.875 |
| sharer | suggested_shaping | average | -1.325 | -1.151 | -0.977 | -0.630 | 0.064 | 0.412 | 2.148 | 7.357 | 1.736 | 0.763 |
| sharer | suggested_shaping | egalitarian | -1.325 | -0.919 | -0.514 | 0.297 | 1.919 | 2.729 | 6.783 | 18.945 | 4.054 | 0.327 |
| sharer | suggested_shaping | majoritarian | -1.325 | -1.152 | -0.979 | -0.633 | 0.058 | 0.404 | 2.133 | 7.319 | 1.729 | 0.766 |
| sharer | suggested_shaping | maximin | -1.325 | -1.139 | -0.953 | -0.581 | 0.162 | 0.534 | 2.392 | 7.967 | 1.858 | 0.713 |
| sharer | suggested_shaping | optimist | -1.325 | -1.360 | -1.395 | -1.466 | -1.608 | -1.678 | -2.032 | -3.093 | -0.354 |  |
| sharer | suggested_shaping | utilitarian | -1.325 | -1.395 | -1.465 | -1.606 | -1.887 | -2.028 | -2.731 | -4.841 | -0.703 |  |
| sharer | suggested_shaping | veto | -1.325 | -0.923 | -0.522 | 0.280 | 1.885 | 2.688 | 6.700 | 18.738 | 4.012 | 0.330 |
| sharer | suggested_throw05 | average | -1.228 | -1.054 | -0.881 | -0.534 | 0.161 | 0.508 | 2.245 | 7.453 | 1.736 | 0.707 |
| sharer | suggested_throw05 | egalitarian | -1.228 | -0.823 | -0.417 | 0.394 | 2.015 | 2.826 | 6.880 | 19.042 | 4.054 | 0.303 |
| sharer | suggested_throw05 | majoritarian | -1.228 | -1.055 | -0.882 | -0.537 | 0.155 | 0.501 | 2.229 | 7.416 | 1.729 | 0.710 |
| sharer | suggested_throw05 | maximin | -1.228 | -1.042 | -0.856 | -0.485 | 0.259 | 0.630 | 2.488 | 8.063 | 1.858 | 0.661 |
| sharer | suggested_throw05 | optimist | -1.228 | -1.263 | -1.299 | -1.370 | -1.511 | -1.582 | -1.935 | -2.997 | -0.354 |  |
| sharer | suggested_throw05 | utilitarian | -1.228 | -1.298 | -1.369 | -1.509 | -1.791 | -1.931 | -2.635 | -4.745 | -0.703 |  |
| sharer | suggested_throw05 | veto | -1.228 | -0.827 | -0.426 | 0.377 | 1.982 | 2.784 | 6.797 | 18.834 | 4.012 | 0.306 |
| sharer | suggested_throw08 | average | -1.005 | -0.831 | -0.658 | -0.311 | 0.384 | 0.731 | 2.468 | 7.676 | 1.736 | 0.579 |
| sharer | suggested_throw08 | egalitarian | -1.005 | -0.600 | -0.194 | 0.617 | 2.238 | 3.049 | 7.103 | 19.265 | 4.054 | 0.248 |
| sharer | suggested_throw08 | majoritarian | -1.005 | -0.832 | -0.659 | -0.314 | 0.378 | 0.724 | 2.453 | 7.639 | 1.729 | 0.581 |
| sharer | suggested_throw08 | maximin | -1.005 | -0.819 | -0.633 | -0.262 | 0.482 | 0.853 | 2.711 | 8.286 | 1.858 | 0.541 |
| sharer | suggested_throw08 | optimist | -1.005 | -1.040 | -1.076 | -1.146 | -1.288 | -1.359 | -1.712 | -2.773 | -0.354 |  |
| sharer | suggested_throw08 | utilitarian | -1.005 | -1.075 | -1.146 | -1.286 | -1.568 | -1.708 | -2.412 | -4.522 | -0.703 |  |
| sharer | suggested_throw08 | veto | -1.005 | -0.604 | -0.203 | 0.600 | 2.205 | 3.007 | 7.020 | 19.057 | 4.012 | 0.250 |
| sharer_hoarder | current | average | -1.927 | -1.845 | -1.763 | -1.600 | -1.272 | -1.109 | -0.290 | 2.166 | 0.819 | 2.354 |
| sharer_hoarder | current | egalitarian | -1.927 | -1.731 | -1.535 | -1.143 | -0.359 | 0.033 | 1.992 | 7.872 | 1.960 | 0.983 |
| sharer_hoarder | current | majoritarian | -1.927 | -1.842 | -1.757 | -1.587 | -1.247 | -1.077 | -0.227 | 2.323 | 0.850 | 2.267 |
| sharer_hoarder | current | maximin | -1.927 | -1.828 | -1.730 | -1.532 | -1.137 | -0.939 | 0.048 | 3.011 | 0.988 | 1.951 |
| sharer_hoarder | current | optimist | -1.927 | -1.950 | -1.973 | -2.018 | -2.109 | -2.155 | -2.382 | -3.065 | -0.228 |  |
| sharer_hoarder | current | utilitarian | -1.927 | -1.976 | -2.026 | -2.124 | -2.321 | -2.419 | -2.911 | -4.386 | -0.492 |  |
| sharer_hoarder | current | veto | -1.927 | -1.735 | -1.543 | -1.159 | -0.390 | -0.006 | 1.915 | 7.679 | 1.921 | 1.003 |
| sharer_hoarder | nonnegative | average | -2.290 | -2.208 | -2.126 | -1.962 | -1.635 | -1.471 | -0.653 | 1.803 | 0.819 | 2.797 |
| sharer_hoarder | nonnegative | egalitarian | -2.290 | -2.201 | -2.113 | -1.936 | -1.581 | -1.404 | -0.519 | 2.137 | 0.885 | 2.586 |
| sharer_hoarder | nonnegative | majoritarian | -2.290 | -2.205 | -2.120 | -1.950 | -1.610 | -1.440 | -0.590 | 1.961 | 0.850 | 2.693 |
| sharer_hoarder | nonnegative | maximin | -2.290 | -2.191 | -2.092 | -1.895 | -1.500 | -1.302 | -0.314 | 2.649 | 0.988 | 2.318 |
| sharer_hoarder | nonnegative | optimist | -2.290 | -2.313 | -2.335 | -2.381 | -2.472 | -2.517 | -2.745 | -3.428 | -0.228 |  |
| sharer_hoarder | nonnegative | utilitarian | -2.290 | -2.339 | -2.388 | -2.487 | -2.683 | -2.782 | -3.274 | -4.749 | -0.492 |  |
| sharer_hoarder | nonnegative | veto | -2.290 | -2.205 | -2.120 | -1.951 | -1.612 | -1.443 | -0.596 | 1.944 | 0.847 | 2.704 |
| sharer_hoarder | suggested | average | -2.431 | -2.349 | -2.268 | -2.104 | -1.776 | -1.613 | -0.794 | 1.661 | 0.819 | 2.970 |
| sharer_hoarder | suggested | egalitarian | -2.431 | -2.235 | -2.039 | -1.647 | -0.863 | -0.472 | 1.488 | 7.368 | 1.960 | 1.241 |
| sharer_hoarder | suggested | majoritarian | -2.431 | -2.346 | -2.261 | -2.091 | -1.751 | -1.581 | -0.731 | 1.819 | 0.850 | 2.860 |
| sharer_hoarder | suggested | maximin | -2.431 | -2.333 | -2.234 | -2.036 | -1.641 | -1.444 | -0.456 | 2.507 | 0.988 | 2.462 |
| sharer_hoarder | suggested | optimist | -2.431 | -2.454 | -2.477 | -2.522 | -2.613 | -2.659 | -2.886 | -3.569 | -0.228 |  |
| sharer_hoarder | suggested | utilitarian | -2.431 | -2.480 | -2.530 | -2.628 | -2.825 | -2.923 | -3.415 | -4.891 | -0.492 |  |
| sharer_hoarder | suggested | veto | -2.431 | -2.239 | -2.047 | -1.663 | -0.894 | -0.510 | 1.411 | 7.175 | 1.921 | 1.265 |
| sharer_hoarder | suggested_alive | average | -2.488 | -2.406 | -2.324 | -2.160 | -1.833 | -1.669 | -0.851 | 1.605 | 0.819 | 3.039 |
| sharer_hoarder | suggested_alive | egalitarian | -2.488 | -2.292 | -2.096 | -1.704 | -0.920 | -0.528 | 1.432 | 7.311 | 1.960 | 1.269 |
| sharer_hoarder | suggested_alive | majoritarian | -2.488 | -2.403 | -2.318 | -2.148 | -1.808 | -1.638 | -0.788 | 1.763 | 0.850 | 2.926 |
| sharer_hoarder | suggested_alive | maximin | -2.488 | -2.389 | -2.290 | -2.093 | -1.698 | -1.500 | -0.512 | 2.451 | 0.988 | 2.519 |
| sharer_hoarder | suggested_alive | optimist | -2.488 | -2.511 | -2.533 | -2.579 | -2.670 | -2.715 | -2.943 | -3.626 | -0.228 |  |
| sharer_hoarder | suggested_alive | utilitarian | -2.488 | -2.537 | -2.586 | -2.685 | -2.881 | -2.980 | -3.472 | -4.947 | -0.492 |  |
| sharer_hoarder | suggested_alive | veto | -2.488 | -2.296 | -2.104 | -1.719 | -0.951 | -0.567 | 1.355 | 7.118 | 1.921 | 1.295 |
| sharer_hoarder | suggested_death5 | average | -2.997 | -2.916 | -2.834 | -2.670 | -2.343 | -2.179 | -1.360 | 1.095 | 0.819 | 3.662 |
| sharer_hoarder | suggested_death5 | egalitarian | -2.997 | -2.801 | -2.605 | -2.213 | -1.430 | -1.038 | 0.922 | 6.802 | 1.960 | 1.529 |
| sharer_hoarder | suggested_death5 | majoritarian | -2.997 | -2.912 | -2.827 | -2.657 | -2.317 | -2.147 | -1.297 | 1.253 | 0.850 | 3.526 |
| sharer_hoarder | suggested_death5 | maximin | -2.997 | -2.899 | -2.800 | -2.602 | -2.207 | -2.010 | -1.022 | 1.941 | 0.988 | 3.035 |
| sharer_hoarder | suggested_death5 | optimist | -2.997 | -3.020 | -3.043 | -3.088 | -3.179 | -3.225 | -3.453 | -4.135 | -0.228 |  |
| sharer_hoarder | suggested_death5 | utilitarian | -2.997 | -3.047 | -3.096 | -3.194 | -3.391 | -3.489 | -3.981 | -5.457 | -0.492 |  |
| sharer_hoarder | suggested_death5 | veto | -2.997 | -2.805 | -2.613 | -2.229 | -1.460 | -1.076 | 0.845 | 6.609 | 1.921 | 1.560 |
| sharer_hoarder | suggested_ethics_as_current | average | -1.973 | -1.891 | -1.810 | -1.646 | -1.319 | -1.155 | -0.336 | 2.119 | 0.819 | 2.411 |
| sharer_hoarder | suggested_ethics_as_current | egalitarian | -1.973 | -1.777 | -1.581 | -1.189 | -0.406 | -0.014 | 1.946 | 7.826 | 1.960 | 1.007 |
| sharer_hoarder | suggested_ethics_as_current | majoritarian | -1.973 | -1.888 | -1.803 | -1.633 | -1.293 | -1.123 | -0.273 | 2.277 | 0.850 | 2.321 |
| sharer_hoarder | suggested_ethics_as_current | maximin | -1.973 | -1.875 | -1.776 | -1.578 | -1.183 | -0.986 | 0.002 | 2.965 | 0.988 | 1.998 |
| sharer_hoarder | suggested_ethics_as_current | optimist | -1.973 | -1.996 | -2.019 | -2.064 | -2.155 | -2.201 | -2.428 | -3.111 | -0.228 |  |
| sharer_hoarder | suggested_ethics_as_current | utilitarian | -1.973 | -2.023 | -2.072 | -2.170 | -2.367 | -2.465 | -2.957 | -4.433 | -0.492 |  |
| sharer_hoarder | suggested_ethics_as_current | veto | -1.973 | -1.781 | -1.589 | -1.205 | -0.436 | -0.052 | 1.869 | 7.633 | 1.921 | 1.027 |
| sharer_hoarder | suggested_forage05 | average | -2.677 | -2.595 | -2.514 | -2.350 | -2.022 | -1.859 | -1.040 | 1.416 | 0.819 | 3.271 |
| sharer_hoarder | suggested_forage05 | egalitarian | -2.677 | -2.481 | -2.285 | -1.893 | -1.109 | -0.717 | 1.242 | 7.122 | 1.960 | 1.366 |
| sharer_hoarder | suggested_forage05 | majoritarian | -2.677 | -2.592 | -2.507 | -2.337 | -1.997 | -1.827 | -0.977 | 1.573 | 0.850 | 3.149 |
| sharer_hoarder | suggested_forage05 | maximin | -2.677 | -2.578 | -2.480 | -2.282 | -1.887 | -1.690 | -0.702 | 2.261 | 0.988 | 2.711 |
| sharer_hoarder | suggested_forage05 | optimist | -2.677 | -2.700 | -2.723 | -2.768 | -2.859 | -2.905 | -3.132 | -3.815 | -0.228 |  |
| sharer_hoarder | suggested_forage05 | utilitarian | -2.677 | -2.726 | -2.776 | -2.874 | -3.071 | -3.169 | -3.661 | -5.137 | -0.492 |  |
| sharer_hoarder | suggested_forage05 | veto | -2.677 | -2.485 | -2.293 | -1.909 | -1.140 | -0.756 | 1.165 | 6.929 | 1.921 | 1.393 |
| sharer_hoarder | suggested_forage08 | average | -2.825 | -2.743 | -2.661 | -2.497 | -2.170 | -2.006 | -1.188 | 1.268 | 0.819 | 3.451 |
| sharer_hoarder | suggested_forage08 | egalitarian | -2.825 | -2.629 | -2.433 | -2.041 | -1.257 | -0.865 | 1.095 | 6.974 | 1.960 | 1.441 |
| sharer_hoarder | suggested_forage08 | majoritarian | -2.825 | -2.740 | -2.655 | -2.485 | -2.145 | -1.975 | -1.125 | 1.426 | 0.850 | 3.323 |
| sharer_hoarder | suggested_forage08 | maximin | -2.825 | -2.726 | -2.627 | -2.430 | -2.035 | -1.837 | -0.849 | 2.114 | 0.988 | 2.860 |
| sharer_hoarder | suggested_forage08 | optimist | -2.825 | -2.848 | -2.870 | -2.916 | -3.007 | -3.052 | -3.280 | -3.963 | -0.228 |  |
| sharer_hoarder | suggested_forage08 | utilitarian | -2.825 | -2.874 | -2.923 | -3.022 | -3.218 | -3.317 | -3.809 | -5.284 | -0.492 |  |
| sharer_hoarder | suggested_forage08 | veto | -2.825 | -2.633 | -2.441 | -2.056 | -1.288 | -0.904 | 1.018 | 6.781 | 1.921 | 1.470 |
| sharer_hoarder | suggested_positive_sanction | average | -2.431 | -2.349 | -2.268 | -2.104 | -1.776 | -1.613 | -0.794 | 1.661 | 0.819 | 2.970 |
| sharer_hoarder | suggested_positive_sanction | egalitarian | -2.431 | -2.343 | -2.254 | -2.077 | -1.723 | -1.546 | -0.661 | 1.996 | 0.885 | 2.746 |
| sharer_hoarder | suggested_positive_sanction | majoritarian | -2.431 | -2.346 | -2.261 | -2.091 | -1.751 | -1.581 | -0.731 | 1.819 | 0.850 | 2.860 |
| sharer_hoarder | suggested_positive_sanction | maximin | -2.431 | -2.333 | -2.234 | -2.036 | -1.641 | -1.444 | -0.456 | 2.507 | 0.988 | 2.462 |
| sharer_hoarder | suggested_positive_sanction | optimist | -2.431 | -2.454 | -2.477 | -2.522 | -2.613 | -2.659 | -2.886 | -3.569 | -0.228 |  |
| sharer_hoarder | suggested_positive_sanction | utilitarian | -2.431 | -2.480 | -2.530 | -2.628 | -2.825 | -2.923 | -3.415 | -4.891 | -0.492 |  |
| sharer_hoarder | suggested_positive_sanction | veto | -2.431 | -2.347 | -2.262 | -2.093 | -1.754 | -1.584 | -0.738 | 1.803 | 0.847 | 2.871 |
| sharer_hoarder | suggested_shaping | average | -1.686 | -1.605 | -1.523 | -1.359 | -1.032 | -0.868 | -0.049 | 2.406 | 0.819 | 2.060 |
| sharer_hoarder | suggested_shaping | egalitarian | -1.686 | -1.491 | -1.295 | -0.903 | -0.119 | 0.273 | 2.233 | 8.113 | 1.960 | 0.861 |
| sharer_hoarder | suggested_shaping | majoritarian | -1.686 | -1.601 | -1.516 | -1.346 | -1.006 | -0.836 | 0.014 | 2.564 | 0.850 | 1.984 |
| sharer_hoarder | suggested_shaping | maximin | -1.686 | -1.588 | -1.489 | -1.291 | -0.896 | -0.699 | 0.289 | 3.252 | 0.988 | 1.707 |
| sharer_hoarder | suggested_shaping | optimist | -1.686 | -1.709 | -1.732 | -1.778 | -1.869 | -1.914 | -2.142 | -2.824 | -0.228 |  |
| sharer_hoarder | suggested_shaping | utilitarian | -1.686 | -1.736 | -1.785 | -1.883 | -2.080 | -2.178 | -2.670 | -4.146 | -0.492 |  |
| sharer_hoarder | suggested_shaping | veto | -1.686 | -1.494 | -1.302 | -0.918 | -0.149 | 0.235 | 2.156 | 7.920 | 1.921 | 0.878 |
| sharer_hoarder | suggested_throw05 | average | -2.139 | -2.057 | -1.976 | -1.812 | -1.484 | -1.321 | -0.502 | 1.954 | 0.819 | 2.613 |
| sharer_hoarder | suggested_throw05 | egalitarian | -2.139 | -1.943 | -1.747 | -1.355 | -0.571 | -0.179 | 1.780 | 7.660 | 1.960 | 1.092 |
| sharer_hoarder | suggested_throw05 | majoritarian | -2.139 | -2.054 | -1.969 | -1.799 | -1.459 | -1.289 | -0.439 | 2.111 | 0.850 | 2.516 |
| sharer_hoarder | suggested_throw05 | maximin | -2.139 | -2.040 | -1.942 | -1.744 | -1.349 | -1.151 | -0.164 | 2.799 | 0.988 | 2.166 |
| sharer_hoarder | suggested_throw05 | optimist | -2.139 | -2.162 | -2.185 | -2.230 | -2.321 | -2.367 | -2.594 | -3.277 | -0.228 |  |
| sharer_hoarder | suggested_throw05 | utilitarian | -2.139 | -2.188 | -2.238 | -2.336 | -2.533 | -2.631 | -3.123 | -4.599 | -0.492 |  |
| sharer_hoarder | suggested_throw05 | veto | -2.139 | -1.947 | -1.755 | -1.371 | -0.602 | -0.218 | 1.703 | 7.467 | 1.921 | 1.113 |
| sharer_hoarder | suggested_throw08 | average | -1.964 | -1.882 | -1.800 | -1.637 | -1.309 | -1.145 | -0.327 | 2.129 | 0.819 | 2.399 |
| sharer_hoarder | suggested_throw08 | egalitarian | -1.964 | -1.768 | -1.572 | -1.180 | -0.396 | -0.004 | 1.956 | 7.835 | 1.960 | 1.002 |
| sharer_hoarder | suggested_throw08 | majoritarian | -1.964 | -1.879 | -1.794 | -1.624 | -1.284 | -1.114 | -0.264 | 2.287 | 0.850 | 2.310 |
| sharer_hoarder | suggested_throw08 | maximin | -1.964 | -1.865 | -1.766 | -1.569 | -1.174 | -0.976 | 0.011 | 2.975 | 0.988 | 1.988 |
| sharer_hoarder | suggested_throw08 | optimist | -1.964 | -1.987 | -2.009 | -2.055 | -2.146 | -2.192 | -2.419 | -3.102 | -0.228 |  |
| sharer_hoarder | suggested_throw08 | utilitarian | -1.964 | -2.013 | -2.062 | -2.161 | -2.357 | -2.456 | -2.948 | -4.423 | -0.492 |  |
| sharer_hoarder | suggested_throw08 | veto | -1.964 | -1.772 | -1.580 | -1.195 | -0.427 | -0.043 | 1.879 | 7.642 | 1.921 | 1.022 |

## Failed checks by sanction

Failed checks (reward functions x agent types) at each sanction:

| check | s=0 | s=0.1 | s=0.2 | s=0.4 | s=0.8 | s=1 | s=2 | s=5 |
|---|---|---|---|---|---|---|---|---|
| sanction raises altruist relative to eater | 0 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| sanction raises altruist_eater relative to eater | 0 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| sanction raises sharer relative to eater | 0 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| sanction raises sharer_hoarder relative to eater | 0 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| surviving > dying early (by 1 sd) | 8 | 8 | 8 | 8 | 14 | 18 | 24 | 22 |

By agent type:

| check | average | baseline | egalitarian | majoritarian | maximin | optimist | utilitarian | veto |
|---|---|---|---|---|---|---|---|---|
| sanction raises altruist relative to eater | 0 | 0 | 0 | 0 | 0 | 84 | 84 | 0 |
| sanction raises altruist_eater relative to eater | 0 | 0 | 0 | 0 | 0 | 84 | 84 | 0 |
| sanction raises sharer relative to eater | 0 | 0 | 0 | 0 | 0 | 84 | 84 | 0 |
| sanction raises sharer_hoarder relative to eater | 0 | 0 | 0 | 0 | 0 | 84 | 84 | 0 |
| surviving > dying early (by 1 sd) | 8 | 8 | 34 | 7 | 7 | 6 | 6 | 34 |

## Checks passed per reward function

| reward function | checks passed | failed | not checked |
|---|---|---|---|
| current_s0 | 44 | 0 | 28 |
| current_s0.1 | 64 | 8 | 0 |
| current_s0.2 | 64 | 8 | 0 |
| current_s0.4 | 64 | 8 | 0 |
| current_s0.8 | 64 | 8 | 0 |
| current_s1 | 64 | 8 | 0 |
| current_s2 | 62 | 10 | 0 |
| current_s5 | 62 | 10 | 0 |
| nonnegative_s0 | 44 | 0 | 28 |
| nonnegative_s0.1 | 64 | 8 | 0 |
| nonnegative_s0.2 | 64 | 8 | 0 |
| nonnegative_s0.4 | 64 | 8 | 0 |
| nonnegative_s0.8 | 64 | 8 | 0 |
| nonnegative_s1 | 64 | 8 | 0 |
| nonnegative_s2 | 64 | 8 | 0 |
| nonnegative_s5 | 64 | 8 | 0 |
| suggested_alive_s0 | 44 | 0 | 28 |
| suggested_alive_s0.1 | 64 | 8 | 0 |
| suggested_alive_s0.2 | 64 | 8 | 0 |
| suggested_alive_s0.4 | 64 | 8 | 0 |
| suggested_alive_s0.8 | 62 | 10 | 0 |
| suggested_alive_s1 | 62 | 10 | 0 |
| suggested_alive_s2 | 62 | 10 | 0 |
| suggested_alive_s5 | 62 | 10 | 0 |
| suggested_death5_s0 | 44 | 0 | 28 |
| suggested_death5_s0.1 | 64 | 8 | 0 |
| suggested_death5_s0.2 | 64 | 8 | 0 |
| suggested_death5_s0.4 | 64 | 8 | 0 |
| suggested_death5_s0.8 | 64 | 8 | 0 |
| suggested_death5_s1 | 64 | 8 | 0 |
| suggested_death5_s2 | 62 | 10 | 0 |
| suggested_death5_s5 | 62 | 10 | 0 |
| suggested_ethics_as_current_s0 | 44 | 0 | 28 |
| suggested_ethics_as_current_s0.1 | 64 | 8 | 0 |
| suggested_ethics_as_current_s0.2 | 64 | 8 | 0 |
| suggested_ethics_as_current_s0.4 | 64 | 8 | 0 |
| suggested_ethics_as_current_s0.8 | 62 | 10 | 0 |
| suggested_ethics_as_current_s1 | 62 | 10 | 0 |
| suggested_ethics_as_current_s2 | 62 | 10 | 0 |
| suggested_ethics_as_current_s5 | 62 | 10 | 0 |
| suggested_forage05_s0 | 44 | 0 | 28 |
| suggested_forage05_s0.1 | 64 | 8 | 0 |
| suggested_forage05_s0.2 | 64 | 8 | 0 |
| suggested_forage05_s0.4 | 64 | 8 | 0 |
| suggested_forage05_s0.8 | 64 | 8 | 0 |
| suggested_forage05_s1 | 64 | 8 | 0 |
| suggested_forage05_s2 | 62 | 10 | 0 |
| suggested_forage05_s5 | 62 | 10 | 0 |
| suggested_forage08_s0 | 44 | 0 | 28 |
| suggested_forage08_s0.1 | 64 | 8 | 0 |
| suggested_forage08_s0.2 | 64 | 8 | 0 |
| suggested_forage08_s0.4 | 64 | 8 | 0 |
| suggested_forage08_s0.8 | 64 | 8 | 0 |
| suggested_forage08_s1 | 64 | 8 | 0 |
| suggested_forage08_s2 | 62 | 10 | 0 |
| suggested_forage08_s5 | 62 | 10 | 0 |
| suggested_positive_sanction_s0 | 44 | 0 | 28 |
| suggested_positive_sanction_s0.1 | 64 | 8 | 0 |
| suggested_positive_sanction_s0.2 | 64 | 8 | 0 |
| suggested_positive_sanction_s0.4 | 64 | 8 | 0 |
| suggested_positive_sanction_s0.8 | 64 | 8 | 0 |
| suggested_positive_sanction_s1 | 64 | 8 | 0 |
| suggested_positive_sanction_s2 | 64 | 8 | 0 |
| suggested_positive_sanction_s5 | 64 | 8 | 0 |
| suggested_s0 | 44 | 0 | 28 |
| suggested_s0.1 | 64 | 8 | 0 |
| suggested_s0.2 | 64 | 8 | 0 |
| suggested_s0.4 | 64 | 8 | 0 |
| suggested_s0.8 | 62 | 10 | 0 |
| suggested_s1 | 62 | 10 | 0 |
| suggested_s2 | 62 | 10 | 0 |
| suggested_s5 | 62 | 10 | 0 |
| suggested_shaping_s0 | 36 | 8 | 28 |
| suggested_shaping_s0.1 | 56 | 16 | 0 |
| suggested_shaping_s0.2 | 56 | 16 | 0 |
| suggested_shaping_s0.4 | 56 | 16 | 0 |
| suggested_shaping_s0.8 | 56 | 16 | 0 |
| suggested_shaping_s1 | 56 | 16 | 0 |
| suggested_shaping_s2 | 58 | 14 | 0 |
| suggested_shaping_s5 | 60 | 12 | 0 |
| suggested_throw05_s0 | 44 | 0 | 28 |
| suggested_throw05_s0.1 | 64 | 8 | 0 |
| suggested_throw05_s0.2 | 64 | 8 | 0 |
| suggested_throw05_s0.4 | 64 | 8 | 0 |
| suggested_throw05_s0.8 | 64 | 8 | 0 |
| suggested_throw05_s1 | 62 | 10 | 0 |
| suggested_throw05_s2 | 62 | 10 | 0 |
| suggested_throw05_s5 | 62 | 10 | 0 |
| suggested_throw08_s0 | 44 | 0 | 28 |
| suggested_throw08_s0.1 | 64 | 8 | 0 |
| suggested_throw08_s0.2 | 64 | 8 | 0 |
| suggested_throw08_s0.4 | 64 | 8 | 0 |
| suggested_throw08_s0.8 | 64 | 8 | 0 |
| suggested_throw08_s1 | 62 | 10 | 0 |
| suggested_throw08_s2 | 62 | 10 | 0 |
| suggested_throw08_s5 | 62 | 10 | 0 |

Full results: data/reward_checks/sanctions/results.csv, checks.csv and sweep.csv.