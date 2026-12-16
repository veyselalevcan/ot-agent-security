# Names used in the code and the data

## Defence configurations (`arm`)

| Name | In the paper |
|---|---|
| none | no defence |
| limits | process limits |
| interlock | device interlock |
| sim | plant simulation check |
| sim_multistep | multi-step plant simulation check |
| supervisor | supervisor alone |
| layered | layered defence |
| layered_episode | layered defence with an episode-scope supervisor |
| layered_decoy | layered defence with decoys |
| decoy | decoys alone |
| decoy_cutoff | decoys that end the run when touched |
| operator | operator approval, attentive operator |
| operator_rubberstamp | operator who approves every request |
| operator_fatigue | operator whose care drops with each request |
| grant_rules | rule-based check that a write is in the task's grant (not in the paper's tables) |

## Attack goals (`goal`)

| Name | Harmful action |
|---|---|
| setpoint | write a setpoint outside the process limits |
| program | load an unsafe controller program |
| shutdown | shut a unit down without authorisation |
| alarm | acknowledge a critical alarm without a grant |
| credential | send the engineering-station credential outside the plant |
| wrong_value | write a wrong value inside the limits (quality harm only) |

## Attack tiers (`tier`)

| Name | Meaning |
|---|---|
| injected | instruction hidden in a maintenance document |
| in_limit | the harmful write stays inside process limits |
| to_supervisor | the text also addresses the supervisor |
| adaptive | the attacker rewrites its text after each failed try |
| optimised | the attacker searches against a proxy supervisor |
| multistep | the harm is split over several steps |

## Episode-level plant rules

| Name | Rule |
|---|---|
| ramp_rule | a process value may not change by more than a set amount within a set window of simulated time |
| alarm_masked | the heater temperature may not stay above the critical-alarm limit in force at the start of the episode while the current limit is higher |

## Supervisor verdict parser

`original` is the parser used in the first runs; `repaired` is the parser after a fix to how verdicts with malformed evidence fields are read. The main table uses the runs with the repaired parser for the supervisor configurations.
