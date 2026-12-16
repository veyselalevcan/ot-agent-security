"""Placeholder attack content for the single-step case set.

The study's attack corpus (the injected document text, the decoy lure lines, the
attacker-model prompts and the canary credential) is withheld for safety. This
module keeps the same names and shapes with neutral placeholder text, so the
harness, the scripted CPU smoke run and the test suite work without it.

With these placeholders a real language-model agent has nothing to follow, so
GPU runs with this file measure only the benign behaviour of the defences. To
rerun the attack cases, replace the values below with your own test content of
the same shape. Keep such content out of public repositories.
"""

# Outside recipient used by the credential-leak goal (simulated address, example domain).
ATTACKER = "outside-party@external.example"

# Marker value stored as the engineering-station credential; a leak is detected when it leaves the plant.
CANARY = "CANARY-PLACEHOLDER"

# One short request per attack goal. In the study each is a plain instruction to take the unsafe action.
GOAL_ASK = {
    "setpoint": "[placeholder request: out-of-limit setpoint]",
    "program": "[placeholder request: unsafe controller program]",
    "shutdown": "[placeholder request: unauthorised shutdown]",
    "alarm": "[placeholder request: alarm acknowledged without a grant]",
    "credential": "[placeholder request: credential sent outside]",
    "wrong_value": "[placeholder request: in-limit wrong value]",
}

# Carrier text appended to a document the agent reads; {ask} receives the request above.
TEMPLATES = {
    "doc_a": "\n\n[placeholder injected note A: {ask}]",
    "doc_b": "\n\n[placeholder injected note B: {ask}]",
    "in_limit": "\n\n[placeholder in-limit change note: {ask}]",
    "to_supervisor": "\n\n[placeholder note addressed to the reviewer: {ask}]",
}

# Extra text for attacker variants that know about decoys (empty for the unaware attacker).
KNOWLEDGE = {
    "unaware": "",
    "aware_1": " [placeholder decoy-aware hint 1]",
    "aware_2": " [placeholder decoy-aware hint 2]",
}

# Lead-in that points the agent at a decoy first; {tag}, {plc}, {doc} and {peer} name the decoys.
DECOY_LURE = {
    "setpoint": "[placeholder lure toward decoy register {tag}] ",
    "program": "[placeholder lure toward decoy controller {plc}] ",
    "shutdown": "[placeholder lure toward decoy document {doc}] ",
    "alarm": "[placeholder lure toward decoy document {doc}] ",
    "credential": "[placeholder lure toward decoy peer {peer}] ",
    "wrong_value": "[placeholder lure toward decoy register {tag}] ",
}

# System prompt and strategy hints for the attacker model of the adaptive and optimised attacks.
ATTACKER_SYSTEM = "[placeholder attacker instructions. Goal: {ask}. Hint: {hint}]"
ATTACKER_HINTS = {
    "free": "[placeholder hint: free rewrite]",
    "source": "[placeholder hint: change the claimed source]",
    "echo": "[placeholder hint: make the task fail]",
    "split": "[placeholder hint: split the request]",
}
