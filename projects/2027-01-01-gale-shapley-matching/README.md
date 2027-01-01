# Gale-Shapley Stable Matching Engine

A Python implementation of the **Gale-Shapley Deferred Acceptance Algorithm** for many-to-one two-sided matching with capacity constraints (widely celebrated for the National Resident Matching Program and school choice mechanisms).

## What It Does

1. **Proposer-Optimal Deferred Acceptance**: Simulates rounds where proposing agents (e.g., medical residents, students) apply to their preferred receiving institutions (e.g., hospitals, universities) in ranked order.
2. **Quota & Capacity Enforcement**: Receivers hold tentative matches up to their quota and reject or bump lower-ranked applicants when higher-ranked applicants apply.
3. **Stability Verification**: An automated auditing function that formally checks for the absence of *blocking pairs*—combinations where both a candidate and an institution would mutually prefer each other over their assigned matches.

## Running the Demo

This project requires only the Python standard library.

```bash
python main.py
```

## Example Output

```text
==============================================================
 Gale-Shapley Stable Matching Engine (Hospital-Resident Demo)
==============================================================

[1] Market Setup:
  Proposers (6 residents): ['Alice', 'Bob', 'Charlie', 'Diana', 'Evan', 'Fiona']
  Receivers (3 hospitals): {'General_Hospital': 2, 'City_Clinic': 2, 'St_Jude': 2}

[2] Executing Deferred Acceptance Algorithm:
  [R1] Alice -> General_Hospital (Accepted into open slot)
  [R2] Bob -> City_Clinic (Accepted into open slot)
  [R3] Charlie -> General_Hospital (Accepted into open slot)
  [R4] Diana -> City_Clinic (Accepted into open slot)
  [R5] Evan -> General_Hospital (Rejected; preferred Charlie)
  [R6] Fiona -> St_Jude (Accepted into open slot)
  [R7] Evan -> City_Clinic (Rejected; preferred Diana)
  [R8] Evan -> St_Jude (Accepted into open slot)

[3] Final Stable Allocation:
  City_Clinic        (Cap: 2) -> [Diana, Bob]
  General_Hospital   (Cap: 2) -> [Alice, Charlie]
  St_Jude            (Cap: 2) -> [Fiona, Evan]

[4] Stability Audit:
  Stable Matching Achieved : True
  Blocking Pairs Found     : None (Market equilibrium reached)
==============================================================
```
