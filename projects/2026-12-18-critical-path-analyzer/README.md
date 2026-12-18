# Critical Path Method (CPM) DAG Pipeline Analyzer

A lightweight, zero-dependency Python implementation of the **Critical Path Method (CPM)** for project scheduling and pipeline dependency optimization. It identifies project bottlenecks, calculates slack/float for all tasks, and produces an ASCII Gantt chart.

## Features

- **Cycle Detection**: Validates DAG dependencies using Kahn's topological sort algorithm.
- **Forward Pass**: Calculates Early Start (ES) and Early Finish (EF) bounds.
- **Backward Pass**: Calculates Late Start (LS) and Late Finish (LF) bounds.
- **Slack / Float Identification**: Identifies tasks with zero slack that dictate minimum project completion time.
- **ASCII Gantt Chart**: Visualizes task timelines and highlights critical path tasks.

## How It Works

1. **Early Start (ES)** = maximum EF of all predecessor tasks.
2. **Early Finish (EF)** = ES + duration.
3. **Late Finish (LF)** = minimum LS of all successor tasks.
4. **Late Start (LS)** = LF - duration.
5. **Slack (Float)** = LS - ES (or LF - EF). When `slack == 0`, the task is on the **Critical Path**.

## Running the Demo

```bash
python main.py
```

## Example Output

```text
=========================================================
  Critical Path Method (CPM) DAG Pipeline Analyzer
=========================================================

Task    Dur   ES    EF    LS    LF    Slack   Critical  
--------------------------------------------------------
SPEC    2     0     2     0     2     0       YES *     
DOCS    2     2     4     8     10    6       No        
FRONTEND4     2     6     3     7     1       No        
DB_MIG  3     2     5     2     5     0       YES *     
BACKEND 5     5     10    5     10    0       YES *     
E2E_TEST3     10    13    10    13    0       YES *     
DEPLOY  1     13    14    13    14    0       YES *     

--- Visual Gantt Chart (* = Critical Path) ---
Task     Timeline (0 to 14)
         0   01 02 03 04 05 06 07 08 09 10 11 12 13 14
SPEC  *  [#][#]
DOCS        [=][=]
FRONTEND    [=][=][=][=]
DB_MIG*     [#][#][#]
BACKEND*             [#][#][#][#][#]
E2E_TEST*                                  [#][#][#]
DEPLOY*                                             [#]

Total Project Duration: 14 days / units
Critical Path Sequence : SPEC -> DB_MIG -> BACKEND -> E2E_TEST -> DEPLOY
Any delay on critical tasks will delay the entire completion.
```
