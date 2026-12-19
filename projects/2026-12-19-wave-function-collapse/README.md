# Wave Function Collapse (WFC) 2D Map Generator

A lightweight, zero-dependency Python implementation of the **Wave Function Collapse** algorithm for procedural map and texture synthesis.

## Overview

Wave Function Collapse is inspired by quantum superposition. Each grid cell begins in an unobserved state containing all potential terrain tiles. At each cycle:
1. **Observation (Collapse)**: Identifies the cell with minimum Shannon entropy (fewest remaining candidates, with random tie-breaking) and collapses it into a single tile.
2. **Constraint Propagation**: Propagates adjacency compatibility rules to orthogonal neighbors via a BFS queue (similar to the AC-3 constraint satisfaction algorithm), pruning invalid candidates.
3. The process repeats until every cell is fully resolved into a seamless, organically transitional landscape.

### Terrain Adjacency Model

Smooth topographic transitions are preserved without harsh cutoffs:
`DEEP_WATER (~)` ⟷ `SHALLOW_WATER (=)` ⟷ `SAND (.)` ⟷ `GRASS (")` ⟷ `FOREST (A)` ⟷ `MOUNTAIN (^)`

## How to Run

Requires Python 3.8+ (standard library only):

```bash
python main.py
```

## Example Output

```text
=== Wave Function Collapse 2D Map Generator ===
Grid Size: 44x16 | Random Seed: 2026

~~~~~~~~~~~~~~~~~~~~~~~~~~=============...."""""
~~~~~~~~~~~~~~~~~~~~~~~~===============..""""AAA
~~~~~~~~~~~~~~~~~~~~~~================.."""AAAAA
~~~~~~~~~~~~~~~~~~~~~================.."""AAAA^^
~~~~~~~~~~~~~~~~~~~~~===============..."""AAAA^^
~~~~~~~~~~~~~~~~~~~~================..""""AAAA^^
~~~~~~~~~~~~~~~~~~~================.."""""AAAA^^
~~~~~~~~~~~~~~~~~================...""""""AAAA^^
~~~~~~~~~~~~~~~================..""""""""AAAA^^^
~~~~~~~~~~~~~~================.."""""""AAAAAA^^^
~~~~~~~~~~~~~===============..."""""""AAAAAAAA^^
~~~~~~~~~~~~~==============..."""""""AAAAAAAAA^^
~~~~~~~~~~~~==============...""""""""AAAAAAAAA^^
~~~~~~~~~~~==============..."""""""""""AAAAAAAA^
~~~~~~~~~~==============..."""""""""""""AAAAAAA^
~~~~~~~~~~=============..."""""""""""""""AAAAAA^

--- Generation Statistics ---
Total Collapses (Decisions): 215
Constraint Propagations   : 1472

Biome Composition:
  [~] DEEP_WATER    : 207 cells ( 29.4%) #########
  [=] SHALLOW_WATER : 176 cells ( 25.0%) ########
  [.] SAND          :  48 cells (  6.8%) ##
  ["] GRASS         : 122 cells ( 17.3%) #####
  [A] FOREST        : 119 cells ( 16.9%) #####
  [^] MOUNTAIN      :  32 cells (  4.5%) #
```
