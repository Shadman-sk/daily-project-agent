# Force-Directed Graph Layout (Fruchterman-Reingold)

A self-contained Python implementation of the classic Fruchterman-Reingold force-directed graph drawing algorithm, featuring simulated annealing temperature cooling, aspect-ratio correction, and a built-in Bresenham ASCII terminal renderer.

## How It Works

1. **Spring-Electrical Physical Model**:
   - **Repulsion**: Every pair of vertices repels each other with a Coulomb-like force inversely proportional to distance ($f_r(d) = k^2 / d$), preventing node overlap.
   - **Attraction**: Adjacent vertices connected by edges attract each other like Hookean springs ($f_a(d) = d^2 / k$), keeping connected components cohesive.
   - $k$ represents optimal pairwise node distance: $k = \sqrt{\text{area} / |V|}$.
2. **Cooling Schedule**: The maximum step size (displacement temperature) decays linearly each iteration, allowing global organization early on and local equilibrium refinement near convergence.
3. **ASCII Rasterization**: Positions are rounded to character cell space and rendered to an ASCII grid using Bresenham's line algorithm for edge drawing.

## Running the Project

No external packages or dependencies are required. Run using Python 3.8+:

```bash
python main.py
```

## Example Output

```text
==================================================================
 Fruchterman-Reingold Force-Directed Graph Layout (Petersen Graph)
==================================================================

Computed 2D Coordinates (Viewport: 62x24):
  Node [0]: (x= 27.6, y=  3.0)
  Node [1]: (x= 53.6, y=  7.0)
  Node [2]: (x= 51.5, y= 19.3)
  Node [3]: (x= 14.8, y= 21.0)
  Node [4]: (x=  5.3, y=  9.3)
  Node [5]: (x= 28.5, y=  8.8)
  Node [6]: (x= 42.6, y= 10.6)
  Node [7]: (x= 41.5, y= 16.9)
  Node [8]: (x= 22.9, y= 17.7)
  Node [9]: (x= 17.5, y= 12.0)

Rendered ASCII Graph Topology:
+--------------------------------------------------------------+
|                           .[0].......                        |
|                    .......   .       ........                |
|             .......          .               ......          |
|      .......                [5]                    .....     |
|   [4]                     ..   ..                       [1]  |
|     .                 ....       ....                    .   |
|      .             ...               ...                .    |
|       .         [9].....................[6]            .     |
|        .          . .                 . .             .      |
|         .          .   .             .   .           .       |
|          .          .     .       . .     .         .        |
|           .          .       . . .         .       .         |
|            .          .       . .           .     .          |
|             .          .   . .   . .         .   .           |
|              .          [8].........[7]       . .            |
|               .        .               ..      .             |
|                .     ..                  ..   .              |
|                 .  ..                      ..                |
|                 [3]..........................[2]             |
+--------------------------------------------------------------+
```
