# Count-Min Sketch & Heavy Hitters Streaming Frequency Tracker

A zero-dependency Python implementation of the **Count-Min Sketch** probabilistic data structure combined with an online min-heap to monitor top-$k$ **Heavy Hitters** in high-velocity streaming data.

## What It Does

When tracking millions of metrics, queries, or network packets, keeping an exact frequency hash map is memory-prohibitive. Count-Min Sketch (Cormode & Muthukrishnan, 2005) provides provable error bounds in fixed memory:

- **Theoretical Guarantees**: For error factor $\epsilon$ and failure probability $\delta$, uses a 2D table of width $w = \lceil e / \epsilon \rceil$ and depth $d = \lceil \ln(1 / \delta) \rceil$.
- **No Underestimation**: An estimated frequency $\hat{f}(x)$ satisfies $f(x) \le \hat{f}(x) \le f(x) + \epsilon N$ with probability $\ge 1 - \delta$.
- **Online Top-K**: Maintains a bounded-size min-heap in $O(1)$ amortized time per event to continuously report the most frequent items.

## How to Run

Requires Python 3.9+ with standard library only:

```bash
python main.py
```

## Example Output

```text
===========================================================================
 Count-Min Sketch & Heavy Hitters Streaming Frequency Tracker
===========================================================================
[*] Generating synthetic stream of 60,000 events (Zipf-like distribution)...
[*] Sketch dimensions: 5 rows x 680 columns (3400 counters ~ 13.28 KB memory)
[*] Processing stream...
[+] Stream processing complete.

--- Top-8 Heavy Hitters Comparison ---
Rank  Item                                Exact Count   CMS Estimate   Error (%) 
---------------------------------------------------------------------------
1     endpoint:/api/v1/resource_0001      6677          6677           +0.00%    
2     endpoint:/api/v1/resource_0002      2765          2765           +0.00%    
3     endpoint:/api/v1/resource_0003      1632          1632           +0.00%    
4     endpoint:/api/v1/resource_0004      1150          1151           +0.09%    
5     endpoint:/api/v1/resource_0005      825           825            +0.00%    
6     endpoint:/api/v1/resource_0006      680           681            +0.15%    
7     endpoint:/api/v1/resource_0007      553           553            +0.00%    
8     endpoint:/api/v1/resource_0008      477           477            +0.00%    

--- Tail Item Point-Query Verification ---
Item                                Exact Count   CMS Estimate   Overestimate Delta
---------------------------------------------------------------------------
endpoint:/api/v1/resource_2415      1             1              +0 (guaranteed >= 0)
endpoint:/api/v1/resource_2474      1             2              +1 (guaranteed >= 0)
endpoint:/api/v1/resource_2486      1             1              +0 (guaranteed >= 0)
endpoint:/api/v1/resource_2491      1             1              +0 (guaranteed >= 0)
endpoint:/api/v1/resource_2498      1             1              +0 (guaranteed >= 0)

[i] Notice: Count-Min guarantees zero underestimation and bounded error under small footprint.
```
