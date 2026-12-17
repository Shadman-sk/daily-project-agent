# Aho-Corasick Multi-Pattern Keyword Matcher

A zero-dependency, pure-Python implementation of the classic **Aho-Corasick string matching automaton** ($O(N + M)$ time complexity).

Unlike running sequential substring searches or chained regular expressions that scale as $O(K \times N)$ where $K$ is the number of keywords, Aho-Corasick compiles thousands of target phrases into a finite-state machine with failure transitions. It scans input texts in a single pass regardless of dictionary size.

## Features

- **Pure Standard Library**: No external dependencies or compilation needed.
- **Tagged Pattern Catalog**: Attach metadata (PII categories, severity tags, replacement values) directly to patterns.
- **Linear Scan**: Locates all occurrences in $O(\text{text\_length} + \text{total\_matches})$ time.
- **In-Place Redactor**: Mask/sanitize sensitive tokens without index misalignment from overlapping matches.

## Quick Start

```bash
python main.py
```

## Example Output

```text
=== Aho-Corasick Multi-Pattern Scanner ===

Target Text:
"The admin notified root that her credit card and api_key were exposed alongside user john.doe@example.com in the logs."

Loaded 11 keyword rules into automaton.

Exact matches detected (O(N) single-pass):
Keyword                | Tag        | Span      
------------------------------------------------
admin                  | ROLE       | 4..9      
root                   | ROLE       | 19..23    
he                     | PRONOUN    | 29..31    
her                    | PRONOUN    | 29..32    
credit card            | FINANCIAL  | 33..44    
api_key                | SECRET     | 49..56    
john.doe@example.com   | EMAIL      | 82..102   

Total match occurrences: 7

Sanitized Text Output:
"The [ROLE] notified [ROLE] that [PRONOUN] [FINANCIAL] and [SECRET] were exposed alongside user [EMAIL] in the logs."
```
