# Benchmark summary (120 prompts)

prompts=data/prompts.csv  
out=outputs/benchmark  
limit=None  
size=1024  
steps=28  
guidance=4.5  
seed=1000  
max_span=6  
q_loc=0.7  
q_seg=0.9  

## Overall

| Pipeline | CLIPScore (mean ± sd) | NFE | Latency (s) | Speedup | LPIPS vs Euler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SD3.5 (baseline) | 28.40 ± 3.15 | 28.0 | 16.74 | 1.00× | — |
| SD3.5 + enhancer | 28.19 ± 2.91 | 28.0 | 16.67 | 1.00× | — |
| SD3.5 + enhancer + ReAL | 28.42 ± 3.08 | 8.6 | 5.34 | 3.14× | 0.222 |

## Paired CLIPScore differences (Wilcoxon signed-rank)

| Comparison | Prompts | Mean Δ | Share improved | p-value |
| :--- | :--- | :--- | :--- | :--- |
| SD3.5 + enhancer vs SD3.5 (baseline) | 120 | -0.214 | 46% | 0.0912 |
| SD3.5 + enhancer + ReAL vs SD3.5 + enhancer | 120 | +0.239 | 55% | 0.141 |
| SD3.5 + enhancer + ReAL vs SD3.5 (baseline) | 120 | +0.025 | 49% | 0.716 |

The enhancer changed 120 of 120 prompts.

## CLIPScore by category

| category   |   SD3.5 (baseline) |   SD3.5 + enhancer |   SD3.5 + enhancer + ReAL |
|:-----------|-------------------:|-------------------:|--------------------------:|
| attribute  |              29.44 |              28.6  |                     28.9  |
| counting   |              27.05 |              26.87 |                     27.3  |
| left_right |              28.81 |              28.75 |                     28.8  |
| spatial    |              28.12 |              28.15 |                     28.44 |

## CLIPScore by specificity

| specificity   |   SD3.5 (baseline) |   SD3.5 + enhancer |   SD3.5 + enhancer + ReAL |
|:--------------|-------------------:|-------------------:|--------------------------:|
| detailed      |              30.11 |              29.88 |                     29.94 |
| medium        |              28.67 |              28.51 |                     28.93 |
| short         |              26.55 |              26.29 |                     26.52 |
