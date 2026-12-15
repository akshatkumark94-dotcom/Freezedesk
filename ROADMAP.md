# FreezeDesk roadmap

**Rule for every module:** it must be measured against the best published result,
or where no published number exists, against today's status quo, and it must beat it.
Every claim in the README links to a run output in `docs/results/`.

| # | Module | What it does | Benchmark to beat | How we measure | Status |
|---|---|---|---|---|---|
| 0 | Involvement Score (model) | mule score 0-1 plus reasons | arXiv 2610.21314 tree models: ROC-AUC 0.954 / PR-AUC 0.733 / F1 0.680 | 5-fold CV, plus strict fair-cutoff and time split | **beaten** on PR-AUC (0.746) and F1 (0.791) |
| 0a | Model upgrades (two-step signals, CatBoost, Optuna) | stronger tree ensemble | our v4: PR-AUC 0.746; target 0.77-0.78 | same CV protocol, plus time split | tested: no gain (PR-AUC 0.741 vs v4 0.746, within noise), see docs/results/v5_twostep_catboost_cv.txt |
| 0b | Model upgrades (GNN) | graph neural network on the money network | RelGNN: ROC-AUC 0.985 / PR-AUC 0.860 | same CV protocol | tested: no gain (GNN alone PR-AUC 0.708; blend 0.737 vs trees 0.741) |
| 1 | Scores + reasons | out-of-fold score and top-3 reasons for every account | n/a (feeds all modules) | out-of-fold only, no in-sample scores | **done** |
| 2 | Dashboard / officer workspace | alert queue, investigation, threshold, fairness | status quo: alert lists with no reasons | precision in the top-k alerts; reasons on 100% of alerts | **done** (v1) |
| 3 | Money Trail graph | hop-by-hop flow of funds from a flagged account | status quo: manual statement tracing | share of known-mule links found within 2 hops | planned |
| 4 | Hold Calculator | holds only the tainted amount (FIFO / LIFO / pro-rata) | status quo: whole-account freeze | innocent money held (Rs) vs whole-account freeze on the same cases | **beaten**: frees 22.9% (victim first) to 39% (FIFO / pro-rata) of money a whole-account freeze locks, see docs/results/holds_v4.txt |
| 5 | Clock Engine | deadlines per hold from a sourced rules file (MHA SOP Jan 2026: 90-day release under Rs 50,000, 15-day grievance, lien within disputed amount; plus editable bank policies) | status quo: deadlines tracked by hand | 100% of deadlines computed and flagged | **built** |
| 6 | Audit log | who did what, when, why | regulator expectation: full traceability | every action logged, tamper-evident (hash chain) | **built** |
| 7 | Scoring API | real-time score + reasons over HTTP | target: p99 latency < 50 ms per account | load test | **beaten** on real data (laptop): p99 5.3 ms lookup, 11.9 ms real-time (1 client); 7.6 / 47.1 ms with 4 parallel clients, see docs/results/api_latency_v4.txt |
| 8 | CashOut Guard | predicts fast cash-out, suggests a short pause for officer approval | status quo: freeze after money is gone | share of mule cash-outs flagged before they happen | planned |
| 9 | Demo mode + video | runs on small synthetic data | n/a | one command to try it | planned |
| later | Request Gate, customer portal, grievance desk, MIS | v2 | | | later |
| later | C++ / Apache Arrow engine | faster feature computation, zero-copy bindings | DuckDB pipeline speed | wall time, memory, identical outputs | parked |

Not in scope, by decision: wrongful-hold risk meter, automatic apology credit.
