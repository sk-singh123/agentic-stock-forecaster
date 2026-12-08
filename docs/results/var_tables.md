# VaR study tables

Written by `python -m research.var_study`; don't edit by hand. The discussion is in [var_study.md](../var_study.md).

## US, 95.0% VaR

1739 days, 87.0 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 104 | 5.98% | 0.07 | 0.92 | 0.19 | 0.66% | 4.16% | 0.29% | 12.55 | 1.64% |
| equal_weight | Historical simulation | 64 | 3.68% | 0.01 | 0.00 | 0.00 | 1.35% | 8.78% | 0.03% | 14.44 | 1.82% |
| equal_weight | Filtered historical | 86 | 4.95% | 0.92 | 0.90 | 0.99 | 0.65% | 3.39% | -0.06% | 12.68 | 1.82% |
| equal_weight | Filtered historical + EVT | 85 | 4.89% | 0.83 | 0.94 | 0.97 | 0.66% | 3.35% | -0.05% | 12.68 | 1.82% |
| equal_weight | GARCH + EVT | 82 | 4.72% | 0.58 | 0.29 | 0.49 | 0.64% | 3.75% | -0.09% | 12.02 | 1.73% |
| min_variance | EWMA, normal tail | 85 | 4.89% | 0.83 | 0.94 | 0.97 | 0.63% | 3.60% | 0.30% | 10.22 | 1.38% |
| min_variance | Historical simulation | 61 | 3.51% | 0.00 | 0.00 | 0.00 | 1.14% | 6.65% | 0.03% | 11.94 | 1.54% |
| min_variance | Filtered historical | 76 | 4.37% | 0.22 | 0.42 | 0.34 | 0.65% | 3.61% | 0.05% | 10.30 | 1.45% |
| min_variance | Filtered historical + EVT | 76 | 4.37% | 0.22 | 0.42 | 0.34 | 0.65% | 3.61% | 0.05% | 10.30 | 1.45% |
| min_variance | GARCH + EVT | 80 | 4.60% | 0.44 | 0.32 | 0.45 | 0.61% | 3.62% | -0.06% | 9.94 | 1.38% |
| risk_parity | EWMA, normal tail | 92 | 5.29% | 0.58 | 0.67 | 0.78 | 0.68% | 3.67% | 0.32% | 11.45 | 1.51% |
| risk_parity | Historical simulation | 66 | 3.80% | 0.02 | 0.00 | 0.00 | 1.21% | 8.06% | -0.05% | 13.41 | 1.69% |
| risk_parity | Filtered historical | 81 | 4.66% | 0.51 | 0.90 | 0.80 | 0.61% | 3.39% | -0.04% | 11.61 | 1.68% |
| risk_parity | Filtered historical + EVT | 81 | 4.66% | 0.51 | 0.90 | 0.80 | 0.62% | 3.39% | -0.04% | 11.65 | 1.68% |
| risk_parity | GARCH + EVT | 77 | 4.43% | 0.26 | 0.18 | 0.22 | 0.63% | 3.64% | -0.07% | 11.00 | 1.57% |
| max_sharpe_momentum | EWMA, normal tail | 98 | 5.64% | 0.23 | 0.83 | 0.48 | 0.76% | 4.04% | 0.32% | 14.12 | 1.90% |
| max_sharpe_momentum | Historical simulation | 73 | 4.20% | 0.11 | 0.00 | 0.00 | 1.20% | 8.17% | -0.07% | 15.55 | 2.03% |
| max_sharpe_momentum | Filtered historical | 91 | 5.23% | 0.66 | 0.91 | 0.90 | 0.72% | 3.60% | -0.03% | 14.22 | 2.02% |
| max_sharpe_momentum | Filtered historical + EVT | 89 | 5.12% | 0.82 | 0.83 | 0.95 | 0.74% | 3.60% | -0.02% | 14.23 | 2.02% |
| max_sharpe_momentum | GARCH + EVT | 89 | 5.12% | 0.82 | 0.78 | 0.94 | 0.67% | 3.93% | -0.12% | 13.58 | 1.96% |
| min_cvar | EWMA, normal tail | 89 | 5.12% | 0.82 | 0.78 | 0.94 | 0.61% | 3.67% | 0.26% | 10.62 | 1.45% |
| min_cvar | Historical simulation | 70 | 4.03% | 0.05 | 0.01 | 0.00 | 0.96% | 6.03% | -0.14% | 11.99 | 1.57% |
| min_cvar | Filtered historical | 84 | 4.83% | 0.74 | 0.56 | 0.80 | 0.59% | 3.65% | -0.07% | 10.71 | 1.52% |
| min_cvar | Filtered historical + EVT | 84 | 4.83% | 0.74 | 0.56 | 0.80 | 0.59% | 3.65% | -0.07% | 10.72 | 1.52% |
| min_cvar | GARCH + EVT | 82 | 4.72% | 0.58 | 0.63 | 0.77 | 0.59% | 3.70% | -0.19% | 10.26 | 1.44% |

## US, 99.0% VaR

1739 days, 17.4 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 36 | 2.07% | 0.00 | 0.77 | 0.00 | 0.80% | 2.53% | 0.44% | 4.05 | 2.32% |
| equal_weight | Historical simulation | 17 | 0.98% | 0.92 | 0.00 | 0.00 | 1.62% | 6.07% | 0.17% | 5.29 | 3.63% |
| equal_weight | Filtered historical | 15 | 0.86% | 0.56 | 0.12 | 0.25 | 0.70% | 1.91% | 0.12% | 3.81 | 3.13% |
| equal_weight | Filtered historical + EVT | 15 | 0.86% | 0.56 | 0.12 | 0.25 | 0.72% | 1.91% | 0.11% | 3.80 | 3.10% |
| equal_weight | GARCH + EVT | 15 | 0.86% | 0.56 | 0.12 | 0.25 | 0.74% | 1.96% | 0.08% | 3.65 | 2.94% |
| min_variance | EWMA, normal tail | 35 | 2.01% | 0.00 | 0.23 | 0.00 | 0.69% | 3.13% | 0.43% | 3.39 | 1.95% |
| min_variance | Historical simulation | 16 | 0.92% | 0.73 | 0.00 | 0.00 | 1.41% | 4.76% | 0.39% | 4.59 | 3.25% |
| min_variance | Filtered historical | 19 | 1.09% | 0.70 | 0.52 | 0.75 | 0.63% | 2.73% | -0.02% | 3.21 | 2.48% |
| min_variance | Filtered historical + EVT | 19 | 1.09% | 0.70 | 0.52 | 0.75 | 0.59% | 2.73% | -0.02% | 3.17 | 2.48% |
| min_variance | GARCH + EVT | 16 | 0.92% | 0.73 | 0.59 | 0.81 | 0.82% | 2.85% | 0.10% | 3.19 | 2.38% |
| risk_parity | EWMA, normal tail | 37 | 2.13% | 0.00 | 0.81 | 0.00 | 0.72% | 2.81% | 0.43% | 3.73 | 2.13% |
| risk_parity | Historical simulation | 17 | 0.98% | 0.92 | 0.00 | 0.00 | 1.56% | 4.99% | 0.25% | 5.05 | 3.46% |
| risk_parity | Filtered historical | 14 | 0.81% | 0.40 | 0.10 | 0.18 | 0.70% | 2.24% | 0.07% | 3.48 | 2.84% |
| risk_parity | Filtered historical + EVT | 14 | 0.81% | 0.40 | 0.10 | 0.18 | 0.72% | 2.39% | 0.05% | 3.47 | 2.82% |
| risk_parity | GARCH + EVT | 16 | 0.92% | 0.73 | 0.14 | 0.31 | 0.78% | 2.39% | 0.02% | 3.45 | 2.66% |
| max_sharpe_momentum | EWMA, normal tail | 36 | 2.07% | 0.00 | 0.22 | 0.00 | 0.74% | 2.88% | 0.36% | 4.29 | 2.69% |
| max_sharpe_momentum | Historical simulation | 15 | 0.86% | 0.56 | 0.00 | 0.00 | 2.01% | 5.71% | 0.75% | 5.72 | 3.92% |
| max_sharpe_momentum | Filtered historical | 19 | 1.09% | 0.70 | 0.20 | 0.41 | 0.72% | 1.98% | 0.18% | 4.17 | 3.32% |
| max_sharpe_momentum | Filtered historical + EVT | 19 | 1.09% | 0.70 | 0.20 | 0.41 | 0.68% | 1.97% | 0.20% | 4.15 | 3.34% |
| max_sharpe_momentum | GARCH + EVT | 15 | 0.86% | 0.56 | 0.12 | 0.25 | 0.90% | 2.60% | 0.24% | 4.11 | 3.26% |
| min_cvar | EWMA, normal tail | 37 | 2.13% | 0.00 | 0.20 | 0.00 | 0.64% | 3.14% | 0.36% | 3.46 | 2.04% |
| min_cvar | Historical simulation | 14 | 0.81% | 0.40 | 0.00 | 0.01 | 1.46% | 4.24% | 0.47% | 4.47 | 3.24% |
| min_cvar | Filtered historical | 13 | 0.75% | 0.27 | 0.66 | 0.49 | 0.89% | 2.76% | 0.11% | 3.30 | 2.58% |
| min_cvar | Filtered historical + EVT | 12 | 0.69% | 0.17 | 0.68 | 0.36 | 0.91% | 2.70% | 0.17% | 3.32 | 2.64% |
| min_cvar | GARCH + EVT | 9 | 0.52% | 0.03 | 0.76 | 0.08 | 1.23% | 2.87% | 0.41% | 3.31 | 2.63% |

## US, 99.9% VaR

1739 days, 1.7 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 18 | 1.04% | 0.00 | 0.18 | 0.00 | 0.55% | 1.73% | 0.28% | 0.89 | 3.09% |
| equal_weight | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.73% | 3.40% | 1.44% | 1.31 | 7.02% |
| equal_weight | Filtered historical | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 0.32% | 1.18% | 0.05% | 0.57 | 4.48% |
| equal_weight | Filtered historical + EVT | 1 | 0.06% | 0.54 | 0.97 | 0.83 | 1.18% | 1.18% | 1.13% | 0.55 | 4.79% |
| equal_weight | GARCH + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 0.79% | 1.51% | 0.60% | 0.60 | 4.60% |
| min_variance | EWMA, normal tail | 15 | 0.86% | 0.00 | 0.61 | 0.00 | 0.59% | 2.60% | 0.38% | 0.77 | 2.59% |
| min_variance | Historical simulation | 5 | 0.29% | 0.04 | 0.87 | 0.13 | 1.60% | 2.32% | 1.16% | 1.04 | 5.73% |
| min_variance | Filtered historical | 5 | 0.29% | 0.04 | 0.87 | 0.13 | 0.87% | 2.13% | 0.72% | 0.64 | 3.86% |
| min_variance | Filtered historical + EVT | 4 | 0.23% | 0.14 | 0.89 | 0.34 | 1.04% | 1.95% | 0.94% | 0.66 | 4.12% |
| min_variance | GARCH + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 1.25% | 1.93% | 0.93% | 0.65 | 4.32% |
| risk_parity | EWMA, normal tail | 17 | 0.98% | 0.00 | 0.16 | 0.00 | 0.56% | 2.06% | 0.31% | 0.83 | 2.83% |
| risk_parity | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.67% | 2.95% | 1.30% | 1.25 | 6.72% |
| risk_parity | Filtered historical | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 0.97% | 1.51% | 0.75% | 0.59 | 4.20% |
| risk_parity | Filtered historical + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 0.88% | 1.51% | 0.55% | 0.60 | 4.39% |
| risk_parity | GARCH + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 0.87% | 1.81% | 0.58% | 0.60 | 4.40% |
| max_sharpe_momentum | EWMA, normal tail | 12 | 0.69% | 0.00 | 0.07 | 0.00 | 0.77% | 1.83% | 0.49% | 0.89 | 3.57% |
| max_sharpe_momentum | Historical simulation | 8 | 0.46% | 0.00 | 0.03 | 0.00 | 1.49% | 3.00% | 1.16% | 1.42 | 7.29% |
| max_sharpe_momentum | Filtered historical | 5 | 0.29% | 0.04 | 0.87 | 0.13 | 0.51% | 1.09% | 0.24% | 0.62 | 4.71% |
| max_sharpe_momentum | Filtered historical + EVT | 4 | 0.23% | 0.14 | 0.89 | 0.34 | 0.68% | 1.09% | 0.48% | 0.65 | 4.83% |
| max_sharpe_momentum | GARCH + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 0.66% | 1.18% | 0.54% | 0.61 | 4.92% |
| min_cvar | EWMA, normal tail | 11 | 0.63% | 0.00 | 0.71 | 0.00 | 0.90% | 2.54% | 0.69% | 0.84 | 2.72% |
| min_cvar | Historical simulation | 6 | 0.35% | 0.01 | 0.01 | 0.00 | 1.13% | 2.25% | 0.62% | 0.95 | 5.58% |
| min_cvar | Filtered historical | 2 | 0.12% | 0.85 | 0.95 | 0.98 | 1.69% | 2.03% | 1.33% | 0.61 | 4.06% |
| min_cvar | Filtered historical + EVT | 2 | 0.12% | 0.85 | 0.95 | 0.98 | 1.55% | 1.75% | 1.39% | 0.61 | 4.25% |
| min_cvar | GARCH + EVT | 3 | 0.17% | 0.39 | 0.92 | 0.68 | 1.09% | 1.51% | 0.59% | 0.64 | 4.44% |

## India, 95.0% VaR

1699 days, 85.0 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 89 | 5.24% | 0.65 | 0.87 | 0.89 | 0.66% | 5.32% | 0.32% | 11.14 | 1.47% |
| equal_weight | Historical simulation | 80 | 4.71% | 0.58 | 0.01 | 0.04 | 0.93% | 9.40% | -0.10% | 11.96 | 1.45% |
| equal_weight | Filtered historical | 89 | 5.24% | 0.65 | 0.87 | 0.89 | 0.65% | 5.09% | 0.01% | 11.23 | 1.50% |
| equal_weight | Filtered historical + EVT | 89 | 5.24% | 0.65 | 0.87 | 0.89 | 0.65% | 5.13% | 0.01% | 11.22 | 1.50% |
| equal_weight | GARCH + EVT | 85 | 5.00% | 1.00 | 0.40 | 0.70 | 0.72% | 6.68% | -0.04% | 11.59 | 1.53% |
| min_variance | EWMA, normal tail | 90 | 5.30% | 0.58 | 0.31 | 0.51 | 0.58% | 5.23% | 0.26% | 10.18 | 1.37% |
| min_variance | Historical simulation | 86 | 5.06% | 0.91 | 0.10 | 0.25 | 0.77% | 8.07% | -0.16% | 10.90 | 1.34% |
| min_variance | Filtered historical | 86 | 5.06% | 0.91 | 0.22 | 0.46 | 0.56% | 4.99% | 0.01% | 10.29 | 1.43% |
| min_variance | Filtered historical + EVT | 86 | 5.06% | 0.91 | 0.22 | 0.46 | 0.57% | 5.11% | 0.01% | 10.30 | 1.44% |
| min_variance | GARCH + EVT | 86 | 5.06% | 0.91 | 0.43 | 0.73 | 0.67% | 6.62% | -0.12% | 10.49 | 1.37% |
| risk_parity | EWMA, normal tail | 90 | 5.30% | 0.58 | 0.91 | 0.85 | 0.64% | 5.22% | 0.32% | 10.79 | 1.42% |
| risk_parity | Historical simulation | 83 | 4.89% | 0.83 | 0.07 | 0.18 | 0.85% | 8.97% | -0.11% | 11.51 | 1.41% |
| risk_parity | Filtered historical | 88 | 5.18% | 0.74 | 0.83 | 0.92 | 0.63% | 5.04% | 0.03% | 10.89 | 1.46% |
| risk_parity | Filtered historical + EVT | 88 | 5.18% | 0.74 | 0.83 | 0.92 | 0.63% | 5.12% | 0.03% | 10.89 | 1.46% |
| risk_parity | GARCH + EVT | 84 | 4.94% | 0.92 | 0.67 | 0.91 | 0.72% | 6.67% | -0.06% | 11.16 | 1.46% |
| max_sharpe_momentum | EWMA, normal tail | 91 | 5.36% | 0.51 | 0.67 | 0.73 | 0.68% | 4.65% | 0.27% | 12.55 | 1.73% |
| max_sharpe_momentum | Historical simulation | 87 | 5.12% | 0.82 | 0.02 | 0.05 | 0.95% | 8.53% | -0.12% | 13.82 | 1.74% |
| max_sharpe_momentum | Filtered historical | 91 | 5.36% | 0.51 | 0.67 | 0.73 | 0.67% | 3.97% | 0.02% | 12.64 | 1.77% |
| max_sharpe_momentum | Filtered historical + EVT | 90 | 5.30% | 0.58 | 0.70 | 0.80 | 0.67% | 4.11% | 0.02% | 12.65 | 1.77% |
| max_sharpe_momentum | GARCH + EVT | 90 | 5.30% | 0.58 | 0.15 | 0.30 | 0.80% | 7.39% | -0.11% | 13.30 | 1.77% |
| min_cvar | EWMA, normal tail | 99 | 5.83% | 0.13 | 0.18 | 0.13 | 0.59% | 5.81% | 0.25% | 10.95 | 1.45% |
| min_cvar | Historical simulation | 90 | 5.30% | 0.58 | 0.00 | 0.00 | 0.84% | 9.55% | -0.14% | 11.76 | 1.41% |
| min_cvar | Filtered historical | 87 | 5.12% | 0.82 | 0.11 | 0.27 | 0.56% | 4.65% | 0.05% | 11.05 | 1.58% |
| min_cvar | Filtered historical + EVT | 88 | 5.18% | 0.74 | 0.12 | 0.28 | 0.56% | 4.77% | 0.02% | 11.06 | 1.58% |
| min_cvar | GARCH + EVT | 84 | 4.94% | 0.92 | 0.01 | 0.03 | 0.74% | 8.62% | -0.14% | 11.46 | 1.51% |

## India, 99.0% VaR

1699 days, 17.0 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 39 | 2.30% | 0.00 | 0.91 | 0.00 | 0.65% | 4.04% | 0.34% | 3.63 | 2.08% |
| equal_weight | Historical simulation | 15 | 0.88% | 0.62 | 0.12 | 0.26 | 1.79% | 7.19% | 0.72% | 4.60 | 2.96% |
| equal_weight | Filtered historical | 18 | 1.06% | 0.81 | 0.18 | 0.40 | 0.69% | 3.10% | 0.03% | 3.41 | 2.62% |
| equal_weight | Filtered historical + EVT | 19 | 1.12% | 0.63 | 0.21 | 0.40 | 0.62% | 3.26% | 0.04% | 3.42 | 2.66% |
| equal_weight | GARCH + EVT | 16 | 0.94% | 0.81 | 0.14 | 0.33 | 1.11% | 6.18% | 0.26% | 4.03 | 2.92% |
| min_variance | EWMA, normal tail | 36 | 2.12% | 0.00 | 0.79 | 0.00 | 0.53% | 4.20% | 0.25% | 3.11 | 1.93% |
| min_variance | Historical simulation | 13 | 0.77% | 0.31 | 0.65 | 0.54 | 1.76% | 5.75% | 0.82% | 4.02 | 2.62% |
| min_variance | Filtered historical | 18 | 1.06% | 0.81 | 0.53 | 0.80 | 0.68% | 3.64% | 0.13% | 3.03 | 2.26% |
| min_variance | Filtered historical + EVT | 16 | 0.94% | 0.81 | 0.58 | 0.83 | 0.69% | 3.83% | 0.22% | 3.04 | 2.34% |
| min_variance | GARCH + EVT | 14 | 0.82% | 0.45 | 0.63 | 0.67 | 1.11% | 5.88% | 0.26% | 3.64 | 2.68% |
| risk_parity | EWMA, normal tail | 43 | 2.53% | 0.00 | 0.93 | 0.00 | 0.55% | 4.08% | 0.27% | 3.47 | 2.00% |
| risk_parity | Historical simulation | 14 | 0.82% | 0.45 | 0.63 | 0.67 | 1.87% | 6.64% | 0.80% | 4.47 | 2.87% |
| risk_parity | Filtered historical | 19 | 1.12% | 0.63 | 0.51 | 0.72 | 0.64% | 3.49% | 0.14% | 3.26 | 2.49% |
| risk_parity | Filtered historical + EVT | 18 | 1.06% | 0.81 | 0.53 | 0.80 | 0.64% | 3.58% | 0.20% | 3.28 | 2.55% |
| risk_parity | GARCH + EVT | 15 | 0.88% | 0.62 | 0.12 | 0.26 | 1.18% | 6.26% | 0.30% | 3.95 | 2.85% |
| max_sharpe_momentum | EWMA, normal tail | 29 | 1.71% | 0.01 | 0.32 | 0.02 | 0.83% | 3.07% | 0.47% | 3.92 | 2.45% |
| max_sharpe_momentum | Historical simulation | 16 | 0.94% | 0.81 | 0.58 | 0.83 | 1.74% | 6.01% | 0.40% | 4.88 | 3.19% |
| max_sharpe_momentum | Filtered historical | 18 | 1.06% | 0.81 | 0.53 | 0.80 | 0.73% | 2.87% | 0.15% | 3.76 | 2.94% |
| max_sharpe_momentum | Filtered historical + EVT | 19 | 1.12% | 0.63 | 0.51 | 0.72 | 0.73% | 2.93% | 0.16% | 3.78 | 2.91% |
| max_sharpe_momentum | GARCH + EVT | 15 | 0.88% | 0.62 | 0.61 | 0.77 | 1.41% | 4.32% | 0.31% | 4.70 | 3.40% |
| min_cvar | EWMA, normal tail | 30 | 1.77% | 0.00 | 0.30 | 0.01 | 0.77% | 3.89% | 0.46% | 3.46 | 2.05% |
| min_cvar | Historical simulation | 14 | 0.82% | 0.45 | 0.63 | 0.67 | 1.97% | 6.40% | 0.86% | 4.49 | 2.82% |
| min_cvar | Filtered historical | 19 | 1.12% | 0.63 | 0.51 | 0.72 | 0.85% | 3.58% | -0.01% | 3.39 | 2.39% |
| min_cvar | Filtered historical + EVT | 18 | 1.06% | 0.81 | 0.53 | 0.80 | 0.80% | 3.73% | 0.05% | 3.40 | 2.51% |
| min_cvar | GARCH + EVT | 16 | 0.94% | 0.81 | 0.58 | 0.83 | 1.51% | 5.51% | 0.35% | 4.56 | 3.09% |

## India, 99.9% VaR

1699 days, 1.7 breaches expected.

| Portfolio | Method | Breaches | Rate | Kupiec p | Independence p | Cond. coverage p | Mean excess loss | Worst excess loss | ES error | Tick loss (bp) | Mean VaR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| equal_weight | EWMA, normal tail | 12 | 0.71% | 0.00 | 0.68 | 0.00 | 0.75% | 2.71% | 0.43% | 0.82 | 2.76% |
| equal_weight | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.75% | 3.29% | 1.37% | 1.28 | 6.53% |
| equal_weight | Filtered historical | 5 | 0.29% | 0.04 | 0.86 | 0.12 | 0.55% | 1.00% | 0.41% | 0.55 | 3.83% |
| equal_weight | Filtered historical + EVT | 5 | 0.29% | 0.04 | 0.86 | 0.12 | 0.76% | 2.05% | 0.61% | 0.61 | 3.84% |
| equal_weight | GARCH + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 1.95% | 4.78% | 1.75% | 1.04 | 5.77% |
| min_variance | EWMA, normal tail | 9 | 0.53% | 0.00 | 0.76 | 0.00 | 0.80% | 3.04% | 0.57% | 0.69 | 2.57% |
| min_variance | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.52% | 3.53% | 1.21% | 1.12 | 5.80% |
| min_variance | Filtered historical | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.79% | 1.41% | 0.61% | 0.55 | 3.57% |
| min_variance | Filtered historical + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.90% | 1.83% | 0.62% | 0.58 | 3.65% |
| min_variance | GARCH + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 1.73% | 4.57% | 1.45% | 0.96 | 5.48% |
| risk_parity | EWMA, normal tail | 12 | 0.71% | 0.00 | 0.68 | 0.00 | 0.68% | 2.80% | 0.37% | 0.75 | 2.66% |
| risk_parity | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.72% | 3.32% | 1.37% | 1.24 | 6.33% |
| risk_parity | Filtered historical | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.72% | 1.17% | 0.60% | 0.54 | 3.63% |
| risk_parity | Filtered historical + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.90% | 1.78% | 0.66% | 0.58 | 3.67% |
| risk_parity | GARCH + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 1.96% | 4.68% | 1.72% | 1.03 | 5.67% |
| max_sharpe_momentum | EWMA, normal tail | 9 | 0.53% | 0.00 | 0.76 | 0.00 | 0.87% | 2.30% | 0.55% | 0.79 | 3.25% |
| max_sharpe_momentum | Historical simulation | 5 | 0.29% | 0.04 | 0.86 | 0.12 | 1.99% | 3.41% | 1.46% | 1.25 | 6.58% |
| max_sharpe_momentum | Filtered historical | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.77% | 1.75% | 0.59% | 0.60 | 4.13% |
| max_sharpe_momentum | Filtered historical + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 0.86% | 1.79% | 0.55% | 0.64 | 4.33% |
| max_sharpe_momentum | GARCH + EVT | 5 | 0.29% | 0.04 | 0.86 | 0.12 | 1.44% | 2.78% | 1.07% | 1.06 | 6.35% |
| min_cvar | EWMA, normal tail | 13 | 0.77% | 0.00 | 0.65 | 0.00 | 0.73% | 2.74% | 0.46% | 0.84 | 2.72% |
| min_cvar | Historical simulation | 6 | 0.35% | 0.01 | 0.84 | 0.04 | 1.84% | 3.86% | 1.29% | 1.27 | 6.13% |
| min_cvar | Filtered historical | 3 | 0.18% | 0.37 | 0.92 | 0.66 | 1.04% | 1.66% | 0.91% | 0.57 | 3.83% |
| min_cvar | Filtered historical + EVT | 3 | 0.18% | 0.37 | 0.92 | 0.66 | 1.21% | 1.66% | 0.88% | 0.62 | 3.96% |
| min_cvar | GARCH + EVT | 4 | 0.24% | 0.13 | 0.89 | 0.32 | 1.74% | 3.91% | 1.44% | 1.09 | 6.74% |

## Stress: 2020-02-15 to 2020-04-30

99% VaR breaches, where under one is expected.

| Market | Portfolio | EWMA, normal tail | Historical simulation | Filtered historical | Filtered historical + EVT | GARCH + EVT |
|---|---|---|---|---|---|---|
| US | equal_weight | 5 of 52 | 10 of 52 | 2 of 52 | 2 of 52 | 2 of 52 |
| US | min_variance | 4 of 52 | 9 of 52 | 2 of 52 | 2 of 52 | 2 of 52 |
| US | risk_parity | 4 of 52 | 10 of 52 | 2 of 52 | 2 of 52 | 2 of 52 |
| US | max_sharpe_momentum | 4 of 52 | 9 of 52 | 2 of 52 | 2 of 52 | 2 of 52 |
| US | min_cvar | 4 of 52 | 8 of 52 | 3 of 52 | 3 of 52 | 2 of 52 |
| India | equal_weight | 6 of 48 | 6 of 48 | 5 of 48 | 5 of 48 | 5 of 48 |
| India | min_variance | 6 of 48 | 6 of 48 | 3 of 48 | 3 of 48 | 6 of 48 |
| India | risk_parity | 6 of 48 | 6 of 48 | 4 of 48 | 4 of 48 | 6 of 48 |
| India | max_sharpe_momentum | 6 of 48 | 7 of 48 | 4 of 48 | 4 of 48 | 6 of 48 |
| India | min_cvar | 5 of 48 | 6 of 48 | 4 of 48 | 4 of 48 | 6 of 48 |

## Breach model, US equal weight

23 features. Not available: india_vix, vix, crude_oil.

| Loss over | Period | Days | Breaches | Model | ROC-AUC | PR-AUC | Precision at 50% recall | Brier | Calibration error |
|---|---|---|---|---|---|---|---|---|---|
| 1.0% | 2023-11-30 to 2026-12-03 | 755 | 55 | full | 0.58 | 0.10 | 0.10 | 0.0735 | 3.36% |
| 1.0% | 2023-11-30 to 2026-12-03 | 755 | 55 | volatility_only | 0.52 | 0.08 | 0.09 | 0.0679 | 2.65% |
| 1.0% | 2023-11-30 to 2026-12-03 | 755 | 55 | base_rate | 0.45 | 0.07 | 0.07 | 0.0701 | 4.79% |
| 1.0% | 2023-11-30 to 2026-12-03 | 755 | 55 | full_uncalibrated | 0.64 | 0.12 | 0.12 | 0.2388 | 41.22% |
| 1.0% | 2021-01-04 to 2026-12-03 | 1487 | 151 | full | 0.59 | 0.13 | 0.14 | 0.0917 | 2.95% |
| 1.0% | 2021-01-04 to 2026-12-03 | 1487 | 151 | volatility_only | 0.57 | 0.13 | 0.13 | 0.0915 | 2.19% |
| 1.0% | 2021-01-04 to 2026-12-03 | 1487 | 151 | base_rate | 0.53 | 0.11 | 0.12 | 0.0918 | 2.59% |
| 1.0% | 2021-01-04 to 2026-12-03 | 1487 | 151 | full_uncalibrated | 0.56 | 0.12 | 0.14 | 0.2438 | 38.81% |
| 1.5% | 2023-11-30 to 2026-12-03 | 755 | 15 | full | 0.65 | 0.05 | 0.04 | 0.0193 | 0.27% |
| 1.5% | 2023-11-30 to 2026-12-03 | 755 | 15 | volatility_only | 0.45 | 0.03 | 0.02 | 0.0198 | 1.41% |
| 1.5% | 2023-11-30 to 2026-12-03 | 755 | 15 | base_rate | 0.47 | 0.02 | 0.02 | 0.0215 | 4.42% |
| 1.5% | 2023-11-30 to 2026-12-03 | 755 | 15 | full_uncalibrated | 0.69 | 0.18 | 0.07 | 0.2031 | 40.08% |
| 1.5% | 2021-01-04 to 2026-12-03 | 1487 | 63 | full | 0.71 | 0.10 | 0.11 | 0.0420 | 2.34% |
| 1.5% | 2021-01-04 to 2026-12-03 | 1487 | 63 | volatility_only | 0.66 | 0.07 | 0.09 | 0.0405 | 2.46% |
| 1.5% | 2021-01-04 to 2026-12-03 | 1487 | 63 | base_rate | 0.60 | 0.06 | 0.06 | 0.0414 | 3.07% |
| 1.5% | 2021-01-04 to 2026-12-03 | 1487 | 63 | full_uncalibrated | 0.64 | 0.11 | 0.09 | 0.2144 | 39.32% |
| 2.0% | 2023-11-30 to 2026-12-03 | 755 | 9 | full | 0.78 | 0.17 | 0.09 | 0.0133 | 0.98% |
| 2.0% | 2023-11-30 to 2026-12-03 | 755 | 9 | volatility_only | 0.35 | 0.01 | 0.01 | 0.0119 | 1.52% |
| 2.0% | 2023-11-30 to 2026-12-03 | 755 | 9 | base_rate | 0.39 | 0.01 | 0.01 | 0.0124 | 2.46% |
| 2.0% | 2023-11-30 to 2026-12-03 | 755 | 9 | full_uncalibrated | 0.82 | 0.18 | 0.08 | 0.1348 | 30.11% |
| 2.0% | 2021-04-06 to 2026-12-03 | 1424 | 30 | full | 0.73 | 0.06 | 0.04 | 0.0225 | 2.02% |
| 2.0% | 2021-04-06 to 2026-12-03 | 1424 | 30 | volatility_only | 0.57 | 0.03 | 0.03 | 0.0212 | 1.78% |
| 2.0% | 2021-04-06 to 2026-12-03 | 1424 | 30 | base_rate | 0.54 | 0.02 | 0.03 | 0.0211 | 2.20% |
| 2.0% | 2021-04-06 to 2026-12-03 | 1424 | 30 | full_uncalibrated | 0.62 | 0.05 | 0.03 | 0.1563 | 32.66% |
| 3.0% | test | – | – | not trained: never reached 30 breaches to train on | – | – | – | – | – |
| 3.0% | since_2021 | – | – | not trained: never reached 30 breaches to train on | – | – | – | – | – |

Full model minus baseline, with 95% block-bootstrap intervals (higher AUC and lower Brier are better):

| Loss over | Period | Comparison | Difference | 95% interval |
|---|---|---|---|---|
| 1.0% | test | roc_auc vs volatility_only | +0.0681 | [-0.0484, +0.1645] |
| 1.0% | test | roc_auc vs base_rate | +0.1315 | [-0.0224, +0.2613] |
| 1.0% | test | pr_auc vs volatility_only | +0.0268 | [-0.0058, +0.0646] |
| 1.0% | test | pr_auc vs base_rate | +0.0375 | [-0.0012, +0.0832] |
| 1.0% | test | brier vs volatility_only | +0.0056 | [-0.0011, +0.0177] |
| 1.0% | test | brier vs base_rate | +0.0034 | [-0.0039, +0.0160] |
| 1.0% | since_2021 | roc_auc vs volatility_only | +0.0128 | [-0.0209, +0.0480] |
| 1.0% | since_2021 | roc_auc vs base_rate | +0.0563 | [+0.0016, +0.1095] |
| 1.0% | since_2021 | pr_auc vs volatility_only | -0.0018 | [-0.0154, +0.0164] |
| 1.0% | since_2021 | pr_auc vs base_rate | +0.0214 | [+0.0044, +0.0401] |
| 1.0% | since_2021 | brier vs volatility_only | +0.0002 | [-0.0013, +0.0016] |
| 1.0% | since_2021 | brier vs base_rate | -0.0001 | [-0.0021, +0.0019] |
| 1.5% | test | roc_auc vs volatility_only | +0.1977 | [-0.0788, +0.4080] |
| 1.5% | test | roc_auc vs base_rate | +0.1806 | [-0.1096, +0.3685] |
| 1.5% | test | pr_auc vs volatility_only | +0.0244 | [-0.0172, +0.1263] |
| 1.5% | test | pr_auc vs base_rate | +0.0293 | [-0.0010, +0.1356] |
| 1.5% | test | brier vs volatility_only | -0.0004 | [-0.0012, +0.0003] |
| 1.5% | test | brier vs base_rate | -0.0022 | [-0.0031, -0.0011] |
| 1.5% | since_2021 | roc_auc vs volatility_only | +0.0521 | [-0.0066, +0.1113] |
| 1.5% | since_2021 | roc_auc vs base_rate | +0.1145 | [+0.0457, +0.1782] |
| 1.5% | since_2021 | pr_auc vs volatility_only | +0.0226 | [-0.0015, +0.0513] |
| 1.5% | since_2021 | pr_auc vs base_rate | +0.0408 | [+0.0147, +0.0744] |
| 1.5% | since_2021 | brier vs volatility_only | +0.0016 | [-0.0007, +0.0041] |
| 1.5% | since_2021 | brier vs base_rate | +0.0007 | [-0.0018, +0.0032] |
| 2.0% | test | roc_auc vs volatility_only | +0.4309 | [+0.2850, +0.6339] |
| 2.0% | test | roc_auc vs base_rate | +0.3853 | [+0.0966, +0.6513] |
| 2.0% | test | pr_auc vs volatility_only | +0.1651 | [+0.0107, +0.3232] |
| 2.0% | test | pr_auc vs base_rate | +0.1635 | [+0.0085, +0.3170] |
| 2.0% | test | brier vs volatility_only | +0.0014 | [-0.0005, +0.0045] |
| 2.0% | test | brier vs base_rate | +0.0009 | [-0.0011, +0.0042] |
| 2.0% | since_2021 | roc_auc vs volatility_only | +0.1599 | [+0.0553, +0.3023] |
| 2.0% | since_2021 | roc_auc vs base_rate | +0.1816 | [+0.0568, +0.3219] |
| 2.0% | since_2021 | pr_auc vs volatility_only | +0.0280 | [-0.0019, +0.0739] |
| 2.0% | since_2021 | pr_auc vs base_rate | +0.0335 | [+0.0037, +0.0816] |
| 2.0% | since_2021 | brier vs volatility_only | +0.0012 | [-0.0005, +0.0038] |
| 2.0% | since_2021 | brier vs base_rate | +0.0014 | [-0.0005, +0.0041] |

Losses over 2%, 2023-11-30 to 2026-12-03, flagging above 10%: 3 breaches flagged, 6 missed, 26 false alarms, 720 quiet days. Mean return on flagged days 0.10%, on other days 0.08%.

| Group | Predicted | Observed | Days | Breaches |
|---|---|---|---|---|
| 1 | 0.18% | 0.66% | 151 | 1 |
| 2 | 0.29% | 0.00% | 151 | 0 |
| 3 | 0.41% | 0.66% | 151 | 1 |
| 4 | 0.73% | 0.66% | 151 | 1 |
| 5 | 7.78% | 3.97% | 151 | 6 |

Losses over 2%, 2021-04-06 to 2026-12-03, flagging above 10%: 7 breaches flagged, 23 missed, 100 false alarms, 1294 quiet days. Mean return on flagged days 0.13%, on other days 0.06%.

| Group | Predicted | Observed | Days | Breaches |
|---|---|---|---|---|
| 1 | 0.16% | 0.00% | 285 | 0 |
| 2 | 0.29% | 0.70% | 285 | 2 |
| 3 | 0.69% | 1.41% | 284 | 4 |
| 4 | 1.77% | 4.21% | 285 | 12 |
| 5 | 10.57% | 4.21% | 285 | 12 |

Cross-validation before the test period (TimeSeriesSplit, 5-day gap, losses over 2%):

| Fold starts | Days | Breaches | ROC-AUC | Brier |
|---|---|---|---|---|
| 2020-01-09 | – | – | not trained: only 4 days with a loss over 2.0% in 191; at least 30 needed to train | – |
| 2020-10-19 | – | – | not trained: only 27 days with a loss over 2.0% in 387; at least 30 needed to train | – |
| 2021-07-30 | 196 | 8 | 0.64 | 0.0395 |
| 2022-05-10 | 196 | 12 | 0.42 | 0.0583 |
| 2023-02-21 | 196 | 1 | 0.78 | 0.0070 |

### 99% VaR from Method 1 against Method 2, US, test period

| Method | Days | Breaches | Rate | Kupiec p | Tick loss (bp) | Mean VaR | Days without an answer |
|---|---|---|---|---|---|---|---|
| fhs_evt | 755 | 10 | 1.32% | 0.39 | 3.02 | 2.05% | 0 |
| quantile_trees | 755 | 9 | 1.19% | 0.61 | 2.97 | 2.04% | 0 |
| classifier_grid | 663 | 18 | 2.71% | 0.00 | 2.77 | 1.59% | 92 |

## Breach model, India equal weight

23 features. Not available: india_vix, vix, crude_oil.

| Loss over | Period | Days | Breaches | Model | ROC-AUC | PR-AUC | Precision at 50% recall | Brier | Calibration error |
|---|---|---|---|---|---|---|---|---|---|
| 1.0% | 2023-11-10 to 2026-12-03 | 755 | 58 | full | 0.50 | 0.09 | 0.09 | 0.0737 | 5.05% |
| 1.0% | 2023-11-10 to 2026-12-03 | 755 | 58 | volatility_only | 0.42 | 0.07 | 0.08 | 0.0725 | 4.71% |
| 1.0% | 2023-11-10 to 2026-12-03 | 755 | 58 | base_rate | 0.40 | 0.06 | 0.08 | 0.0717 | 4.34% |
| 1.0% | 2023-11-10 to 2026-12-03 | 755 | 58 | full_uncalibrated | 0.58 | 0.17 | 0.09 | 0.2118 | 37.08% |
| 1.0% | 2021-01-01 to 2026-12-03 | 1463 | 125 | full | 0.54 | 0.11 | 0.11 | 0.0802 | 4.00% |
| 1.0% | 2021-01-01 to 2026-12-03 | 1463 | 125 | volatility_only | 0.49 | 0.08 | 0.09 | 0.0808 | 3.87% |
| 1.0% | 2021-01-01 to 2026-12-03 | 1463 | 125 | base_rate | 0.52 | 0.10 | 0.11 | 0.0789 | 2.73% |
| 1.0% | 2021-01-01 to 2026-12-03 | 1463 | 125 | full_uncalibrated | 0.57 | 0.15 | 0.11 | 0.2091 | 35.72% |
| 1.5% | 2023-11-10 to 2026-12-03 | 755 | 17 | full | 0.67 | 0.14 | 0.05 | 0.0216 | 1.10% |
| 1.5% | 2023-11-10 to 2026-12-03 | 755 | 17 | volatility_only | 0.56 | 0.03 | 0.04 | 0.0223 | 1.95% |
| 1.5% | 2023-11-10 to 2026-12-03 | 755 | 17 | base_rate | 0.33 | 0.02 | 0.02 | 0.0225 | 2.82% |
| 1.5% | 2023-11-10 to 2026-12-03 | 755 | 17 | full_uncalibrated | 0.75 | 0.16 | 0.07 | 0.1323 | 30.76% |
| 1.5% | 2021-01-01 to 2026-12-03 | 1463 | 42 | full | 0.62 | 0.05 | 0.04 | 0.0279 | 1.08% |
| 1.5% | 2021-01-01 to 2026-12-03 | 1463 | 42 | volatility_only | 0.59 | 0.04 | 0.04 | 0.0283 | 1.36% |
| 1.5% | 2021-01-01 to 2026-12-03 | 1463 | 42 | base_rate | 0.55 | 0.04 | 0.05 | 0.0284 | 2.30% |
| 1.5% | 2021-01-01 to 2026-12-03 | 1463 | 42 | full_uncalibrated | 0.68 | 0.09 | 0.06 | 0.1517 | 32.88% |
| 2.0% | 2025-05-28 to 2026-12-03 | 377 | 1 | full | 0.29 | 0.00 | 0.00 | 0.0029 | 1.19% |
| 2.0% | 2025-05-28 to 2026-12-03 | 377 | 1 | volatility_only | 0.23 | 0.00 | 0.00 | 0.0027 | 1.01% |
| 2.0% | 2025-05-28 to 2026-12-03 | 377 | 1 | base_rate | 0.41 | 0.00 | 0.00 | 0.0029 | 1.68% |
| 2.0% | 2025-05-28 to 2026-12-03 | 377 | 1 | full_uncalibrated | 0.30 | 0.00 | 0.00 | 0.0361 | 11.66% |
| 2.0% | 2025-05-07 to 2026-12-03 | 392 | 1 | full | 0.39 | 0.00 | 0.00 | 0.0028 | 1.24% |
| 2.0% | 2025-05-07 to 2026-12-03 | 392 | 1 | volatility_only | 0.48 | 0.00 | 0.00 | 0.0027 | 1.01% |
| 2.0% | 2025-05-07 to 2026-12-03 | 392 | 1 | base_rate | 0.44 | 0.00 | 0.00 | 0.0028 | 1.70% |
| 2.0% | 2025-05-07 to 2026-12-03 | 392 | 1 | full_uncalibrated | 0.23 | 0.00 | 0.00 | 0.0378 | 12.19% |
| 3.0% | test | – | – | not trained: never reached 30 breaches to train on | – | – | – | – | – |
| 3.0% | since_2021 | – | – | not trained: never reached 30 breaches to train on | – | – | – | – | – |

Full model minus baseline, with 95% block-bootstrap intervals (higher AUC and lower Brier are better):

| Loss over | Period | Comparison | Difference | 95% interval |
|---|---|---|---|---|
| 1.0% | test | roc_auc vs volatility_only | +0.0793 | [-0.0109, +0.1673] |
| 1.0% | test | roc_auc vs base_rate | +0.1025 | [-0.0480, +0.2392] |
| 1.0% | test | pr_auc vs volatility_only | +0.0222 | [-0.0064, +0.0547] |
| 1.0% | test | pr_auc vs base_rate | +0.0254 | [-0.0067, +0.0668] |
| 1.0% | test | brier vs volatility_only | +0.0013 | [-0.0020, +0.0053] |
| 1.0% | test | brier vs base_rate | +0.0021 | [-0.0012, +0.0062] |
| 1.0% | since_2021 | roc_auc vs volatility_only | +0.0549 | [+0.0014, +0.1101] |
| 1.0% | since_2021 | roc_auc vs base_rate | +0.0220 | [-0.0605, +0.1119] |
| 1.0% | since_2021 | pr_auc vs volatility_only | +0.0315 | [+0.0052, +0.0613] |
| 1.0% | since_2021 | pr_auc vs base_rate | +0.0178 | [-0.0115, +0.0529] |
| 1.0% | since_2021 | brier vs volatility_only | -0.0006 | [-0.0032, +0.0020] |
| 1.0% | since_2021 | brier vs base_rate | +0.0013 | [-0.0008, +0.0035] |
| 1.5% | test | roc_auc vs volatility_only | +0.1086 | [-0.1500, +0.2828] |
| 1.5% | test | roc_auc vs base_rate | +0.3396 | [-0.0505, +0.6190] |
| 1.5% | test | pr_auc vs volatility_only | +0.1118 | [-0.0036, +0.2945] |
| 1.5% | test | pr_auc vs base_rate | +0.1155 | [-0.0092, +0.3015] |
| 1.5% | test | brier vs volatility_only | -0.0007 | [-0.0018, +0.0000] |
| 1.5% | test | brier vs base_rate | -0.0009 | [-0.0018, -0.0001] |
| 1.5% | since_2021 | roc_auc vs volatility_only | +0.0239 | [-0.0561, +0.1059] |
| 1.5% | since_2021 | roc_auc vs base_rate | +0.0628 | [-0.0584, +0.2059] |
| 1.5% | since_2021 | pr_auc vs volatility_only | +0.0076 | [-0.0165, +0.0676] |
| 1.5% | since_2021 | pr_auc vs base_rate | +0.0076 | [-0.0143, +0.0712] |
| 1.5% | since_2021 | brier vs volatility_only | -0.0004 | [-0.0009, +0.0001] |
| 1.5% | since_2021 | brier vs base_rate | -0.0005 | [-0.0009, +0.0000] |

Losses over 2%, 2025-05-28 to 2026-12-03, flagging above 10%: 0 breaches flagged, 1 missed, 0 false alarms, 376 quiet days. Mean return on flagged days –, on other days 0.00%.

| Group | Predicted | Observed | Days | Breaches |
|---|---|---|---|---|
| 1 | 0.43% | 0.00% | 76 | 0 |
| 2 | 0.63% | 1.33% | 75 | 1 |
| 3 | 0.86% | 0.00% | 75 | 0 |
| 4 | 1.21% | 0.00% | 75 | 0 |
| 5 | 2.73% | 0.00% | 76 | 0 |

Losses over 2%, 2025-05-07 to 2026-12-03, flagging above 10%: 0 breaches flagged, 1 missed, 1 false alarms, 390 quiet days. Mean return on flagged days -0.71%, on other days 0.01%.

| Group | Predicted | Observed | Days | Breaches |
|---|---|---|---|---|
| 1 | 0.59% | 0.00% | 79 | 0 |
| 2 | 0.76% | 1.28% | 78 | 1 |
| 3 | 0.96% | 0.00% | 78 | 0 |
| 4 | 1.28% | 0.00% | 78 | 0 |
| 5 | 2.82% | 0.00% | 79 | 0 |

Cross-validation before the test period (TimeSeriesSplit, 5-day gap, losses over 2%):

| Fold starts | Days | Breaches | ROC-AUC | Brier |
|---|---|---|---|---|
| 2020-01-21 | – | – | not trained: only 0 days with a loss over 2.0% in 186; at least 30 needed to train | – |
| 2020-10-23 | – | – | not trained: only 17 days with a loss over 2.0% in 375; at least 30 needed to train | – |
| 2021-07-29 | – | – | not trained: only 21 days with a loss over 2.0% in 564; at least 30 needed to train | – |
| 2022-05-05 | – | – | not trained: only 25 days with a loss over 2.0% in 753; at least 30 needed to train | – |
| 2023-02-03 | – | – | not trained: only 27 days with a loss over 2.0% in 942; at least 30 needed to train | – |

### 99% VaR from Method 1 against Method 2, India, test period

| Method | Days | Breaches | Rate | Kupiec p | Tick loss (bp) | Mean VaR | Days without an answer |
|---|---|---|---|---|---|---|---|
| fhs_evt | 755 | 10 | 1.32% | 0.39 | 2.47 | 2.03% | 0 |
| quantile_trees | 755 | 10 | 1.32% | 0.39 | 2.36 | 1.91% | 0 |
| classifier_grid | 379 | 8 | 2.11% | 0.06 | 2.59 | 1.44% | 376 |

## Does the breach model beat volatility alone?

Test period, Holm-adjusted over every row. For AUC higher is better; for Brier lower is.

| Market | Loss over | Measure | Difference | 95% interval | Holm p |
|---|---|---|---|---|---|
| US | 1.0% | roc_auc | +0.0681 | [-0.0484, +0.1645] | 1.000 |
| US | 1.0% | brier | +0.0056 | [-0.0011, +0.0177] | 1.000 |
| US | 1.5% | roc_auc | +0.1977 | [-0.0788, +0.4080] | 1.000 |
| US | 1.5% | brier | -0.0004 | [-0.0012, +0.0003] | 1.000 |
| US | 2.0% | roc_auc | +0.4309 | [+0.2850, +0.6339] | 0.010 |
| US | 2.0% | brier | +0.0014 | [-0.0005, +0.0045] | 1.000 |
| India | 1.0% | roc_auc | +0.0793 | [-0.0109, +0.1673] | 0.702 |
| India | 1.0% | brier | +0.0013 | [-0.0020, +0.0053] | 1.000 |
| India | 1.5% | roc_auc | +0.1086 | [-0.1500, +0.2828] | 1.000 |
| India | 1.5% | brier | -0.0007 | [-0.0018, +0.0000] | 0.768 |

![US VaR](var_us.png)

![India VaR](var_india.png)

![Breach rates](var_rates.png)

![What drives the US breach model](var_drivers.png)
