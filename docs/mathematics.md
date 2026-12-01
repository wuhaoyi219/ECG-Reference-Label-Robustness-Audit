# Average precision and finite-cohort certificates

For one score vector $s$ let $w_i$ be its integer multiplicities, $y_i$ its positive indicators, $P=\sum_i w_i y_i$ and $d_i=\sum_{j:s_j\ge s_i}w_j$. Ignore all zero-weight rows. Grouped, non-interpolated AP satisfies

$$P\,\mathrm{AP}(s,y)=\sum_i w_i y_i\,\frac{\sum_{j:s_j\ge s_i}w_jy_j}{d_i}.$$

Within a tied score block the denominator counts the entire block. Its total positive mass contributes once at that block's precision. AP is undefined at $P=0$.

### The quadratic coefficients

Write $Y$ for the baseline positive rows, $C$ for eligible rows and $x_i$ for the decision to add $i\in C$. Write $H_i=\sum_{j\in Y:d_j\le d_i}w_j$. The numerator on the updated reference is

$$N_s(x)=N_s(0)+\sum_{i\in C}l_ix_i+\sum_{i<j}p_{ij}x_ix_j,$$

$$N_s(0)=\sum_{u\in Y}\frac{w_uH_u}{d_u},\qquad
l_i=w_i\left[\frac{H_i+w_i}{d_i}+\sum_{u\in Y:d_u\ge d_i}\frac{w_u}{d_u}\right],$$

$$p_{ij}=w_iw_j\left[\frac{\mathbf{1}\{d_j\le d_i\}}{d_i}+
\frac{\mathbf{1}\{d_i\le d_j\}}{d_j}\right].$$

These terms follow by expanding the products $y_i y_j$. A non-tied pair contributes $w_iw_j/\max(d_i,d_j)$. A tied pair contributes $2w_iw_j/d_i$ because both ordered terms participate. The stored symmetric matrix has a zero diagonal. Sum its upper triangle once. The common updated positive denominator for both rankings is $P+\sum_{i\in C} w_i x_i$.

### Feasibility and outward rounding

Choose the order of A and B so that the original oriented numerator difference is negative. For margin $\delta$, subtract $\delta(P+\sum w_ix_i)$ from the oriented numerator difference. Compare strictly with zero for zero margin and inclusively for positive margin. The public interface accepts margins on the $10^{-9}$ grid from 0 to 1.

For each positive reciprocal $1/d_i$, the frozen implementation uses $\lfloor Q/d_i\rfloor$ and $\lceil Q/d_i\rceil$ with integer division at $Q=10^9$. Counts and indicators are nonnegative. Subtract the opposing upper enclosure from the first lower enclosure to obtain a valid lower polynomial. Reverse these choices to obtain the upper polynomial. The inclusive decision is implemented by adding one to both integer bounds before using the strict integer predicate. A lower bound at least zero before the shift proves inclusive feasibility. A strictly negative upper bound before the shift excludes it. Uncertain signs remain unresolved. Integer-size guards protect intermediate sums. Direct witness rescoring uses rational arithmetic at original score thresholds.

### Excluding cardinalities

Let $b,v_i,p_{ij}$ be upper-polynomial coefficients after the margin adjustment. For a subset with $k>0$, define $u_i(k)=2v_i+\operatorname{TopSum}_{k-1}\{p_{ij}:j\ne i\}$. The doubled objective is bounded above by $2b+\operatorname{TopSum}_{k}\{u_i(k)\}$. Each selected row's $k-1$ interactions are bounded by its largest $k-1$ off-diagonal terms, including negative ones when necessary. Each pair is counted twice. For $k=0$ the constant is exact up to its enclosure.

The branch search can force inclusions or exclusions using the same cap with one row exchanged. Otherwise it partitions completions into the disjoint cases that include or exclude a pivot. Reaching the node limit leaves that branch open. An exact minimum requires one feasible witness and exclusions of every smaller size. An impossibility result requires exclusions through the entire candidate count. A feasible greedy solution alone proves an upper bound. Independent archive verification rebuilds rational coefficients, rounds signed upper coefficients outward, and repeats exclusion checks with a separate implementation. Small generated cohorts also have an exhaustive integer oracle. [Verification and archive](reproducibility.md)
