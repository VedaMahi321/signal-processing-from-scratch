# 15. Adaptive filters: LMS and RLS identifying an unknown FIR system

```text
Desired signal d[n] = w_o^T u[n] + v[n], u[n] = [x[n], ..., x[n-M+1]].
LMS:  e = d - w^T u,   w <- w + mu e u
      stable in the mean for 0 < mu < 2 / lambda_max(R).
      Excess MSE (misadjustment) for small mu:  J_ex / J_min ~ mu tr(R) / 2.
RLS:  k = P u / (lam + u^T P u),  e = d - w^T u,  w <- w + k e,
      P <- (P - k u^T P) / lam.
      Converges in roughly 2M samples, independent of the eigenvalue spread.
Reference: S. Haykin, Adaptive Filter Theory, 5th ed., Pearson, 2014.
```

![learning_curves](figures/learning_curves.png)

## Run

```
python adaptive_lms_rls.py
```

MATLAB: run `adaptive_lms_rls.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
