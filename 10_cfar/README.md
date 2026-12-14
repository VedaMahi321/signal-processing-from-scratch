# 10. Cell-averaging CFAR on square-law detected complex Gaussian noise

```text
After a square-law detector, noise power in each cell is exponential with
unknown mean mu. CA-CFAR estimates mu from Nt training cells (guard cells
around the cell under test are skipped) and declares a detection if
    x_CUT > alpha * (1/Nt) sum x_train,
    alpha = Nt (Pfa^(-1/Nt) - 1)
which gives exactly the design Pfa for i.i.d. exponential noise, whatever mu.
For a Swerling-1 target with mean SNR s in the CUT:
    Pd = (1 + alpha / (Nt (1 + s)))^(-Nt)
```

![cfar](figures/cfar.png)

## Run

```
python ca_cfar.py
```

MATLAB: run `ca_cfar.m`. Both versions print PASS or FAIL for each check.

[Back to the topic list](../README.md)
