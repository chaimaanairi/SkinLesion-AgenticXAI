# LLM judge results (Stage 5 claim sample)

Judge model: claude-opus-5-5; claims judged: 150 of 150
Tokens: input 436,816, output 14,007

Exact-copy claims judged S by the judge: 6 of 6

## T7 Judge labels per system (weighted to all claims, 95% bootstrap CI)

        labelled  supported_weighted  partly  unsupported  ci_low  ci_high
system                                                                    
b1          30.0               0.300   0.333        0.367   0.133    0.467
b2          40.0               0.879   0.121        0.000   0.735    0.991
b3          40.0               0.948   0.052        0.000   0.860    0.995
b4          40.0               0.950   0.050        0.000   0.875    1.000

## T10 Differences in judge-supported rate (independent samples, 95% bootstrap CI)

comparison  difference  ci_low  ci_high
   B2 - B1       0.579   0.343    0.782
   B3 - B2       0.069  -0.066    0.223
   B4 - B3       0.002  -0.090    0.108
   B4 - B2       0.071  -0.058    0.220

## T8 Verifier against judge labels (weighted)

 labelled  precision_rejects  recall_unsupported
      120              0.168               0.106

Positive class: claim not supported (P or U). Precision: share of verifier rejections the judge also finds unsupported. Recall: share of unsupported claims the verifier rejects.
