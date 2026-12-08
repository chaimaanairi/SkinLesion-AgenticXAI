# Stage 5 results

Run configuration: /Users/chaimaa/Documents/SkinLesion-AgenticXAI/experiments/agent/comparison/stage5/run_config.json

## T1 Systems (automatic measures)

system  explanations  claims  claims_per_explanation  claims_with_check_error  verifier_supported_rate  explanations_all_supported  recommendation_correct
    b1           200    1465                    7.33                      NaN                      NaN                         NaN                     1.0
    b2           200    1602                    8.01                      0.0                    0.931                        0.56                     1.0
    b3           200    1604                    8.02                      1.0                    0.928                        0.53                     1.0
    b4           200    1594                    7.97                      0.0                    1.000                        1.00                     1.0

## T2 Full agent (B4)

 cases  repaired  claims_rejected_in_draft  claims_removed_after_repair  recommendation_corrected
   200        94                       116                            8                         0

## T3 Verifier-supported rate by diagnosis risk

system        b2     b3   b4
risk                        
benign     0.940  0.941  1.0
malignant  0.921  0.913  1.0

## T4 Paired differences in supported rate (per case, 95% bootstrap CI)

difference   mean  ci_low  ci_high  cases
   b3 - b2 -0.004  -0.021    0.013    200
   b4 - b3  0.072   0.060    0.085    200
   b4 - b2  0.069   0.057    0.081    200

B4 removes the claims the verifier still rejects after one repair, so its verifier-supported rate is high by construction; the LLM-judge labels (judge_report.md) measure whether its claims are actually supported.

## T5 Cost and latency

           calls  cost_usd  tokens_in_mean  tokens_out_mean  latency_s_mean
system                                                                     
b1           200     2.136        1693.525          729.385           9.953
b2           200     4.653        7295.165          867.665           8.218
b3           200     3.674        4859.195          865.225           6.195
b4 repair     94     1.983        6232.245          863.330          12.163
total        694    12.446             NaN              NaN             NaN

## T6 Decisions and referral on the 200 cases (context only)

       cases  correct  referred
dx                             
akiec     20    0.650     1.000
bcc       25    0.800     1.000
bkl       30    0.900     0.300
df        12    0.667     0.417
mel       50    0.740     0.940
nv        50    0.960     0.100
vasc      13    0.846     0.154

Cases were sampled by diagnosis (melanoma and malignant classes over-represented); these are not test-set performance figures.
