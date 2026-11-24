| Window scores | dim | OOF per-window mAP | CV detection mAP | test per-window mAP | test mAP@0.3 | @0.5 | @0.7 | test avg mAP |
|---|---|---|---|---|---|---|---|---|
| zero-shot P(yes) (no training) | - | 0.454 (no fit) | 0.102 | 0.432 | 0.187 | 0.068 | 0.013 | 0.085 |
| head on zero-shot margins | 20 | 0.468 | 0.140 | 0.488 | 0.324 | 0.141 | 0.035 | 0.159 |
| margins + neighbours/differences | 140 | 0.515 | 0.194 | 0.519 | 0.362 | 0.180 | 0.052 | 0.194 |
| head on centre-frame vision features | 2560 | 0.471 | 0.163 | 0.492 | 0.298 | 0.157 | 0.050 | 0.166 |
| centre-frame vision + context | 17920 | 0.462 | 0.180 | 0.484 | 0.331 | 0.190 | 0.062 | 0.191 |
| head on LM last-token feature | 2560 | 0.457 | 0.147 | 0.471 | 0.267 | 0.134 | 0.050 | 0.146 |
| LM last token + context | 17920 | 0.418 | 0.121 | 0.444 | 0.261 | 0.140 | 0.045 | 0.145 |
| LM image-token mean + context | 17920 | 0.460 | 0.152 | 0.496 | 0.312 | 0.162 | 0.058 | 0.174 |
