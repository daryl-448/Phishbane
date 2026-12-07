# C6 static comparison, heldout part

Four frozen static models score the kept heldout pages of C2's two crypto scam datasets, without ScamWeb's romance pages, at each one's threshold for a total FPR of 0.001 on PhreshPhish val (docs/PLAN.md, C6, Protocol, Static comparison). Each count cell gives the pages above the threshold, then their share with a 95% Wilson interval.

## Models and thresholds

| model | pickles | threshold | offsets t1, t2 | threshold from |
| --- | --- | --- | --- | --- |
| url_html | url_html.pkl | 3.9335 |  | scores-val.parquet of url_html, val FPR 0.001 |
| url_html_dom_trees | url_html_dom_trees.pkl | 2.7651 |  | scores-val.parquet of url_html_dom_trees, val FPR 0.001 |
| retrain | c3-retrain.pkl | 3.5441 |  | crypto_c3/report.json |
| union | url_html.pkl, c3-crypto.pkl | 0.0000 | 4.0316, -0.6027 | crypto_c3/select.json |

## Pages

1243 pages scored: 1231 compared and 12 dropped by hand (hand_scam 8, hand_dead 4). 2 kept pages of the part have threat unknown and are not scored. The compared pages form 1015 groups, the largest of 147 pages.

## Scam pages caught

| dataset | category | pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | all | 551 | 286, 0.5191 [0.4773, 0.5605] | 367, 0.6661 [0.6257, 0.7042] | 461, 0.8367 [0.8035, 0.8652] | 524, 0.9510 [0.9296, 0.9661] |
| scamferret | all | 395 | 215, 0.5443 [0.4950, 0.5928] | 263, 0.6658 [0.6179, 0.7105] | 352, 0.8911 [0.8566, 0.9182] | 379, 0.9595 [0.9352, 0.9749] |
| scamferret | cryptocurrency | 197 | 161, 0.8173 [0.7574, 0.8650] | 173, 0.8782 [0.8251, 0.9168] | 186, 0.9442 [0.9028, 0.9685] | 194, 0.9848 [0.9562, 0.9948] |
| scamferret | investment | 198 | 54, 0.2727 [0.2155, 0.3386] | 90, 0.4545 [0.3867, 0.5241] | 166, 0.8384 [0.7808, 0.8831] | 185, 0.9343 [0.8909, 0.9612] |
| scamweb | all | 156 | 71, 0.4551 [0.3790, 0.5334] | 104, 0.6667 [0.5895, 0.7359] | 109, 0.6987 [0.6227, 0.7652] | 145, 0.9295 [0.8782, 0.9602] |
| scamweb | cryptocurrency_investment | 109 | 57, 0.5229 [0.4300, 0.6143] | 77, 0.7064 [0.6151, 0.7837] | 83, 0.7615 [0.6734, 0.8317] | 102, 0.9358 [0.8733, 0.9685] |
| scamweb | online_investment | 47 | 14, 0.2979 [0.1865, 0.4398] | 27, 0.5745 [0.4328, 0.7049] | 26, 0.5532 [0.4125, 0.6859] | 43, 0.9149 [0.8007, 0.9664] |

## Legitimate pages flagged

| dataset | category | pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | all | 680 | 39, 0.0574 [0.0422, 0.0774] | 61, 0.0897 [0.0705, 0.1136] | 19, 0.0279 [0.0180, 0.0432] | 53, 0.0779 [0.0601, 0.1005] |
| scamferret | all | 368 | 22, 0.0598 [0.0398, 0.0889] | 37, 0.1005 [0.0738, 0.1355] | 16, 0.0435 [0.0269, 0.0695] | 34, 0.0924 [0.0669, 0.1263] |
| scamferret | cryptocurrency | 180 | 11, 0.0611 [0.0345, 0.1061] | 27, 0.1500 [0.1052, 0.2094] | 5, 0.0278 [0.0119, 0.0634] | 21, 0.1167 [0.0776, 0.1718] |
| scamferret | investment | 188 | 11, 0.0585 [0.0330, 0.1017] | 10, 0.0532 [0.0291, 0.0951] | 11, 0.0585 [0.0330, 0.1017] | 13, 0.0691 [0.0409, 0.1147] |
| scamweb | all | 312 | 17, 0.0545 [0.0343, 0.0855] | 24, 0.0769 [0.0522, 0.1119] | 3, 0.0096 [0.0033, 0.0279] | 19, 0.0609 [0.0393, 0.0931] |
| scamweb | benign | 312 | 17, 0.0545 [0.0343, 0.0855] | 24, 0.0769 [0.0522, 0.1119] | 3, 0.0096 [0.0033, 0.0279] | 19, 0.0609 [0.0393, 0.0931] |

## ScamFerret legitimate crypto sites without the hand drops

| pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- |
| 192 | 12, 0.0625 [0.0361, 0.1061] | 28, 0.1458 [0.1029, 0.2027] | 8, 0.0417 [0.0213, 0.0801] | 27, 0.1406 [0.0985, 0.1969] |

## C3's metric

The share of scams flagged minus the share of legitimate pages flagged. Each interval comes from 2000 draws of the page groups (seed 0), the same draws for every model, with the thresholds fixed.

| scope | scams | legitimate | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | 551 | 680 | +0.462 [+0.277, +0.625] | +0.576 [+0.418, +0.705] | +0.809 [+0.713, +0.876] | +0.873 [+0.830, +0.905] |
| scamferret | 395 | 368 | +0.485 [+0.211, +0.680] | +0.565 [+0.338, +0.720] | +0.848 [+0.744, +0.908] | +0.867 [+0.808, +0.905] |
| scamweb | 156 | 312 | +0.401 [+0.314, +0.488] | +0.590 [+0.501, +0.672] | +0.689 [+0.607, +0.766] | +0.869 [+0.820, +0.914] |

## Paired differences in the metric

| scope | union - url_html | retrain - url_html |
| --- | --- | --- |
| all | +0.411 [+0.271, +0.579] | +0.347 [+0.246, +0.476] |
| scamferret | +0.383 [+0.206, +0.637] | +0.363 [+0.220, +0.582] |
| scamweb | +0.468 [+0.381, +0.553] | +0.288 [+0.197, +0.376] |

## Hand labels

codex and claude give the same verdict on 183 of 192 pages (0.953), Cohen's kappa 0.839.

| codex | claude | pages |
| --- | --- | --- |
| dead | dead | 4 |
| dead | ok | 1 |
| off_topic | off_topic | 15 |
| ok | off_topic | 1 |
| ok | ok | 156 |
| ok | scam | 1 |
| scam | ok | 5 |
| scam | scam | 8 |
| unclear | ok | 1 |
