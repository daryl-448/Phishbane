# C6 static comparison, dev part

Four frozen static models score the kept dev pages of C2's two crypto scam datasets, without ScamWeb's romance pages, at each one's threshold for a total FPR of 0.001 on PhreshPhish val (docs/PLAN.md, C6, Protocol, Static comparison). Each count cell gives the pages above the threshold, then their share with a 95% Wilson interval.

The development part holds the pages that C3's `retrain` and crypto models trained on, so its `retrain` and `union` rows measure no generalization. This run checks that the script reproduces C2's and C3's counts.

## Models and thresholds

| model | pickles | threshold | offsets t1, t2 | threshold from |
| --- | --- | --- | --- | --- |
| url_html | url_html.pkl | 3.9335 |  | scores-val.parquet of url_html, val FPR 0.001 |
| url_html_dom_trees | url_html_dom_trees.pkl | 2.7651 |  | scores-val.parquet of url_html_dom_trees, val FPR 0.001 |
| retrain | c3-retrain.pkl | 3.5441 |  | crypto_c3/report.json |
| union | url_html.pkl, c3-crypto.pkl | 0.0000 | 4.0316, -0.6027 | crypto_c3/select.json |

## Pages

3115 pages scored: 3090 compared and 25 dropped by hand (hand_scam 23, hand_dead 2). 17 kept pages of the part have threat unknown and are not scored. The compared pages form 2931 groups, the largest of 11 pages.

## Scam pages caught

| dataset | category | pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | all | 1009 | 488, 0.4836 [0.4529, 0.5145] | 648, 0.6422 [0.6122, 0.6712] | 945, 0.9366 [0.9198, 0.9500] | 994, 0.9851 [0.9756, 0.9910] |
| scamferret | all | 238 | 54, 0.2269 [0.1783, 0.2842] | 114, 0.4790 [0.4164, 0.5423] | 231, 0.9706 [0.9405, 0.9857] | 237, 0.9958 [0.9766, 0.9993] |
| scamferret | cryptocurrency | 97 | 19, 0.1959 [0.1291, 0.2858] | 39, 0.4021 [0.3100, 0.5016] | 92, 0.9485 [0.8850, 0.9778] | 96, 0.9897 [0.9439, 0.9982] |
| scamferret | investment | 141 | 35, 0.2482 [0.1842, 0.3256] | 75, 0.5319 [0.4498, 0.6123] | 139, 0.9858 [0.9498, 0.9961] | 141, 1.0000 [0.9735, 1.0000] |
| scamweb | all | 771 | 434, 0.5629 [0.5277, 0.5975] | 534, 0.6926 [0.6591, 0.7242] | 714, 0.9261 [0.9054, 0.9425] | 757, 0.9818 [0.9698, 0.9892] |
| scamweb | cryptocurrency_investment | 519 | 323, 0.6224 [0.5799, 0.6630] | 368, 0.7091 [0.6686, 0.7465] | 485, 0.9345 [0.9098, 0.9527] | 514, 0.9904 [0.9776, 0.9959] |
| scamweb | online_investment | 252 | 111, 0.4405 [0.3805, 0.5022] | 166, 0.6587 [0.5982, 0.7145] | 229, 0.9087 [0.8668, 0.9384] | 243, 0.9643 [0.9335, 0.9811] |

## Legitimate pages flagged

| dataset | category | pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | all | 2081 | 96, 0.0461 [0.0379, 0.0560] | 152, 0.0730 [0.0626, 0.0850] | 5, 0.0024 [0.0010, 0.0056] | 98, 0.0471 [0.0388, 0.0571] |
| scamferret | all | 350 | 9, 0.0257 [0.0136, 0.0481] | 29, 0.0829 [0.0583, 0.1165] | 3, 0.0086 [0.0029, 0.0249] | 13, 0.0371 [0.0218, 0.0625] |
| scamferret | cryptocurrency | 164 | 6, 0.0366 [0.0169, 0.0775] | 25, 0.1524 [0.1054, 0.2154] | 2, 0.0122 [0.0034, 0.0434] | 10, 0.0610 [0.0335, 0.1086] |
| scamferret | investment | 186 | 3, 0.0161 [0.0055, 0.0463] | 4, 0.0215 [0.0084, 0.0540] | 1, 0.0054 [0.0009, 0.0298] | 3, 0.0161 [0.0055, 0.0463] |
| scamweb | all | 1731 | 87, 0.0503 [0.0409, 0.0616] | 123, 0.0711 [0.0599, 0.0841] | 2, 0.0012 [0.0003, 0.0042] | 85, 0.0491 [0.0399, 0.0603] |
| scamweb | benign | 1731 | 87, 0.0503 [0.0409, 0.0616] | 123, 0.0711 [0.0599, 0.0841] | 2, 0.0012 [0.0003, 0.0042] | 85, 0.0491 [0.0399, 0.0603] |

## ScamFerret legitimate crypto sites without the hand drops

| pages | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- |
| 189 | 11, 0.0582 [0.0328, 0.1012] | 33, 0.1746 [0.1271, 0.2351] | 16, 0.0847 [0.0528, 0.1331] | 27, 0.1429 [0.1001, 0.1999] |

## C3's metric

The share of scams flagged minus the share of legitimate pages flagged. Each interval comes from 2000 draws of the page groups (seed 0), the same draws for every model, with the thresholds fixed.

| scope | scams | legitimate | url_html | url_html_dom_trees | retrain | union |
| --- | --- | --- | --- | --- | --- | --- |
| all | 1009 | 2081 | +0.438 [+0.405, +0.472] | +0.569 [+0.535, +0.602] | +0.934 [+0.918, +0.949] | +0.938 [+0.925, +0.950] |
| scamferret | 238 | 350 | +0.201 [+0.144, +0.262] | +0.396 [+0.324, +0.466] | +0.962 [+0.938, +0.984] | +0.959 [+0.937, +0.979] |
| scamweb | 771 | 1731 | +0.513 [+0.474, +0.552] | +0.622 [+0.583, +0.661] | +0.925 [+0.906, +0.943] | +0.933 [+0.917, +0.947] |

## Paired differences in the metric

| scope | union - url_html | retrain - url_html |
| --- | --- | --- |
| all | +0.501 [+0.467, +0.534] | +0.497 [+0.461, +0.532] |
| scamferret | +0.757 [+0.700, +0.813] | +0.761 [+0.702, +0.819] |
| scamweb | +0.420 [+0.382, +0.458] | +0.412 [+0.372, +0.453] |

## Reproduction of C2 and C3

115 of 115 checks match.

| source | row | model | expected | got | match |
| --- | --- | --- | --- | --- | --- |
| C2 | threshold | url_html | 3.9335402305119116 | 3.9335402305119116 | yes |
| C2 | threshold | url_html_dom_trees | 2.7650811575113017 | 2.7650811575113017 | yes |
| C2 | scam scamferret category=cryptocurrency | url_html | 97, 19 | 97, 19 | yes |
| C2 | scam scamferret category=cryptocurrency | url_html_dom_trees | 97, 39 | 97, 39 | yes |
| C2 | scam scamferret category=investment | url_html | 141, 35 | 141, 35 | yes |
| C2 | scam scamferret category=investment | url_html_dom_trees | 141, 75 | 141, 75 | yes |
| C2 | scam scamweb category=cryptocurrency_investment | url_html | 519, 323 | 519, 323 | yes |
| C2 | scam scamweb category=cryptocurrency_investment | url_html_dom_trees | 519, 368 | 519, 368 | yes |
| C2 | scam scamweb category=online_investment | url_html | 252, 111 | 252, 111 | yes |
| C2 | scam scamweb category=online_investment | url_html_dom_trees | 252, 166 | 252, 166 | yes |
| C2 | scam scamweb category=romance | url_html | 17, 5 | 17, 5 | yes |
| C2 | scam scamweb category=romance | url_html_dom_trees | 17, 5 | 17, 5 | yes |
| C2 | scam scamferret threat=credential | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=credential | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=wallet_secret | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=wallet_secret | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=drainer | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=drainer | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=investment | url_html | 238, 54 | 238, 54 | yes |
| C2 | scam scamferret threat=investment | url_html_dom_trees | 238, 114 | 238, 114 | yes |
| C2 | scam scamferret threat=unknown | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamferret threat=unknown | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=credential | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=credential | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=wallet_secret | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=wallet_secret | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=drainer | url_html | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=drainer | url_html_dom_trees | 0, 0 | 0, 0 | yes |
| C2 | scam scamweb threat=investment | url_html | 771, 434 | 771, 434 | yes |
| C2 | scam scamweb threat=investment | url_html_dom_trees | 771, 534 | 771, 534 | yes |
| C2 | scam scamweb threat=unknown | url_html | 17, 5 | 17, 5 | yes |
| C2 | scam scamweb threat=unknown | url_html_dom_trees | 17, 5 | 17, 5 | yes |
| C2 | scam scamweb archive=live | url_html | 262, 160 | 262, 160 | yes |
| C2 | scam scamweb archive=live | url_html_dom_trees | 262, 207 | 262, 207 | yes |
| C2 | scam scamweb archive=wayback | url_html | 526, 279 | 526, 279 | yes |
| C2 | scam scamweb archive=wayback | url_html_dom_trees | 526, 332 | 526, 332 | yes |
| C2 | scam scamferret ask=wallet_secret | url_html | 3, 0 | 3, 0 | yes |
| C2 | scam scamferret ask=wallet_secret | url_html_dom_trees | 3, 0 | 3, 0 | yes |
| C2 | scam scamferret ask=password | url_html | 13, 3 | 13, 3 | yes |
| C2 | scam scamferret ask=password | url_html_dom_trees | 13, 6 | 13, 6 | yes |
| C2 | scam scamferret ask=neither | url_html | 222, 51 | 222, 51 | yes |
| C2 | scam scamferret ask=neither | url_html_dom_trees | 222, 108 | 222, 108 | yes |
| C2 | scam scamweb ask=wallet_secret | url_html | 18, 11 | 18, 11 | yes |
| C2 | scam scamweb ask=wallet_secret | url_html_dom_trees | 18, 11 | 18, 11 | yes |
| C2 | scam scamweb ask=password | url_html | 60, 26 | 60, 26 | yes |
| C2 | scam scamweb ask=password | url_html_dom_trees | 60, 36 | 60, 36 | yes |
| C2 | scam scamweb ask=neither | url_html | 710, 402 | 710, 402 | yes |
| C2 | scam scamweb ask=neither | url_html_dom_trees | 710, 492 | 710, 492 | yes |
| C2 | legit scamferret category=cryptocurrency | url_html | 164, 6 | 164, 6 | yes |
| C2 | legit scamferret category=cryptocurrency | url_html_dom_trees | 164, 25 | 164, 25 | yes |
| C2 | legit scamferret category=investment | url_html | 186, 3 | 186, 3 | yes |
| C2 | legit scamferret category=investment | url_html_dom_trees | 186, 4 | 186, 4 | yes |
| C2 | legit scamweb category=benign | url_html | 1731, 87 | 1731, 87 | yes |
| C2 | legit scamweb category=benign | url_html_dom_trees | 1731, 123 | 1731, 123 | yes |
| C2 | legit scamferret crypto=True | url_html | 103, 5 | 103, 5 | yes |
| C2 | legit scamferret crypto=True | url_html_dom_trees | 103, 19 | 103, 19 | yes |
| C2 | legit scamweb crypto=True | url_html | 46, 23 | 46, 23 | yes |
| C2 | legit scamweb crypto=True | url_html_dom_trees | 46, 23 | 46, 23 | yes |
| C3 | threshold | url_html | 3.9335402305119116 | 3.9335402305119116 | yes |
| C3 | threshold | retrain | 3.5441035466643536 | 3.5441035466643536 | yes |
| C3 | threshold | union | 0.0 | 0.0 | yes |
| C3 | crypto val pages | - | 564 | 564 | yes |
| C3 | scam all all | url_html | 185, 79 | 185, 79 | yes |
| C3 | scam all all | retrain | 185, 133 | 185, 133 | yes |
| C3 | scam all all | union | 185, 172 | 185, 172 | yes |
| C3 | scam scamferret all | url_html | 47, 8 | 47, 8 | yes |
| C3 | scam scamferret all | retrain | 47, 41 | 47, 41 | yes |
| C3 | scam scamferret all | union | 47, 46 | 47, 46 | yes |
| C3 | scam scamferret cryptocurrency | url_html | 19, 2 | 19, 2 | yes |
| C3 | scam scamferret cryptocurrency | retrain | 19, 15 | 19, 15 | yes |
| C3 | scam scamferret cryptocurrency | union | 19, 18 | 19, 18 | yes |
| C3 | scam scamferret investment | url_html | 28, 6 | 28, 6 | yes |
| C3 | scam scamferret investment | retrain | 28, 26 | 28, 26 | yes |
| C3 | scam scamferret investment | union | 28, 28 | 28, 28 | yes |
| C3 | scam scamweb all | url_html | 138, 71 | 138, 71 | yes |
| C3 | scam scamweb all | retrain | 138, 92 | 138, 92 | yes |
| C3 | scam scamweb all | union | 138, 126 | 138, 126 | yes |
| C3 | scam scamweb cryptocurrency_investment | url_html | 91, 53 | 91, 53 | yes |
| C3 | scam scamweb cryptocurrency_investment | retrain | 91, 65 | 91, 65 | yes |
| C3 | scam scamweb cryptocurrency_investment | union | 91, 87 | 91, 87 | yes |
| C3 | scam scamweb online_investment | url_html | 47, 18 | 47, 18 | yes |
| C3 | scam scamweb online_investment | retrain | 47, 27 | 47, 27 | yes |
| C3 | scam scamweb online_investment | union | 47, 39 | 47, 39 | yes |
| C3 | legit all all | url_html | 379, 18 | 379, 18 | yes |
| C3 | legit all all | retrain | 379, 5 | 379, 5 | yes |
| C3 | legit all all | union | 379, 21 | 379, 21 | yes |
| C3 | legit scamferret all | url_html | 71, 2 | 71, 2 | yes |
| C3 | legit scamferret all | retrain | 71, 3 | 71, 3 | yes |
| C3 | legit scamferret all | union | 71, 6 | 71, 6 | yes |
| C3 | legit scamferret cryptocurrency | url_html | 33, 1 | 33, 1 | yes |
| C3 | legit scamferret cryptocurrency | retrain | 33, 2 | 33, 2 | yes |
| C3 | legit scamferret cryptocurrency | union | 33, 5 | 33, 5 | yes |
| C3 | legit scamferret investment | url_html | 38, 1 | 38, 1 | yes |
| C3 | legit scamferret investment | retrain | 38, 1 | 38, 1 | yes |
| C3 | legit scamferret investment | union | 38, 1 | 38, 1 | yes |
| C3 | legit scamweb all | url_html | 308, 16 | 308, 16 | yes |
| C3 | legit scamweb all | retrain | 308, 2 | 308, 2 | yes |
| C3 | legit scamweb all | union | 308, 15 | 308, 15 | yes |
| C3 | legit scamweb benign | url_html | 308, 16 | 308, 16 | yes |
| C3 | legit scamweb benign | retrain | 308, 2 | 308, 2 | yes |
| C3 | legit scamweb benign | union | 308, 15 | 308, 15 | yes |
| this report | scam scamferret cryptocurrency | url_html | 97, 19 | 97, 19 | yes |
| this report | scam scamferret cryptocurrency | url_html_dom_trees | 97, 39 | 97, 39 | yes |
| this report | scam scamferret investment | url_html | 141, 35 | 141, 35 | yes |
| this report | scam scamferret investment | url_html_dom_trees | 141, 75 | 141, 75 | yes |
| this report | scam scamweb cryptocurrency_investment | url_html | 519, 323 | 519, 323 | yes |
| this report | scam scamweb cryptocurrency_investment | url_html_dom_trees | 519, 368 | 519, 368 | yes |
| this report | scam scamweb online_investment | url_html | 252, 111 | 252, 111 | yes |
| this report | scam scamweb online_investment | url_html_dom_trees | 252, 166 | 252, 166 | yes |
| this report | legit scamferret cryptocurrency | url_html | 164, 6 | 164, 6 | yes |
| this report | legit scamferret cryptocurrency | url_html_dom_trees | 164, 25 | 164, 25 | yes |
| this report | legit scamferret investment | url_html | 186, 3 | 186, 3 | yes |
| this report | legit scamferret investment | url_html_dom_trees | 186, 4 | 186, 4 | yes |
| this report | legit scamweb benign | url_html | 1731, 87 | 1731, 87 | yes |
| this report | legit scamweb benign | url_html_dom_trees | 1731, 123 | 1731, 123 | yes |
