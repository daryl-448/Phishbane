# Unchanged stage 1 on the crypto scam datasets (C2)

Scores the kept pages of each dataset's development part with the refit stage-1 models. A page is flagged when its score is above the run's val threshold for FPR x. Each cell gives the pages flagged, then their share with a 95% Wilson interval. A slice with no pages is undefined.

## Val thresholds

| run | val FPR target | threshold | val benign | val FPR |
| --- | --- | --- | --- | --- |
| url_html | 0.01 | 0.1493 | 7128 | 0.00996 |
| url_html | 0.001 | 3.9335 | 7128 | 0.00098 |
| url_html_dom_trees | 0.01 | -0.5747 | 7128 | 0.00996 |
| url_html_dom_trees | 0.001 | 2.7651 | 7128 | 0.00098 |

## Pages by drop reason

Every row of pages.parquet. A kept page has no drop reason.

| dataset | part | category | drop | pages |
| --- | --- | --- | --- | --- |
| scamferret | dev | cryptocurrency | cross_part_host | 5 |
| scamferret | dev | cryptocurrency | cross_part_near_dup | 38 |
| scamferret | dev | cryptocurrency | dead_page | 62 |
| scamferret | dev | cryptocurrency | hand_dead | 2 |
| scamferret | dev | cryptocurrency | hand_scam | 23 |
| scamferret | dev | cryptocurrency | kept | 261 |
| scamferret | dev | cryptocurrency | train_domain | 2 |
| scamferret | dev | cryptocurrency | train_near_dup | 7 |
| scamferret | dev | investment | cross_part_near_dup | 62 |
| scamferret | dev | investment | dead_page | 3 |
| scamferret | dev | investment | kept | 327 |
| scamferret | dev | investment | train_near_dup | 8 |
| scamferret | heldout | cryptocurrency | dead_page | 8 |
| scamferret | heldout | cryptocurrency | kept | 389 |
| scamferret | heldout | cryptocurrency | train_domain | 1 |
| scamferret | heldout | cryptocurrency | train_near_dup | 2 |
| scamferret | heldout | investment | dead_page | 6 |
| scamferret | heldout | investment | kept | 386 |
| scamferret | heldout | investment | train_domain | 4 |
| scamferret | heldout | investment | train_near_dup | 4 |
| scamweb | dev | benign | archive_mismatch | 7 |
| scamweb | dev | benign | cross_part_host | 2 |
| scamweb | dev | benign | cross_part_near_dup | 18 |
| scamweb | dev | benign | dead_page | 6 |
| scamweb | dev | benign | kept | 1731 |
| scamweb | dev | benign | missing_archive | 13 |
| scamweb | dev | benign | train_domain | 116 |
| scamweb | dev | benign | train_near_dup | 12 |
| scamweb | dev | cryptocurrency_investment | archive_mismatch | 13 |
| scamweb | dev | cryptocurrency_investment | cross_part_near_dup | 84 |
| scamweb | dev | cryptocurrency_investment | dead_page | 5 |
| scamweb | dev | cryptocurrency_investment | kept | 519 |
| scamweb | dev | cryptocurrency_investment | train_domain | 38 |
| scamweb | dev | cryptocurrency_investment | train_near_dup | 15 |
| scamweb | dev | online_investment | archive_mismatch | 7 |
| scamweb | dev | online_investment | cross_part_host | 1 |
| scamweb | dev | online_investment | cross_part_near_dup | 9 |
| scamweb | dev | online_investment | dead_page | 1 |
| scamweb | dev | online_investment | kept | 252 |
| scamweb | dev | online_investment | train_domain | 8 |
| scamweb | dev | online_investment | train_near_dup | 3 |
| scamweb | dev | romance | dead_page | 1 |
| scamweb | dev | romance | kept | 17 |
| scamweb | heldout | benign | archive_mismatch | 2 |
| scamweb | heldout | benign | dead_page | 1 |
| scamweb | heldout | benign | kept | 312 |
| scamweb | heldout | benign | missing_archive | 2 |
| scamweb | heldout | benign | train_domain | 18 |
| scamweb | heldout | benign | train_near_dup | 2 |
| scamweb | heldout | cryptocurrency_investment | archive_mismatch | 2 |
| scamweb | heldout | cryptocurrency_investment | dead_page | 1 |
| scamweb | heldout | cryptocurrency_investment | kept | 109 |
| scamweb | heldout | cryptocurrency_investment | train_domain | 4 |
| scamweb | heldout | cryptocurrency_investment | train_near_dup | 3 |
| scamweb | heldout | online_investment | archive_mismatch | 1 |
| scamweb | heldout | online_investment | kept | 47 |
| scamweb | heldout | online_investment | train_domain | 1 |
| scamweb | heldout | romance | dead_page | 1 |
| scamweb | heldout | romance | kept | 2 |

## Scam pages caught

| dataset | slice | pages | url_html @0.01 | url_html @0.001 | url_html_dom_trees @0.01 | url_html_dom_trees @0.001 |
| --- | --- | --- | --- | --- | --- | --- |
| scamferret | category=cryptocurrency | 97 | 73, 0.7526 [0.6582, 0.8277] | 19, 0.1959 [0.1291, 0.2858] | 85, 0.8763 [0.7961, 0.9278] | 39, 0.4021 [0.3100, 0.5016] |
| scamferret | category=investment | 141 | 107, 0.7589 [0.6820, 0.8220] | 35, 0.2482 [0.1842, 0.3256] | 125, 0.8865 [0.8236, 0.9289] | 75, 0.5319 [0.4498, 0.6123] |
| scamweb | category=cryptocurrency_investment | 519 | 491, 0.9461 [0.9231, 0.9624] | 323, 0.6224 [0.5799, 0.6630] | 488, 0.9403 [0.9165, 0.9576] | 368, 0.7091 [0.6686, 0.7465] |
| scamweb | category=online_investment | 252 | 233, 0.9246 [0.8853, 0.9512] | 111, 0.4405 [0.3805, 0.5022] | 225, 0.8929 [0.8486, 0.9253] | 166, 0.6587 [0.5982, 0.7145] |
| scamweb | category=romance | 17 | 15, 0.8824 [0.6566, 0.9671] | 5, 0.2941 [0.1328, 0.5313] | 13, 0.7647 [0.5274, 0.9045] | 5, 0.2941 [0.1328, 0.5313] |
| scamferret | threat=credential | 0 | undefined | undefined | undefined | undefined |
| scamferret | threat=wallet_secret | 0 | undefined | undefined | undefined | undefined |
| scamferret | threat=drainer | 0 | undefined | undefined | undefined | undefined |
| scamferret | threat=investment | 238 | 180, 0.7563 [0.6980, 0.8065] | 54, 0.2269 [0.1783, 0.2842] | 210, 0.8824 [0.8352, 0.9173] | 114, 0.4790 [0.4164, 0.5423] |
| scamferret | threat=unknown | 0 | undefined | undefined | undefined | undefined |
| scamweb | threat=credential | 0 | undefined | undefined | undefined | undefined |
| scamweb | threat=wallet_secret | 0 | undefined | undefined | undefined | undefined |
| scamweb | threat=drainer | 0 | undefined | undefined | undefined | undefined |
| scamweb | threat=investment | 771 | 724, 0.9390 [0.9199, 0.9539] | 434, 0.5629 [0.5277, 0.5975] | 713, 0.9248 [0.9040, 0.9414] | 534, 0.6926 [0.6591, 0.7242] |
| scamweb | threat=unknown | 17 | 15, 0.8824 [0.6566, 0.9671] | 5, 0.2941 [0.1328, 0.5313] | 13, 0.7647 [0.5274, 0.9045] | 5, 0.2941 [0.1328, 0.5313] |
| scamweb | archive=live | 262 | 249, 0.9504 [0.9170, 0.9708] | 160, 0.6107 [0.5505, 0.6677] | 246, 0.9389 [0.9031, 0.9621] | 207, 0.7901 [0.7367, 0.8350] |
| scamweb | archive=wayback | 526 | 490, 0.9316 [0.9067, 0.9502] | 279, 0.5304 [0.4877, 0.5727] | 480, 0.9125 [0.8853, 0.9338] | 332, 0.6312 [0.5891, 0.6713] |
| scamferret | ask=wallet_secret | 3 | 2, 0.6667 [0.2077, 0.9385] | 0, 0.0000 [0.0000, 0.5615] | 2, 0.6667 [0.2077, 0.9385] | 0, 0.0000 [0.0000, 0.5615] |
| scamferret | ask=password | 13 | 9, 0.6923 [0.4237, 0.8732] | 3, 0.2308 [0.0818, 0.5026] | 12, 0.9231 [0.6669, 0.9863] | 6, 0.4615 [0.2321, 0.7086] |
| scamferret | ask=neither | 222 | 169, 0.7613 [0.7010, 0.8126] | 51, 0.2297 [0.1793, 0.2894] | 196, 0.8829 [0.8339, 0.9188] | 108, 0.4865 [0.4215, 0.5519] |
| scamweb | ask=wallet_secret | 18 | 17, 0.9444 [0.7424, 0.9901] | 11, 0.6111 [0.3862, 0.7970] | 15, 0.8333 [0.6078, 0.9416] | 11, 0.6111 [0.3862, 0.7970] |
| scamweb | ask=password | 60 | 54, 0.9000 [0.7985, 0.9534] | 26, 0.4333 [0.3157, 0.5590] | 54, 0.9000 [0.7985, 0.9534] | 36, 0.6000 [0.4737, 0.7143] |
| scamweb | ask=neither | 710 | 668, 0.9408 [0.9210, 0.9559] | 402, 0.5662 [0.5295, 0.6022] | 657, 0.9254 [0.9036, 0.9425] | 492, 0.6930 [0.6581, 0.7258] |

## Legitimate pages flagged

| dataset | slice | pages | url_html @0.01 | url_html @0.001 | url_html_dom_trees @0.01 | url_html_dom_trees @0.001 |
| --- | --- | --- | --- | --- | --- | --- |
| scamferret | category=cryptocurrency | 164 | 58, 0.3537 [0.2846, 0.4294] | 6, 0.0366 [0.0169, 0.0775] | 102, 0.6220 [0.5457, 0.6926] | 25, 0.1524 [0.1054, 0.2154] |
| scamferret | category=investment | 186 | 12, 0.0645 [0.0373, 0.1094] | 3, 0.0161 [0.0055, 0.0463] | 19, 0.1022 [0.0664, 0.1540] | 4, 0.0215 [0.0084, 0.0540] |
| scamweb | category=benign | 1731 | 386, 0.2230 [0.2040, 0.2432] | 87, 0.0503 [0.0409, 0.0616] | 480, 0.2773 [0.2567, 0.2989] | 123, 0.0711 [0.0599, 0.0841] |
| scamferret | crypto | 103 | 43, 0.4175 [0.3269, 0.5140] | 5, 0.0485 [0.0209, 0.1086] | 70, 0.6796 [0.5844, 0.7619] | 19, 0.1845 [0.1214, 0.2702] |
| scamweb | crypto | 46 | 38, 0.8261 [0.6928, 0.9091] | 23, 0.5000 [0.3612, 0.6388] | 38, 0.8261 [0.6928, 0.9091] | 23, 0.5000 [0.3612, 0.6388] |

## Go or no-go for C3

**go.** C3 starts when, at the val threshold for FPR 0.001, either run misses at least 1/3 of the scam pages of one (dataset, threat) row whose threat is not unknown and that holds at least 30 pages.

The rows that decide it:

| dataset | threat | pages | miss url_html | miss url_html_dom_trees | misses >= 1/3 |
| --- | --- | --- | --- | --- | --- |
| scamferret | investment | 238 | 0.7731 | 0.5210 | yes |
| scamweb | investment | 771 | 0.4371 | 0.3074 | yes |
