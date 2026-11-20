# Related work for stage 2

This doc explains six phishing detectors that the design in [DESIGN.md](DESIGN.md) borrows from, and the PhreshPhish baselines that our numbers will sit next to. For each paper it asks one question. What part could run inside a browser extension, on the user's machine, and could we measure it on PhreshPhish?

## How to read the labels

Each claim carries one label.

- `[S]` means read from the source. The source is the paper PDF, the arXiv HTML, the authors' repository, or the venue's own page. The source is named in the section or listed in [Sources](#sources).
- `[I]` means inferred. I reasoned it from sources, but no source states it.

When I could not find something, the text says so. I did not fill gaps from memory.

Papers that report results on a 50% phish base rate cannot be compared directly with PhreshPhish numbers at 0.05% to 5%. PhreshPhish shows that precision falls sharply as the base rate drops. `[S]` Every paper below whose full text I could read evaluates on balanced or near-balanced test sets. `[S]` So their F1 and precision numbers say little about everyday-browsing false-positive rates. `[I]`

## Title and venue checks

- KnowPhish. The title is "KnowPhish: Large Language Models Meet Multimodal Knowledge Graphs for Enhancing Reference-Based Phishing Detection", USENIX Security 2024. This matches the brief. `[S]`
- PhishLLM. The paper's title is "Less Defined Knowledge and More True Alarms: Reference-based Phishing Detection without a Pre-defined Reference List", USENIX Security 2024. PhishLLM is the system name, not the title. `[S]` The official repository is now called PhishVLM and uses a different model from the paper. `[S]`
- PhishAgent. The venue is AAAI 2025, as an oral paper, and an arXiv version also exists. `[S]`
- SpecularNet. This is an arXiv preprint posted 2 March 2026. I found no peer-reviewed venue. `[S]`
- PHISHGRAPH. The paper is a full paper at IEEE NOMS 2026. The PDF's footer and its DOI name the venue. `[S]`
- PhishTrace. The paper is "PhishTrace: Characterizing Phishing Websites from Dynamic Features" by Ridwan Arefin Islam (McGill University) and Mohammad Mannan (Concordia University). APWG lists it as an accepted eCrime 2026 paper, scheduled for 3 November 2026. This matches the brief. `[S]` The full PDF is on Mohammad Mannan's publications page. It names no code release. `[S]` A different project with the same name exists. That project is the GitHub repository `shangshang0/phishtrace`, which describes an ICCS 2026 paper about interaction trace graphs from a Playwright crawler. That project is not the eCrime paper. `[S]`
- PhreshPhish. The paper is arXiv 2507.10854. The version I read is v2, dated 11 February 2026. `[S]`

## KnowPhish (USENIX Security 2024)

Yuexin Li, Chengyu Huang, Shumin Deng, Mei Lin Lock, Tri Cao, Nay Oo, Hoon Wei Lim, Bryan Hooi. 33rd USENIX Security Symposium, pages 793 to 810. [Paper page](https://www.usenix.org/conference/usenixsecurity24/presentation/li-yuexin), [PDF](https://www.usenix.org/system/files/usenixsecurity24-li-yuexin.pdf), [arXiv 2403.02253](https://arxiv.org/abs/2403.02253). `[S]`

The paper makes two contributions. The first is KnowPhish, a brand knowledge base (BKB). The second is KnowPhish Detector (KPD), a detector that can name the brand from HTML text when the page shows no logo. `[S]`

**What goes in and what comes out.**

- The BKB is built offline. The build searches Wikidata for brands in phishing-prone industries such as banks, postal services, and telecoms. It adds popular brands from general categories when the brand's domain is in the Tranco top 50k. The result is 20,514 brands. `[S]`
- Each brand entry holds a name, logos, legitimate domains, and aliases. Logos come from Wikidata, the brand's own site, and Google Image Search. Extra domains come from WHOIS organization matches against Tranco. Parent and subsidiary domains are shared through Wikidata `owned_by` and `parent_organization` edges. `[S]`
- KPD takes the URL, the HTML, and a screenshot. `[S]`
- Step 1. An LLM reads the HTML, with scripts and CSS removed, plus the URL. It writes a summary that names the claimed brand and says whether the page asks for credentials. `[S]`
- Step 2. A small multilingual model, XLM-RoBERTa, reads the HTML and the summary. It decides whether the page is a credential-requiring page (CRP). A non-CRP page is benign. `[S]`
- Step 3. The logo branch from PhishIntention finds a logo in the screenshot and matches it to the BKB. If no logo matches, the text brand from the LLM summary is matched exactly against BKB aliases. `[S]`
- Step 4. If the page's domain is not in the matched brand's domain list, the page is phishing. The output is a verdict plus the claimed brand. `[S]`

**Model size and runtime.**

- The default LLM is GPT-3.5-turbo-instruct, a hosted model. The paper also tested GPT-3.5-turbo, GPT-4, and LLaMA-2-7B. `[S]`
- The paper does not say which XLM-RoBERTa size it used. `[S]` The CRP classifier was trained on 2,555 labelled pages. `[S]`
- The logo branch uses the layout detector and logo matcher from PhishIntention. The paper gives no parameter counts. `[S]`
- KPD with KnowPhish averages 2.02 s per page on TR-OP and 1.64 s on SG-SCAN. The image-only detectors with KnowPhish take about 0.2 s. `[S]` Experiments ran on a server with 2 AMD EPYC 7543 CPUs and 8 Nvidia A40 GPUs. `[S]`
- The paper gives no dollar cost per page. `[S]`

**Can it run on-device?**

- The BKB lookup can run locally. A text-only BKB of names, aliases, and domains is small enough to ship in an extension. I estimate a few megabytes for 20k brands, but I did not measure this. `[I]`
- The LLM summary step sends the page HTML and URL to OpenAI. That breaks the privacy goal. `[I]`
- The paper's own LLM comparison points to a way around this. With LLaMA-2-7B in place of GPT-3.5-turbo-instruct, KPD scored 96.69% precision and 85.38% recall, against 97.84% and 86.90%. `[S]` The authors explain that most misses come from the step that matches the LLM's brand string to a BKB alias, not from the LLM itself. `[S]` A small local model, or plain alias matching on the title and visible text, may therefore lose little. `[I]`
- The logo branch needs a screenshot and an object detector. That is heavy for an extension, and the brief does not need it for a text-only first cut. `[I]`

**What is released.**

- The repository [`imethanlee/KnowPhish`](https://github.com/imethanlee/KnowPhish) holds a README, a 3-page supplementary PDF, and a Dropbox link to the TR-OP dataset. `[S]`
- The README says: "Our phishing detector is currently deployed in a commercial setting. Due to security considerations from our sponsors, we are unable to release the code or knowledge base at this time." So neither the code nor the BKB is released. `[S]`
- The repository has no license file. The TR-OP download states no license. `[S]` Without a license, default copyright applies, so we may not redistribute the dataset. `[I]`
- The supplementary PDF lists the full Wikidata category lists, the build algorithm, and the LLM prompt template, including the hardened version. `[S]` That is enough to rebuild a similar BKB ourselves. `[I]`

**Reported results.**

- TR-OP is 5,000 benign pages from the Tranco top 50k and 5,000 OpenPhish phish from July to December 2023, covering 440 targets. `[S]`
- On TR-OP, KPD with KnowPhish scored 92.49% accuracy, 92.05% F1, 97.84% precision, and 86.90% recall. `[S]`
- In the ablation, KPD without the logo branch, so text-only brand extraction, scored 71.72% recall at 98.35% precision on TR-OP. KPD without the text branch scored 69.96% recall at 98.54% precision. `[S]`
- Removing the CRP classifier raised TR-OP recall to 91.20%. On SG-SCAN, which is unlabelled local traffic, removing it dropped precision from 97.42% to 85.11%. `[S]` The CRP gate matters most where benign pages outnumber phish. `[I]`
- SG-SCAN is 10k pages of unlabelled Singapore traffic. The authors checked only the pages each detector flagged. KPD with KnowPhish flagged 699 pages, of which 681 were confirmed, for 97.42% precision. Recall cannot be computed on SG-SCAN. `[S]`
- Error analysis on TR-OP covered 97 false positives. Of these, 45.36% came from matching the page to the wrong brand, and 43.30% came from legitimate domains missing from the BKB. `[S]`
- The 655 false negatives break down as follows. In 53.84%, no brand was found. In 30.2%, the CRP classifier said non-CRP. The rest target brands absent from Wikidata. `[S]`
- Adversarial tests used 200 phish. A prompt injected at the end of the HTML cut brand-extraction accuracy from 81.00% to 55.50%, and to 63.50% with a hardened prompt. Replacing all text with an image cut it to 5.00%, and to 60.00% with GPT-4V reading the screenshot. `[S]`

## PhishLLM (USENIX Security 2024)

Ruofan Liu, Yun Lin, Xiwen Teoh, Gongshen Liu, Zhiyong Huang, Jin Song Dong. "Less Defined Knowledge and More True Alarms: Reference-based Phishing Detection without a Pre-defined Reference List." 33rd USENIX Security Symposium, pages 523 to 540. [Paper page](https://www.usenix.org/conference/usenixsecurity24/presentation/liu-ruofan), [PDF](https://www.usenix.org/system/files/usenixsecurity24-liu-ruofan.pdf). I found no arXiv version. `[S]`

PhishLLM replaces the brand reference list with the LLM's own brand knowledge. It checks the LLM's answer with search engines. `[S]`

**What goes in and what comes out.**

- The input is a URL and a screenshot. `[S]` The repository README also lists the HTML as part of each test folder. `[S]`
- Brand recognition. The logo is cropped from the screenshot. PaddleOCRv3 reads its text and BLIP-2 writes a caption. An LLM gets both and answers with the brand's domain. `[S]`
- Domain validation. The answered domain must be alive. Its top Google Image results for "{domain}'s logo" must also match the page's logo. `[S]`
- Popularity validation. Search results are used to handle brands that own several domains. `[S]`
- CRP check. OCR reads all visible text on the screenshot, not the HTML, so HTML obfuscation does not hide text. An LLM with chain-of-thought examples answers whether the page is a credential-taking page. `[S]`
- CRP transition. If the page is not a CRP, a fine-tuned CLIP model ranks clickable elements by how likely each one is to be a login button. The system clicks the top element in a live browser and checks the new page again. `[S]`
- The output is phish or benign, plus the target brand's domain. `[S]`

**Model size and runtime.**

- The paper used `gpt-3.5-turbo-16k`, PaddleOCRv3, BLIP-2, and a fine-tuned CLIP image encoder. It gives no parameter counts and does not name the BLIP-2 or CLIP checkpoint that I could find. `[S]`
- A Llama-2-7B replacement "cannot match the performance of GPT-3.5". `[S]`
- On the 6K-phish and 6K-benign benchmark, the runtime column reads 3.2 for PhishLLM and 0.4 for PhishIntention. The table gives no unit, and I read it as seconds. `[S]`, unit `[I]`
- The median runtime in the small field study was 1.22 s. `[S]`
- The median cost was 6.14 USD per 1,000 sites. Brand recognition cost about 0.44 USD, popularity validation about 5 USD, and CRP prediction about 0.74 USD. `[S]`
- The current repository default is `gpt-4o-mini-2024-07-18`. Its README calls the system PhishVLM. `[S]`

**Can it run on-device?**

No, not as published. `[I]` Four parts break.

- Logo text, logo captions, and OCR page text go to OpenAI. `[S]` That leaks page content. `[I]`
- Domain validation and popularity validation query Google with the page's predicted brand and domain. `[S]` That leaks browsing history. `[I]`
- CRP transition clicks a button on the page. `[S]` Inside an extension, that click would land on the user's live page, which is not acceptable. `[I]`
- OCR, BLIP-2, and CLIP need a screenshot and several vision models. `[S]` Running them in an extension is a heavy lift that the paper does not attempt. `[I]`

The CRP prompt idea carries over without the hosted model. Visible text runs through keyword steps: first sensitive-field words, then login words. `[S]` A local version could use the same two steps on HTML visible text. `[I]`

**What is released.**

- Code is at [`code-philia/PhishLLM`](https://github.com/code-philia/PhishLLM). It includes prompts, the pipeline, a web-hosting domain blocklist, and a `setup.sh` that downloads vision weights. `[S]`
- The repository has no license file. GitHub reports no license. `[S]` So the code is visible, but reuse rights are not granted. `[I]`
- The README says it needs an OpenAI key and a Google Programmable Search key. `[S]`
- The README links datasets on the project website. I did not check those dataset files or their terms. `[S]`

**Reported results.**

- The main benchmark is 6,075 phishing kits deployed locally, taken from DynaPhish, plus 6,075 benign pages from Alexa ranks 5,000 to 15,000. PhishLLM scored precision 1.0000 and recall 0.7501. DynaPhish with PhishIntention scored 0.9984 and 0.6863. PhishIntention alone scored 0.9847 and 0.3393. `[S]`
- Brand recognition covered 65% of top Alexa sites, against 5% for a static 277-brand list. It covered 70% of lower-ranked sites. `[S]`
- Removing domain validation raised brand recall to 0.74 but dropped the LLM's brand precision to 0.78. `[S]`
- The large field study crawled 90,000 CertStream sites over 30 days. PhishLLM reported 1,340 verified phish at 0.95 precision. Phishpedia reported 178 and PhishIntention 107. On a sampled 3,000 sites, recall was 0.70 against 0.07 and 0.04. `[S]`
- The public feed study covered 2,773 phish from OpenPhish and Phishing.Database. Table 7 gives recall 0.87, with 2,434 detected. The text says 0.84. The paper contradicts itself here. `[S]`
- In the prompt-injection test, CRP recall fell by 0.01 with the instruction-data tags and by 0.89 without them. `[S]`

## PhishAgent (AAAI 2025)

Tri Cao, Chengyu Huang, Yuexin Li, Huilin Wang, Amy He, Nay Oo, Bryan Hooi. "PhishAgent: A Robust Multimodal Agent for Phishing Webpage Detection." Proceedings of the AAAI Conference on Artificial Intelligence 39(27), pages 27869 to 27877, 2025. [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/35003), [arXiv 2408.10738](https://arxiv.org/abs/2408.10738). The arXiv v3 PDF has no appendix. The appendix facts below come from the [arXiv v2 HTML](https://arxiv.org/html/2408.10738v2). `[S]`

PhishAgent comes from the same group as KnowPhish and uses the KnowPhish BKB as its offline knowledge base. `[S]`

**What goes in and what comes out.**

- The input is a screenshot, HTML, and URL. `[S]`
- Preprocessing. Phishpedia's logo extractor finds the top logo. The HTML is stripped of layout and tracking elements. The URL becomes a domain. `[S]`
- Offline retrieval. A CLIP text encoder embeds the HTML. A CLIP image encoder embeds the logo. Both are fine-tuned with a contrastive loss. The system retrieves the top k KnowPhish brands by cosine similarity. `[S]`
- Online retrieval. Google search runs twice, once for the page's domain and once for the extracted brand name, with k = 5 results each. `[S]`
- Agent core, step 1. A text LLM picks the brand from the HTML, the domain, and the retrieved candidates. If it cannot, a multimodal LLM reads the screenshot. `[S]`
- Agent core, step 2. The page is benign if its domain appears in the online or offline results. It is phishing if the brand is known but the domain is not. A recheck step re-reads the screenshot when the text brand is not found anywhere. `[S]`
- The output is a verdict and the target brand. `[S]`

**Model size and runtime.**

- The text LLM is GPT-3.5-turbo-instruct. The multimodal LLM is ChatGPT-4o. Both are hosted. `[S]`
- The retriever needs 1.6 GB of GPU memory. The paper does not name the CLIP variant. `[S]`
- The retriever was trained on 2,500 OpenPhish pages, which gave 10,598 training pairs. `[S]`
- Average runtime is 2.25 s on TR-OP, 2.54 s on SG-SCAN-1k, and 2.43 s on TR-AP. `[S]`
- The paper says PhishAgent relies "on external APIs for LLMs/MLLMs and online knowledge, minimizing local computation". `[S]`
- The paper reports no dollar cost. `[S]`

**Can it run on-device?**

No, not as published. `[I]`

- The online module sends the page's domain to Google for every page. `[S]` That is a browsing-history leak by design. `[I]`
- Both LLM calls send HTML and screenshots to OpenAI. `[S]`
- In the ablation, removing the online module drops accuracy from 96.10% to 81.58%. `[S]` So most of its edge depends on the part that leaks. `[I]`
- The offline half, which is the BKB plus the retriever, could run locally in principle. A CLIP model that needs 1.6 GB of GPU memory is too heavy for an extension running on every page. `[I]`

**What is released.**

- I found no code, weights, or retriever release for PhishAgent. The KnowPhish README lists PhishAgent under updates but links only the paper. `[S]`
- The arXiv HTML carries a CC BY 4.0 license. That covers the paper text, not any code. `[S]`

**Reported results.**

| Dataset | Accuracy | F1 | Precision | Recall | Time |
| --- | --- | --- | --- | --- | --- |
| TR-OP (2,000 phish, 2,000 benign) | 96.10 | 96.13 | 95.24 | 97.05 | 2.25 s |
| SG-SCAN-1k (500, 500) | 94.30 | 94.12 | 95.30 | 93.20 | 2.54 s |
| TR-AP (3,000, 3,000) | 94.87 | 94.86 | 95.02 | 94.70 | 2.43 s |

All values above are `[S]`, from Table 1.

- The prose for SG-SCAN-1k gives different numbers from Table 1: accuracy 94.12, F1 95.30, precision 93.20, and recall 97.30. The values look shifted by one column. I quote Table 1. `[S]`
- PhishAgent's TR-OP has 4,000 samples, while KnowPhish's TR-OP has 10,000. `[S]` The two papers' TR-OP numbers are therefore not from the same test set. `[I]`
- On unlabelled SG-SCAN, PhishAgent flagged 4,139 pages, of which 3,936 were confirmed, for 95.10% precision. KPD flagged 699 at 97.42%. `[S]`
- In the same table, PhishAgent's TR-OP precision is 95.24%, lower than the 98.95% of KPD with KnowPhish. `[S]` At a low base rate, that gap in false positives matters more than the recall gain. `[I]`

## SpecularNet (arXiv, March 2026)

Tailai Song, Pedro Casas, Michela Meo. "Phishing the Phishers with SpecularNet: Hierarchical Graph Autoencoding for Reference-Free Web Phishing Detection." arXiv 2603.01874, posted 2 March 2026. [arXiv](https://arxiv.org/abs/2603.01874). I found no peer-reviewed venue. `[S]`

SpecularNet is a small graph neural network over the DOM tree. It makes no external calls. `[S]`

**What goes in and what comes out.**

- The input is the domain name and the raw HTML. The model keeps only tag names and attribute names. It drops attribute values and all text. `[S]`
- Each tag becomes a parent node with its attributes as child nodes. Tags and attributes are embedded with Word2Vec. The domain is embedded character by character with a one-layer LSTM and attached to the root. `[S]`
- Three GCN layers refine the nodes, and top-k pooling keeps 20% of them plus the root. `[S]`
- An encoder passes messages from children to parents up to the root. A mirrored decoder passes them back down. `[S]`
- The model is trained so that benign trees reconstruct well and phishing trees reconstruct badly. Two probabilities come from the reconstruction error. One is a calibrated threshold and the other is a small MLP. They are averaged. `[S]`
- The output is one phishing probability per page. It names no brand. `[S]`
- The threat model assumes no screenshots, no network context, and no reputation data at inference. `[S]`

**Model size and runtime.**

- The feature dimension is 32, the GCN hidden size is 64, and the LSTM hidden size is 32. `[S]`
- The released checkpoints are 303 KB with the domain branch and 183 KB without it. `[S]` That puts the model in the tens of thousands of parameters. `[I]`
- End-to-end inference, including DOM parsing, takes about 20 ms per page on an Intel Xeon Gold 6140. `[S]`
- A median page has about 1,000 nodes. At the 90th percentile, about 5,000 nodes, latency stays under 0.1 s. `[S]`
- The authors report CPU inference as faster than GPU inference because the level-by-level message passing is sequential. `[S]`

**Can it run on-device?**

Yes in principle. Nothing leaves the machine. `[S]` Two things need work. `[I]`

- The model is written with PyTorch Geometric and `torch_scatter`, with custom level-wise message passing. `[S]` Porting it to the browser means rewriting it in JavaScript or WebAssembly, or exporting it to ONNX. The custom message passing makes export nontrivial. `[I]`
- The 20 ms figure comes from a server CPU and Python. Latency in a content script on a laptop is unmeasured. It also misses our stage 1 budget of 10 ms, which is acceptable only because stage 2 runs on a fraction of pages. `[I]`

**What is released.**

- Code is at [`stlssg/SpecularNet`](https://github.com/stlssg/SpecularNet) under the MIT license. The owner's GitHub profile names Tailai Song. `[S]`
- The repository includes both pretrained checkpoints, the two Word2Vec models, the tag and attribute vocabularies, and training and test scripts. `[S]`
- The authors' 2026 open-world data is on Hugging Face as [`stlssg/Additional_Dataset_SpecularNet`](https://huggingface.co/datasets/stlssg/Additional_Dataset_SpecularNet) under CC BY 4.0. `[S]`

**Reported results.**

- Training used the 2021 Phishpedia dataset of 29,951 benign Alexa pages and 29,496 OpenPhish phish. Evaluation used two later datasets. `[S]`
- On the KnowPhish dataset from 2023, SpecularNet scored 93.92% accuracy, 93.92% F1, 94.02% precision, and 93.91% recall. `[S]` The paper describes this set's phish as coming from PhishTank. The KnowPhish paper says OpenPhish. `[S]`
- On the PhishLLM dataset from 2023 to 2024, it was retrained without the domain branch, because domains are partly missing. It scored 86.06% accuracy and 86.05% F1. `[S]`
- Generic DOM models trained the same way scored lower on the KnowPhish dataset. HTML-GNN scored 84.69% F1, and GNN+ scored 88.42%. `[S]`
- The reference-based rows in its tables are quoted from the original papers "with minor adjustments", not rerun. `[S]` Some quoted values differ from the source papers. Its PhishAgent row gives 95.36% accuracy, while PhishAgent's own TR-OP table gives 96.10%. `[I]` from comparing the two tables.
- Against field-study phish found by DynaPhish and PhishLLM, it detects 1,350 of 1,388 (97.26%) and 981 of 1,029 (95.34%). `[S]` These sets contain only phish, so they measure recall, not false positives. `[I]`
- On a new 2026 set of 3,000 Cloudflare-ranked benign sites and 3,000 Phishing.Database phish, it scored 81.25% accuracy and 81.22% F1. `[S]`
- Under SpacePhish HTML attacks, accuracy on the δphish set fell from 90.82% to 83.67% for the simple attack and to 73.47% for the advanced attack. `[S]`

## PHISHGRAPH (NOMS 2026)

Lucas Torrealba Aravena, Pedro Casas, Tailai Song, Javier Bustos-Jiménez, Ivana Bachmann. "PHISHGRAPH – When HTML Graph Simplicity Outsmarts Deep and Reference-Based Phishing Detectors." IEEE NOMS 2026, DOI 10.1109/NOMS69089.2026.11668365. `[S]` Two of the authors, Casas and Song, also wrote SpecularNet. `[S]`

PHISHGRAPH computes hand-built statistics from a page's HTML and classifies them with shallow models. It uses no graph neural network, no screenshot, and no external call. `[S]`

**What goes in and what comes out.**

- The input is the HTML and the page URL. The output is one phishing decision per page. It names no brand. `[S]`
- DOM graph features. The DOM is a tree of elements. The features are node, leaf, depth, and out-degree statistics, four entropies (over nodes per level, out-degrees, leaf depths, and tags), and the presence and count of elements such as `<link>`, `<meta>`, `<script>`, `<iframe>`, and `<form>`. `[S]`
- Link graph features. Every `<a>` link is put in one of six classes: same page, same server, same domain, JavaScript, a domain in a top-100,000 list, or another domain. The page is the centre of a star graph whose edge weights count the links per class. The features are statistics and entropies of those weights. `[S]`
- Hyperlink statistical features. These are the share of links per class, including non-navigable and malformed links. `[S]`
- The paper counts 56 features, and Boruta selection keeps 40. `[S]` The released `phishgraph.py` computes 150 by our reading, because it repeats 19 DOM statistics over the full tree, the head, the body, and two compressed variants. `[S]`

**Reported results.**

- Five-fold cross-validation on the 2021 Phishpedia dataset (29,951 benign Alexa pages and 29,496 OpenPhish phish) gives 99.08% accuracy for Random Forest, 99.06% for XGBoost, and 98.40% for CatBoost on all features. `[S]`
- Logistic regression on the same features reaches 92.23% accuracy. `[S]` The features need a nonlinear model. `[I]`
- Trained on that dataset and tested on the KnowPhish dataset of 5,000 benign and 5,000 phish pages, CatBoost reaches 94.29% accuracy, 95.33% precision, and 93.14% recall. `[S]` Those numbers imply about 228 false positives in 5,000 benign pages, a 4.6% FPR. `[I]`
- In the same table, graph networks trained the same way reach 84% to 88% accuracy. `[S]` SpecularNet is not in the table. `[S]`
- SHAP ranks the share of links to the same domain and to the same server first, then the spread of link-class weights, then the entropy of links to top domains. `[S]`
- The paper reports about 0.1 s per page end to end. `[S]`
- The authors name three limits: pages that clone a legitimate site's HTML, attackers who know the features, and drift over time. `[S]`

**What is released.**

- Code is at [`niclabs/PHISHGRAPH-NOMS2026`](https://github.com/niclabs/PHISHGRAPH-NOMS2026) under the MIT license. `[S]`
- The repository holds the feature code, a pickled CatBoost model, and a top-100,000 domain list. It holds no dataset. `[S]`
- The code parses with BeautifulSoup and `html5lib` and builds the graphs with `networkx`. `[S]`

**Can it run on-device?**

Yes. The features are counts over the DOM and over link targets, a tree model evaluates in plain JavaScript, and the domain list is a local file. `[I]`

**What we took from it.**

The paper's own comparison says that simple structure features with a nonlinear model beat a graph network, which matches what we measured for SpecularNet. `[I]` U3 in [PLAN.md](PLAN.md) records which PHISHGRAPH ideas helped on PhreshPhish and which did not.

## PhishTrace (APWG eCrime 2026)

Ridwan Arefin Islam, Mohammad Mannan. "PhishTrace: Characterizing Phishing Websites from Dynamic Features." APWG eCrime 2026. [PDF on the author's page](https://users.encs.concordia.ca/home/m/mmannan/publications/PhishTrace-eCrime2026.pdf), 8 pages. Everything below comes from that PDF unless labelled `[I]`.

**What goes in and what comes out.** `[S]`

- The input is a URL. A NodeJS and Puppeteer driver loads it in a fresh headful Chrome 138 instance.
- Pre-load modules wrap 24 native browser APIs before page scripts run: device sensors, `eval` and `new Function`, `setTimeout`, cookies and storage. Each wrapper increments a counter and then calls the original function. The authors chose function wrapping over the Chrome DevTools Protocol because CDP cannot hook every API.
- Post-load modules inspect the DOM and attach listeners. They cover invisible content and DOM manipulation, insecure storage and WebAPI leaks, data exfiltration (autofill, storage reads, extension messaging, service workers), device fingerprinting (canvas, user agent), pointer, scroll, and keystroke tracking, and cryptojacking.
- A post-termination module reads the HAR file for network features. HAR files average 15.72 MB per site.
- 104 dynamic features plus 24 static features (URL tokens and WHOIS domain age) form a 128-value vector. XGBoost classifies it, with a 0.95 confidence threshold.

**Runtime cost.** `[S]`

- The observation window is 15 minutes. `libfaketime` speeds up the browser clock 5x to 40x, so one URL takes 46.25 s of wall-clock time.
- The driver scrolls the page every minute and types into the first text box. A Cloudflare Privacy Pass extension passes most CAPTCHAs, and the authors solved under 300 by hand.
- The experiments ran on 50 lab machines.

**Data and results.** `[S]`

- Benign URLs come from the Majestic Million list (15 May 2025). The largest set, dataset 7, samples them at random across ranks. Phish URLs come from the APWG eCrime eXchange feed. Training used 1 April to 30 May 2025. Test sets are 1, 8, and 20 weeks later.
- Dataset 7 holds 200k benign and 20k phish, split 80:10:10.
- On dataset 7, PhishTrace scores TPR 98.45% at FPR 0.008% one week after training, and TPR 95.45% at FPR 0.014% after 20 weeks (Table X).
- The authors reimplemented PhishLLM on the same data. It reached FPR 0.006% to 0.030% at TPR 77.6% to 74.5%. KnowPhish reached FPR 2.8% to 4.6%.
- A shorter window costs a lot (Table VI, train and test both shortened). At 1 minute, TPR is 82.56% at FPR 6.40%. At 8 minutes, FPR is 1.98%. At 12 minutes, FPR is 0.011%.
- Stated limits: a page without JavaScript produces no dynamic features. A server that withholds the payload by its own clock defeats the time acceleration. The keystroke probe assumes the first text box is the user-id field.

**Can it run on-device?** `[I]`

- The instrumentation carries over. A main-world content script injected at `document_start` can wrap the same APIs, and `MutationObserver` can watch the DOM. The HAR module maps to `webRequest` metadata.
- The crawler workarounds do not carry over, and an extension does not need them. The user is the human, so interaction-gated cloaking reveals itself to the extension. Timebombs fire while the user is on the page, which is when they matter.
- The 15-minute window is the problem. A user decides within seconds. Table VI says the dynamic signal alone has 6.4% FPR at 1 minute. So the extension must score on events, such as a password field appearing or a form being submitted, not wait for a fixed window.
- Benign pages in PhishTrace are Majestic URLs, mostly homepages. PhreshPhish benign pages are deep pages. Their FPR numbers are not comparable to ours.

**What is released.** The PDF names no code, data, or model release. `[S]`

## Mapping to our pipeline

The table maps each method to the stage it informs, and says what PhreshPhish can measure. PhreshPhish holds a URL, one HTML snapshot, and a `target` brand. It has no screenshots and no post-load events.

| Method | Our stage | Evaluable on PhreshPhish | Needs another data source |
| --- | --- | --- | --- |
| KnowPhish BKB, text brand path | Stage 2 brand-domain check | Yes. Brand from title and visible text, alias lookup, and a registered-domain check. `target` scores brand extraction on phish rows. The benign brand pages measure false alarms on real brand domains. `[I]` | A rebuilt BKB, since none is released. `[S]` |
| KnowPhish CRP classifier | Gate inside the brand-domain check | Partly. The decision can be scored end to end. PhreshPhish has no CRP labels to train or score the gate on its own. `[I]` | CRP labels, or a proxy from `StaticView` such as password-input counts. `[I]` |
| KnowPhish logo path | Brand-domain check | No. `[I]` | Screenshots, such as the TR-OP download, whose license is unstated. `[S]` |
| PhishLLM brand recognition | Brand-domain check | No. It reads the logo crop. `[S]` | Screenshots, and hosted LLM and search access. `[S]` |
| PhishLLM CRP prompt | Gate | Only as an adaptation that reads HTML visible text instead of OCR text. That differs from the paper's method. `[I]` | Screenshots for the original method. `[S]` |
| PhishLLM CRP transition | Live monitoring | No. It clicks on a live page. `[S]` | A live crawl. |
| PhishAgent text brand extractor and offline retriever | Brand-domain check | Partly. The text path runs on HTML. The image extractor and the recheck need screenshots. `[S]` | The KnowPhish BKB, a trained retriever (neither released), screenshots, and search access. `[S]` |
| SpecularNet | Stage 2 DOM graph | Yes, fully. It needs only the domain and HTML. Released weights allow a zero-shot run. Retraining on our train split is the fairer test. `[I]` | None. |
| PHISHGRAPH | Stage 1 structure features | Yes, fully. It needs only the URL and HTML. `[I]` | A top-domain list for two of the link classes. `[S]` |
| PhishTrace | Stage 2 live monitoring | No. `[S]` for the paper's method, `[I]` for PhreshPhish. | Pages loaded live, from a fresh feed, with DOM-mutation and API-call logging over time. Benign pages are needed too, because forced execution causes false positives on legitimate sites. `[S]` |

Two caveats apply to the brand-domain check on PhreshPhish. `[I]`

- `target` exists only for phish rows. Brand-extraction accuracy can be scored on phish only. On benign rows, we can only count false alarms.
- The `unseen-brand` slice in DESIGN.md is defined by the train split. A BKB built from Wikidata does not depend on the train split, so this slice is where a knowledge-based check should beat a learned stage 1. That is a hypothesis to test, not a result.

## Recommendation: build the text-only brand-domain check first

Build a local, text-only brand-domain check first. It follows KnowPhish's text path, with the hosted LLM replaced by deterministic alias matching. `[I]` The parts are listed below.

1. Rebuild a brand table of names, aliases, and legitimate registered domains from Wikidata. Use the category lists and algorithm in the KnowPhish supplementary PDF. Skip logos.
2. Extract the claimed brand from the title, the visible text, image `alt` text, and form-action domains, by alias match.
3. Gate on credential intent with the `StaticView` counts we already compute.
4. Flag only when a brand is claimed, the page asks for credentials, and the registered domain is not one of the brand's domains.

The reasons follow.

- It answers the research question where stage 1 is weakest. A learned linear model knows only the brands in its training data. A brand table does not depend on the train split, so the `unseen-brand` slice tests it directly. `[I]`
- It can be measured now. PhreshPhish provides the inputs, `target` provides brand ground truth for phish, and the brand-site benign pages provide the hardest false-alarm cases. `[S]` for the data, `[I]` for the fit.
- It runs fully on-device. No page content leaves the machine. Nothing in the published versions of PhishLLM, PhishAgent, or KPD's summary step meets that bar. `[I]`
- It targets false positives, which dominate at the 0.05% to 1% base rates. `[I]` The design flags only on a brand-and-domain contradiction. KnowPhish's CRP-gated text-only variant held 98.35% precision on TR-OP. `[S]` That number is at a 50% base rate and used GPT-3.5, so it is an upper bound to verify, not a prediction. `[I]`
- The likely failure mode is already documented. Missing domain variants caused 43.30% of KnowPhish's false positives, and missed brands caused 53.84% of its false negatives. `[S]` Measure those two error types first, before adding a local LLM. `[I]`

SpecularNet comes second. Its code and weights are MIT-licensed, and it needs only the domain and HTML, so it is cheap to evaluate on PhreshPhish. Run it as an offline comparison point. It is also another static URL-and-HTML classifier, so it overlaps with stage 1 more than it adds a new signal. `[I]` It is worth porting to the browser only if it shows clear gains over stage 1 at low base rates on our benchmarks. `[I]` It did not. U3 in [PLAN.md](PLAN.md) records the result and what replaced it.

Live monitoring after PhishTrace is the stage most specific to the event-driven design. It needs a crawler and a fresh feed before it can be measured, so it should follow the brand check. `[I]`

## Papers I could not fully access

- PhishAgent. The full paper was available. I found no code or model release.
- KnowPhish. The full paper and supplementary PDF were available. The code and BKB are not released.

## Sources

- KnowPhish paper: <https://www.usenix.org/system/files/usenixsecurity24-li-yuexin.pdf>
- KnowPhish repository and supplementary PDF: <https://github.com/imethanlee/KnowPhish>
- PhishLLM paper: <https://www.usenix.org/system/files/usenixsecurity24-liu-ruofan.pdf>
- PhishLLM repository (PhishVLM): <https://github.com/code-philia/PhishLLM>
- PhishAgent, AAAI: <https://ojs.aaai.org/index.php/AAAI/article/view/35003>
- PhishAgent, arXiv v2 HTML with appendix: <https://arxiv.org/html/2408.10738v2>
- PhishAgent, arXiv v3 PDF: <https://arxiv.org/pdf/2408.10738>
- SpecularNet paper: <https://arxiv.org/pdf/2603.01874>
- SpecularNet repository: <https://github.com/stlssg/SpecularNet>
- SpecularNet 2026 dataset: <https://huggingface.co/datasets/stlssg/Additional_Dataset_SpecularNet>
- PHISHGRAPH paper: <https://doi.org/10.1109/NOMS69089.2026.11668365>
- PHISHGRAPH repository: <https://github.com/niclabs/PHISHGRAPH-NOMS2026>
- eCrime 2026 accepted papers, with the PhishTrace abstract: <https://apwg.org/ecrime-2026-lisboa-accepted-peer-reviewed-submissions>
- eCrime 2026 event page: <https://antiphishing.org/events/ecrime2026>
- Unrelated project with the same name, ICCS 2026: <https://github.com/shangshang0/phishtrace>
- PhreshPhish paper: <https://arxiv.org/pdf/2507.10854>
- PhreshPhish dataset card: <https://huggingface.co/datasets/phreshphish/phreshphish>
- PhreshPhish code: <https://github.com/phreshphish/phreshphish>
