---
title: Public Datasets & the Kaggle API
order: 5
summary: Find and download datasets from Kaggle, UCI, OpenML, Hugging Face and government portals - with the Kaggle CLI, licences, and reproducible download scripts.
level: beginner
minutes: 30
why: Public datasets let you learn, benchmark and prototype without collecting data yourself. All five projects in this course download their data with the same reproducible script pattern.
background: The UCI Machine Learning Repository (1987) was the first big public collection. Kaggle (2010) added competitions and a huge community; OpenML and Hugging Face Datasets made datasets programmatically accessible.
use_cases:
  - Learning and practising on well-known benchmarks (Titanic, MNIST, California housing)
  - Competitions and portfolio projects
  - Pre-training or augmenting data for real projects
where_used:
  - 01-house-prices
  - 02-titanic-survival
  - 03-customer-segmentation
  - 04-spam-detector
  - 05-digit-recognizer
code:
  - mlscratch/download.py:fetch
  - mlscratch/download.py:kaggle_download
demo: demo.py
workflow: |
  flowchart LR
    A[Search Kaggle / UCI / OpenML] --> B[Read the data card: columns, licence, collection]
    B --> C[Kaggle token in ~/.kaggle/kaggle.json]
    C --> D[download_data.py: Kaggle → source → mirror]
    D --> E[Cache in data/raw, never edit]
    E --> F[Record source, version, date]
---

A public dataset lets you train and compare models today, without months of collection and labelling. It also arrives with decisions you did not make: who was sampled, how labels were assigned, which rows were dropped and under what licence you may use the result. A project that downloads a file by hand and starts modelling has two problems it cannot see: nobody else can obtain the same bytes, and nobody has checked what the columns mean. This lesson covers where to look, how to script the download so it is repeatable, and what to read before you fit anything.

## Where to find data

The hubs differ in what they guarantee, not only in what they host. **Kaggle** has the widest variety and a discussion forum per dataset, but anyone can upload, so quality and licensing vary from file to file. The **UCI Machine Learning Repository** is a curated collection of classic tabular benchmarks with a documentation page for each. **OpenML** stores datasets together with standard task definitions (target column, evaluation splits), which makes results comparable across papers, and scikit-learn can load from it with `fetch_openml`. **Hugging Face Datasets** concentrates on text, audio and images and serves them through its `datasets` library.

Government portals are the main source of real administrative data, which is messier and more valuable than benchmark data. For a first project, prefer a source that gives you a stable identifier and a version: a name plus version on OpenML, a dataset slug on Kaggle, a fixed URL on UCI. A file found through a search engine with no stated origin has no provenance, and you cannot cite it, re-download it or check its licence.

| Hub | Strengths | Access |
|-----|-----------|--------|
| **Kaggle Datasets & Competitions** | huge variety, notebooks, discussions | Kaggle CLI / API (free account + token) |
| **UCI ML Repository** | classic, well-documented benchmarks | direct download |
| **OpenML** | standardised tasks + metadata | `openml` package / REST API |
| **Hugging Face Datasets** | text, audio, images | `datasets` library |
| **Government open data** (data.gov, data.gov.in, data.europa.eu) | real-world public sector data | CSV / APIs |
| **Google Dataset Search** | search engine over all of the above | web |

## Setting up the Kaggle API

Clicking "Download" in a browser is not reproducible: the next person has to find the same page and the same file, and a script cannot do it at all. Kaggle provides a command-line client that authenticates with a token, so a download becomes one line that can live in the repository.

The token is a credential, with the same rules as an API key: it never goes into the repository, a notebook or a screenshot. On your own machine it lives in a file in your home directory, readable only by you. On a server or in CI there is no home directory to rely on, so you set the environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY` instead. The setup is done once per machine:

1. Create a free account at kaggle.com, then go to **Settings → API → Create New Token**. This downloads `kaggle.json`, which holds your username and a secret key.
2. Put it at `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`) and on Linux/macOS run `chmod 600 ~/.kaggle/kaggle.json`, so that other users of the machine cannot read it.
3. Run `pip install kaggle`, then:

```bash
kaggle datasets download -d uciml/sms-spam-collection-dataset -p data/raw --unzip
kaggle competitions download -c titanic -p data/raw        # accept the competition rules on the website first
```

Competition data has one extra step that no script can perform: you must accept the competition's rules on the website, and until you do the download is refused. Those rules are also the licence, and they often restrict the data to use inside the competition.

## Read the data card before modelling

A **data card** is the documentation that travels with a dataset: where it came from, what each column means and what you are allowed to do with it. Four items decide whether the dataset is usable for your purpose. The **licence** comes first: CC0 places no conditions, CC BY requires attribution, a non-commercial licence such as CC BY-NC rules out product use, and a dataset with no licence stated grants you nothing by default. Then how the data was **collected and labelled**, because the sampling is the population your model will be good at; a model trained on one hospital's patients or one country's customers inherits that boundary.

Third, the **column meanings, units and missing-value codes**: a `-1` or `999` that means "unknown" will be treated as a number unless you read that it is not one. Fourth, the **time span**, since behaviour data from several years ago may no longer describe the present. Reading the card can end a project before it starts, and that is the cheap outcome. scikit-learn removed its Boston housing loader in version 1.2 after it was pointed out that one of the dataset's columns was engineered on the assumption that racial self-segregation affects house prices; calling `load_boston` now raises an error that explains this and names the California and Ames housing datasets as replacements. The dataset had been a standard teaching example for decades.

## Reproducible downloads

Every project in this course ships a `download_data.py` built on `mlscratch.download.fetch`. The function takes a file name, a list of sources and a destination directory, and makes sure the file exists there:

```python
fetch("titanic.csv", sources=[
    {"kaggle": "c/titanic", "file": "train.csv"},                     # your Kaggle token, if configured
    {"url": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"},   # public mirror
], dest_dir="data/raw")
```

It does four things in order. If the file is already in the destination, it returns the path without touching the network, so reruns are free. Otherwise it tries each source in turn: a Kaggle source runs the CLI when a token and the client are present and is skipped when they are not; a URL source is fetched with up to 3 attempts and waits of 1, 2 and 4 seconds, and may point at a zip archive with a `member` to extract. The first source that succeeds wins. Finally, if you passed `sha256=`, it hashes the file and deletes it with an error on a mismatch.

The fallback chain is what lets the same script work for a learner with a Kaggle account, a learner without one and a CI machine. Its cost is that different sources can serve different bytes under the same name, which the worked example below makes concrete. Raw files go to `data/raw/`, which is git-ignored, and are never edited by hand: all cleaning happens in code, so that deleting the directory and rerunning the script restores the project.

## Worked example: one dataset, three sources

The demo fetches the Iris dataset from three sources in order: Kaggle's `uciml/iris`, the UCI repository, and a mirror in the seaborn data repository. On a machine without a Kaggle token it prints that the first source was skipped, downloads from UCI, and reports a 4.4 KB file with 150 rows, 5 columns, no missing values and 50 rows per species.

The three sources hold the same flowers in three different schemas. The Kaggle file has a header, an extra `Id` column and names such as `SepalLengthCm`. The UCI file has no header row at all, and its labels read `Iris-setosa`. The seaborn file has a header and labels that read `setosa`. Code that loads "iris.csv" with `pd.read_csv(path)` therefore behaves three ways: on the UCI file, pandas takes the first flower as column names and silently returns 149 rows. The demo detects the headerless case and assigns names, then normalises all column names to one form.

The values differ as well. The UCI documentation notes that its classic file departs from Fisher's 1936 paper in two rows, the 35th and 38th, which both read `4.9,3.1,1.5,0.1` in the downloaded file; UCI hosts a corrected version under a different file name. Two people who each "used Iris" can thus have different numbers. A checksum settles it: compute the SHA-256 of the file you validated, pass it to `fetch`, and any source that serves different bytes fails loudly instead of producing a slightly different model.

## What engineers get wrong first

The first mistake is treating a famous dataset as a clean one. Benchmarks are widely used because they are convenient, and convenience says nothing about label quality, duplicates or leakage between the published train and test splits. Profile a public dataset exactly as you would a private one.

The second is editing a raw file by hand, deleting a bad row in a spreadsheet for example. The change is invisible in the code, the next download undoes it, and the results cannot be reproduced. The third is assuming that public means free to use. Availability is not a licence, and the terms that apply are the ones stated on the dataset's page at the time you downloaded it, so record the source, the licence and the date next to the data. A fourth is relying on the cache: `fetch` returns an existing file by name without re-checking its checksum, so a truncated download left in `data/raw` is used as is until someone deletes it.

## In production

Benchmark labels are wrong more often than their reputation suggests. Northcutt, Athalye and Mueller ("Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", NeurIPS 2021 Datasets and Benchmarks track) used confident learning to flag suspect labels in the test sets of 10 widely used datasets and had the flagged examples re-checked by human reviewers. They estimate an average error rate of at least 3.3% across the ten, and at least 6% for the ImageNet validation set. They also show that rankings are sensitive to these errors: evaluated on corrected labels, lower-capacity models can overtake larger ones once the share of originally mislabelled examples is somewhat higher. A difference of half a point between two models on such a benchmark can be inside the label noise. Before you trust a comparison on a public test set, sample 100 rows, check the labels yourself, and report the error rate next to the score.

## Exercises

1. Configure your Kaggle token and run any project's `download_data.py`. Which source did it use, and how do you know?
2. Pick a dataset on Kaggle and write its data card in your own words: source, licence, rows, columns, target and caveats.
3. Add a SHA-256 checksum to a `fetch` call so that a changed file is detected. Then corrupt the cached file by one byte and rerun: does `fetch` notice? Read the code to explain why.
