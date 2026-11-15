# Machine Learning 1 → 100

[![CI](https://github.com/KushalranaAI/machine-learning-1-to-100/actions/workflows/ci.yml/badge.svg)](https://github.com/KushalranaAI/machine-learning-1-to-100/actions/workflows/ci.yml)

*Built by [Kushal Rana](https://kushalranaai.github.io/) · [Portfolio](https://kushalranaai.github.io/) · [LinkedIn](https://www.linkedin.com/in/kushal-rana) · [YouTube](https://www.youtube.com/@naaku-o2x) · [X](https://x.com/KushalranaAI) · [Medium](https://kushalrana448.medium.com/)*

**All of classical machine learning in one repository: from collecting raw data to gradient boosting, neural
networks and reinforcement learning. Every algorithm is derived mathematically and implemented from scratch.
It ships with an interactive local web app and 5 end-to-end projects on real datasets.**

ML 1 → 100 is part of **[Learn in Public](https://kushalranaai.github.io/learn-in-public/)**, a family of free roadmaps
by the same author, from your first program to production AI. Take it after the programming foundations; LLM 1 → 100
and RAG in 30 Days come next.

- **58 lessons in 13 parts.** Each lesson has the background, why you need it, use cases, the maths, a workflow
  diagram, the from-scratch code, pros and cons, and a runnable demo.
- **`mlscratch/`** is a NumPy-only ML library you can read line by line: about 3,500 lines and 60+ algorithms, all
  tested against scikit-learn.
- **`cpp/`** holds the core algorithms again as header-only C++17, with CMake and tests.
- **A local web app** with 16 interactive visualisers, rendered maths, diagrams, an algorithm chooser, progress
  tracking and **Run** buttons that execute the real Python code and show its plots.
- **5 projects** from beginner to advanced, on data from Kaggle, UCI and the original sources.

```
data collection → wrangling → EDA → feature engineering → feature selection/extraction → evaluation
      → regression → classification → ensembles → unsupervised → neural networks → reinforcement learning → projects
```

---

## Start: one command

```bash
git clone https://github.com/KushalranaAI/machine-learning-1-to-100.git
cd machine-learning-1-to-100
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
python start.py
```

`start.py` checks Python (3.10+) and Node.js (20.9+). It installs the Python and npm packages if they're missing,
starts the live-reloading app at **http://127.0.0.1:3000** and opens your browser. Edit a lesson, a project, the
Python or C++ code, or the web app, and the open page updates by itself; no restart needed.

| Option | What it does |
|---|---|
| `python start.py --prod` | build once and run the faster production server (no live reload) |
| `python start.py --port 4000 --no-browser` | different port, no browser tab |
| `python start.py --skip-install` / `--reinstall` | skip or force the dependency step |

The app only listens on `127.0.0.1`, because its Run buttons execute the course scripts on your machine.

**Just want to read and play?** A read-only copy is published at
**https://kushalranaai.github.io/machine-learning-1-to-100/** (rebuilt automatically from `main`). It has the lessons,
interactive visuals, diagrams, progress tracking, notes and the AI tutor (Claude, OpenAI, Gemini, or a local Ollama
model). It can't run the Python scripts or offer Azure OpenAI; for those, run the app locally as above.

### Using the app

- **One family, one design.** The app shares its look with System Learn, LLM 1 → 100, RAG in 30 Days and AI Engineer
  Path: dark by default with a light toggle (top bar), one emerald accent, Inter and JetBrains Mono. The top bar has the
  main sections, search, progress, the theme toggle and the AI tutor; the course outline sits beside lessons and
  projects. **Roadmaps** in the top bar lists every Learn in Public roadmap, marks this one and the one to take next,
  and shows your progress in each. The shared files live in `web/app/design/` (`tokens.css`, `base.css`, `roadmaps.js`);
  don't edit them here: change them in the Learn in Public hub and copy them across.
- **Guided lessons.** Each lesson is a short journey: Overview → Learn → Workflow → Interact → Code → Run → Practice → Notes.
  Mark lessons complete, keep notes, and pick up where you left off from the dashboard. **My progress** shows your streak,
  activity and milestones, and can export or import a backup.
- **Search anything** with `Ctrl K` (`Cmd K` on macOS): lessons, algorithms, projects.
- **AI tutor (optional, bring your own).** Press `Ctrl /` or **Ask AI**. Highlight any text, press **Explain** on a code block,
  or use **Ask about this** on a visual, an algorithm or a project step. The tutor sees the page and step you are on, and can
  write a self-check quiz from the lesson.
  - **Local and private:** [Ollama](https://ollama.com) (`ollama pull llama3.2`), LM Studio, llama.cpp or any OpenAI-compatible server.
  - **Cloud:** Claude, OpenAI or Gemini with your own API key.
  - **Azure OpenAI** (your endpoint, deployment name and API key) is offered only when the app runs on `localhost` / `127.0.0.1`,
    and is hidden on any other address, for example a hosted copy of the app.
  - **Your keys stay yours, and you enter them once.** Keys, endpoints and regions are saved in your browser as an
    AES-256-GCM encrypted envelope (never readable text), so they survive restarts and a copy of the stored data is useless.
    Pick how it is protected in AI settings: **this device** (a browser-held key that can't be exported; nothing to type) or
    **a passphrase** (8+ characters, asked once per browser session; PBKDF2, 600,000 rounds). "This session only" forgets
    them when the tab closes, and "Forget all keys" deletes them and the encryption key. Saved keys follow the address you open
    the app at (`localhost:3000` vs `localhost:4000` are separate), and encryption needs `https://` or `localhost`.
  - **Or keep keys out of the browser entirely:** copy [`.env.example`](.env.example) to `.env` in the repository root and fill in
    `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and/or the three `AZURE_OPENAI_*` values (no restart needed). The local server then
    attaches the key to requests; the browser never sees it and nothing is stored. Only on the local app, not the hosted copy.
    Never prefix these names with `NEXT_PUBLIC_`; that would publish them.
  - **Resize the tutor:** drag its left edge (or focus it and use the arrow keys), or press the expand button for a wide
    reading size. Wide tables scroll sideways.
  - For LM Studio, enable CORS in its server settings. Ollama works out of the box on `localhost`.

**Without the web app:** everything is plain Python. Run `pip install -r requirements.txt && pip install -e .`, then
`python curriculum/07-regression/01-linear-regression/demo.py`. Figures are saved to `outputs/` next to the script.

---

## Curriculum

| Part | Lessons |
|---|---|
| [00 Math Foundations](curriculum/00-math-foundations) | Linear algebra · Calculus & gradients · Probability & statistics · Optimisation & gradient descent |
| [01 Data Collection](curriculum/01-data-collection) | Sources & file formats · APIs · Web scraping (with robots.txt) · Databases & SQL · Public datasets & the Kaggle API |
| [02 Data Handling & Wrangling](curriculum/02-data-wrangling) | pandas essentials · Cleaning & missing values · Outliers · Reshaping & merging · Data validation |
| [03 Exploratory Data Analysis](curriculum/03-eda) | Descriptive statistics & visualisation · Correlation & hypothesis tests |
| [04 Feature Engineering](curriculum/04-feature-engineering) | Scaling · Encoding categoricals · Transformations & binning · Feature creation & leakage · Text features (BoW, TF-IDF) |
| [05 Feature Selection & Extraction](curriculum/05-feature-selection-extraction) | Filter methods · Wrapper & embedded methods · PCA · LDA, kernel PCA & t-SNE |
| [06 Model Evaluation & Selection](curriculum/06-model-evaluation) | Splits & cross-validation · Regression metrics · Classification metrics · Bias-variance · Hyper-parameter tuning · Imbalanced data |
| [07 Regression](curriculum/07-regression) | Linear regression (OLS) · Polynomial regression · Ridge, Lasso & Elastic Net |
| [08 Classification](curriculum/08-classification) | Logistic regression · Softmax regression · k-NN · Naive Bayes · SVMs (SMO + kernels) · Decision trees (CART) |
| [09 Ensemble Methods](curriculum/09-ensembles) | Bagging & random forests · AdaBoost · Gradient boosting · XGBoost (second-order boosting) |
| [10 Unsupervised Learning](curriculum/10-unsupervised) | k-means · Hierarchical clustering · DBSCAN · Gaussian mixtures & EM · Anomaly detection · Association rules |
| [11 Neural Networks](curriculum/11-neural-networks) | Perceptron · MLP & backpropagation · Training deep networks · CNNs · RNNs |
| [12 Reinforcement Learning](curriculum/12-reinforcement-learning) | Multi-armed bandits · MDPs & dynamic programming · Q-learning & SARSA |

Every lesson folder contains `README.md` (the lesson, with frontmatter the web app turns into info cards) and
`demo.py` (it runs the algorithm on data, prints the numbers the lesson refers to, and saves plots).

## Projects

| # | Project | Level | Data | Algorithms | Result |
|---|---|---|---|---|---|
| 01 | [California House Prices](projects/01-house-prices) | Beginner | Kaggle / 1990 census, 20k rows | OLS, Ridge, kNN, trees, random forest, gradient boosting | test R² 0.84, median error 10.7% |
| 02 | [Titanic Survival](projects/02-titanic-survival) | Beginner+ | Kaggle competition, 891 rows | 8 classifiers, grid search | CV 0.837, test accuracy 0.82 |
| 03 | [Customer Segmentation](projects/03-customer-segmentation) | Intermediate | Kaggle mall customers | k-means, Ward, GMM, DBSCAN, PCA | 5 segments, bootstrap ARI 0.975 |
| 04 | [SMS Spam Detector](projects/04-spam-detector) | Intermediate+ | UCI SMS Spam Collection | naive Bayes, logistic regression, linear SVM, TF-IDF | test F1 0.96 at ~97% precision |
| 05 | [Handwritten Digit Recognizer](projects/05-digit-recognizer) | Advanced | MNIST, 70k images | PCA, kNN, MLP, CNN, all from scratch | CNN 98.4% test accuracy |

Each project has a step-by-step guide in its README (and in the web app). Every `download_data.py` tries the
**Kaggle API** first and falls back to the original source or a public mirror. To use Kaggle, create a token at
kaggle.com → Settings → *Create New Token* and save it as `~/.kaggle/kaggle.json`.

---

## The from-scratch library: `mlscratch`

A scikit-learn-style API (`fit`, `predict`, `predict_proba`, `transform`), written for reading, not for speed.

| Module | Inside |
|---|---|
| `linear_model` | LinearRegression (normal equation + GD), Ridge, Lasso, ElasticNet (coordinate descent), LogisticRegression, SoftmaxRegression, Perceptron |
| `neighbors` · `naive_bayes` · `svm` | k-NN, Gaussian/Multinomial/Bernoulli NB, LinearSVC, kernel SVC trained with SMO |
| `tree` · `ensemble` | CART (Gini/entropy/MSE), bagging, random forests, AdaBoost (SAMME), gradient boosting, an XGBoost-style booster |
| `cluster` · `decomposition` · `anomaly` | k-means++, agglomerative (Lance-Williams), DBSCAN, GMM (EM) · PCA, TruncatedSVD, kernel PCA, LDA, t-SNE · isolation forest, Mahalanobis |
| `neural_network` · `optim` | Dense, activations, dropout, batch norm, Conv2D (im2col), max-pool, RNN, gradient checking · SGD, momentum, RMSProp, Adam |
| `preprocessing` · `feature_selection` · `text` | scalers, power transform, encoders (incl. target encoding), imputers (incl. KNN), polynomial features, pipelines · filter/wrapper/embedded selection · CountVectorizer, TF-IDF |
| `model_selection` · `metrics` | splits, (stratified) k-fold, grid/random search, learning curves · regression, classification, ROC/PR, silhouette |
| `rl` · `association` · `download` | grid worlds, value/policy iteration, Q-learning/SARSA, bandits · Apriori · robust Kaggle/URL dataset fetching |

## C++ implementations: `cpp/`

Linear regression (Cholesky normal equation + GD), logistic regression, k-NN, Gaussian naive Bayes, a CART tree,
k-means++, PCA by power iteration, and an MLP with backprop. They're header-only C++17 with no dependencies.

```bash
cd cpp && cmake -S . -B build && cmake --build build -j && ctest --test-dir build && ./build/kmeans
```

## Tests

```bash
pip install -r requirements.txt && pip install -e .
pytest -q        # 104 tests: every algorithm vs scikit-learn, plus lesson/project metadata checks
```

## Repository layout

```
start.py          one-command launcher for the web app
curriculum/       13 parts × lessons: README.md (theory + maths + workflow) and demo.py
projects/         5 projects: README.md (guide) + download_data.py + analysis/training scripts
mlscratch/        the from-scratch NumPy library used by every lesson and project
cpp/              C++17 header-only implementations, examples, tests (CMake)
web/              Next.js app: renders the course, interactive widgets, runs scripts locally
web/app/design/   shared Learn in Public design files (tokens, base components, the roadmap switcher)
data/             small bundled datasets (iris, a deliberately messy customer table)
tests/            pytest suite
```

## How to study
1. Follow the parts in order (the home page and **My progress** show how far you are), or jump in via the **Algorithm map**.
2. For each lesson: read it, play with its widget, run the demo, then open the **Code** tab and trace the maths in the implementation.
3. After parts 06, 09 and 11, do the matching projects. Then do their "Extend it" exercises on a dataset you care about.

## Contributing and security

Anyone can fork and run this, and improvements are welcome through pull requests: see [CONTRIBUTING.md](CONTRIBUTING.md).
`main` is protected: changes need a reviewed pull request and passing `python`, `web` and `cpp` checks
([CI](.github/workflows/ci.yml)). To report a vulnerability privately, see [SECURITY.md](SECURITY.md). Never commit API keys or tokens.

## License
MIT. See [LICENSE](LICENSE). The datasets keep their original licenses (listed in each project's README).
