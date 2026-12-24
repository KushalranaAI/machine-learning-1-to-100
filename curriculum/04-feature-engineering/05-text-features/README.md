---
title: "Text Features: Bag of Words & TF-IDF"
order: 5
summary: Turn documents into vectors - tokenisation, stop words, n-grams, count vectors and TF-IDF - built from scratch and used for spam detection.
level: intermediate
minutes: 40
why: Text is everywhere - emails, reviews, tickets, descriptions. Classical vectorisers plus a linear model or naive Bayes are fast, interpretable and still hard to beat on many text-classification tasks.
background: The vector-space model (Salton, 1975) and TF-IDF (Spärck Jones, 1972) powered search engines for decades and remain strong baselines next to modern embeddings.
use_cases:
  - Spam and phishing detection
  - Sentiment analysis of reviews
  - Routing support tickets
  - Document search and similarity
where_used:
  - 04-spam-detector
code:
  - mlscratch/text.py:tokenize
  - mlscratch/text.py:CountVectorizer
  - mlscratch/text.py:TfidfVectorizer
demo: demo.py
cons:
  - Ignores word order (beyond n-grams) and meaning (synonyms)
  - Huge sparse matrices for large vocabularies
workflow: |
  flowchart LR
    A[Raw text] --> B[lowercase + tokenise]
    B --> C[remove stop words, n-grams]
    C --> D[vocabulary from TRAIN docs]
    D --> E[count matrix]
    E --> F[× idf, L2-normalise]
    F --> G[linear model / naive Bayes]
---

A classifier needs every input as a vector of fixed length, and an email is a string of any length. The oldest solution still in daily use ignores grammar and order entirely: count which words occur, weight the counts so that rare words matter more, and hand the resulting vector to a linear model. This lesson builds that pipeline, **bag of words** followed by **TF-IDF**, computes one document by hand, and says exactly what the representation throws away.

## Bag of words

The pipeline has three steps. **Tokenising** splits a string into terms: `tokenize` in `mlscratch/text.py` lowercases the text and keeps every run of two or more word characters, so `"WIN a FREE prize, now"` becomes `["win", "free", "prize", "now"]`. The single-letter "a" and the punctuation are gone. The **vocabulary** is the set of distinct terms in the training documents, each assigned one column index. The **count matrix** $X$ has one row per document and one column per vocabulary term, with $X_{d,t}$ the number of times term $t$ occurs in document $d$. A document uses a tiny fraction of the vocabulary, so the matrix is **sparse**: mostly zeros. Even the demo's six short messages give a $6 \times 22$ matrix that is 76% zeros, and on a real corpus the share is above 99%.

Two options change what counts as a term. **Stop words** are very common words ("the", "to", "your") that are removed because they appear in nearly every document and separate nothing; removing them shrinks the demo's vocabulary from 37 terms to 22. **N-grams** add sequences of $n$ adjacent tokens as terms of their own. With `ngram_range=(1, 2)` the vocabulary holds single words and pairs such as "claim prize", which restores a little of the word order that a bag of single words discards. The price is width: the demo's vocabulary grows from 22 to 49 on six documents, and on a large corpus bigrams multiply the column count several times over.

## TF-IDF

Raw counts treat every term as equally informative. They are not: a term that occurs in half of all documents says little about any one of them, while a term that occurs in three documents out of a million nearly identifies them. **TF-IDF** multiplies the **term frequency** $\text{tf}(t, d)$, the count of $t$ in $d$, by the **inverse document frequency** of $t$:

$$
\text{tfidf}(t, d) = \text{tf}(t,d)\cdot\text{idf}(t), \qquad \text{idf}(t) = \ln\frac{1+n}{1+\text{df}(t)} + 1
$$

Here $n$ is the number of training documents and $\text{df}(t)$, the **document frequency**, is the number of them that contain $t$. The two added ones inside the logarithm act as one extra imaginary document containing every term, which prevents a division by zero. The final $+1$ keeps a term that occurs in every document at weight 1 instead of 0. A term in every document gets $\text{idf} = 1$; a term in one of a million documents gets $\ln(500{,}000.5) + 1 = 14.1$.

Each row is then divided by its Euclidean length (**L2 normalisation**). Without this step a long document has larger values in every column and looks more similar to everything. With it every document is a unit vector, and the dot product of two rows is their cosine similarity, the standard measure of how alike two documents are. The demo finds the most similar pair this way, two prize messages with cosine 0.42.

## Worked example: one message by hand

Take the demo's first message, whose tokens are `win free prize now call now to claim your free cash`, in a corpus of $n = 6$ messages. After removing stop words ("now", "to" and "your" are on the list) the counts are free 2, and win, prize, call, claim and cash 1 each. The document frequencies across the six messages are: free 3, claim 3, win 2, prize 2, call 2 and cash 1.

The idf values follow from the formula: $\ln(7/4) + 1 = 1.560$ for free and claim, $\ln(7/3) + 1 = 1.847$ for win, prize and call, and $\ln(7/2) + 1 = 2.253$ for cash. Multiplying by the counts gives free $2 \times 1.560 = 3.119$, cash $2.253$, win, prize and call $1.847$ each, and claim $1.560$. The length of this vector is $\sqrt{3.119^2 + 2.253^2 + 3 \times 1.847^2 + 1.560^2} = \sqrt{27.47} = 5.242$. Dividing through gives free 0.595, cash 0.430, win, prize and call 0.352, and claim 0.298, which is what the demo prints as the top terms of document 0. "free" leads because it occurs twice. "cash" beats "claim" with the same count because it occurs in one message where "claim" occurs in three.

## Which model

Two pairings cover most classical text classification. **Multinomial naive Bayes** works on raw counts: it estimates, for each class, how often each term occurs, and multiplies those rates for the terms in a new document (Part 8). It trains in one pass over the data and holds up well with a few hundred labelled examples. **Logistic regression** or a **linear SVM** on TF-IDF vectors learns one weight per term and class, and is usually the strongest classical baseline once there are a few thousand examples.

A linear model suits this representation for a structural reason. With tens of thousands of columns and each document touching perhaps a hundred of them, the classes are close to linearly separable, and the fitted weights are directly readable: the largest positive weights are the terms that argue for the class. Wang and Manning (2012) showed that naive Bayes and SVM variants over unigrams and bigrams matched or beat more elaborate models of the time on several sentiment and topic benchmarks. Train this baseline before anything heavier; a model that cannot beat it is not learning from the text.

## What it costs and where it breaks

The representation discards word order, so "the dog bit the man" and "the man bit the dog" are the same vector. It has no notion of meaning: "cheap" and "inexpensive" are two unrelated columns, and a document that uses one shares nothing with a document that uses the other. Both limits are what dense embeddings were built to remove. Negation is the practical casualty. The standard English stop list contains "not", "no" and "nor", and stop words are removed before n-grams are formed, so "this movie was not good" yields the terms "movie", "good" and "movie good", the features of a positive review.

The vocabulary is frozen at fit time. A word that first appears in production has no column and is silently dropped, so a spam campaign built on a new word, or on "fr3e" in place of "free", is invisible until you refit. Width is the other cost. The vocabulary keeps growing as the corpus grows, because new names, typos and numbers keep arriving, and a dense array of that shape does not fit in memory, so everything downstream must accept sparse input. `min_df` (drop terms seen in fewer than $k$ documents) and `max_features` are the usual controls.

## What engineers get wrong first

The first mistake is fitting the vectoriser on all documents before splitting. Both the vocabulary and the idf weights are learned from data, so test documents then shape the features they are evaluated with. Fit on training documents only; the workflow diagram marks this step.

The second is leaving the default stop list on for sentiment or intent tasks, which deletes the negations as shown above. The third is converting the matrix to dense "to look at it" or to feed a library that requires dense input. The fourth is preprocessing differently at training and serving, for example lowercasing in one place and not the other, which silently maps every capitalised word to an unknown term.

## In production

scikit-learn's `TfidfVectorizer` implements exactly the formula above when left at its defaults (`smooth_idf=True`, `norm="l2"`, and the same two-or-more-character token pattern), and it returns a SciPy CSR sparse matrix, not an array. The reason is arithmetic. The 20 Newsgroups training set in scikit-learn has 11,314 documents and a vocabulary of 130,107 terms; as a dense float64 array that is $11{,}314 \times 130{,}107 \times 8$ bytes, about 11.8 GB, while the sparse form stores only the nonzero entries, on the order of a hundred per document. A single `.toarray()` call on that matrix exhausts the memory of a typical laptop. Keep the matrix sparse from the vectoriser to the model, choose estimators that accept sparse input (`LogisticRegression`, `LinearSVC`, `MultinomialNB`), put the vectoriser inside the `Pipeline` so that it is fitted per training fold, and cap the vocabulary with `min_df` before reaching for more hardware.

## Exercises

1. Run the demo and print the top-weighted terms of a spam message. Recompute one of the weights by hand from the idf values it prints.
2. Add bigrams. Which new features appear in the top 10, and what happens to the bigram "not good" when stop words are removed?
3. Compute the cosine similarity between all pairs of demo documents. Which pair is most similar, and which pairs have similarity exactly 0? Explain the zeros.
