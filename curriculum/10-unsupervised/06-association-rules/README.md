---
title: Association Rules (Apriori)
order: 6
summary: Market-basket analysis - support, confidence and lift, the Apriori principle for pruning, generating rules, and interpreting them.
level: beginner
minutes: 30
why: "\"Customers who buy X also buy Y\" drives product placement, recommendations and bundling. Association rules find such patterns in transaction data without any labels."
background: Agrawal, Imieliński and Swami introduced association rule mining (1993) and Agrawal & Srikant the Apriori algorithm (1994), analysing supermarket baskets. FP-Growth (Han et al., 2000) avoids candidate generation.
use_cases:
  - Market-basket analysis and store layout
  - "\"Frequently bought together\" recommendations"
  - Web usage mining, medical co-occurrence of symptoms
where_used:
  - 03-customer-segmentation
code:
  - mlscratch/association.py:apriori
  - mlscratch/association.py:association_rules
demo: demo.py
cons:
  - Number of candidate itemsets explodes with low support thresholds
  - Rules show co-occurrence, not causation
workflow: |
  flowchart LR
    A[transactions] --> B[frequent 1-itemsets ≥ min support]
    B --> C[join → k-itemset candidates]
    C --> D[prune: every k−1 subset frequent]
    D --> E[count support, keep frequent]
    E --> C
    E --> F[rules A→B with confidence and lift]
---

A transaction log records which items appeared together: products in a basket, pages in a session, symptoms in a patient record. The question "which items tend to occur together?" sounds like counting, and it is, but the number of things to count is exponential: 100 items form about $1.3 \times 10^{30}$ possible combinations. Association-rule mining makes the count feasible with one pruning principle, and then needs a second idea, lift, to separate rules that mean something from rules that only reflect popular items.

## Measures

An **itemset** is a set of items, and a transaction contains it if it contains every item in the set. A **rule** $A \to B$ pairs two disjoint itemsets and claims that transactions containing $A$ tend to contain $B$. Three numbers describe a rule over $N$ transactions:

$$
\text{support}(A) = \frac{\#\{t : A\subseteq t\}}{N}, \quad \text{confidence}(A\to B) = \frac{\text{support}(A\cup B)}{\text{support}(A)} = P(B\mid A), \quad \text{lift}(A\to B) = \frac{\text{confidence}(A\to B)}{\text{support}(B)}
$$

**Support** is how often the itemset occurs at all; a rule with tiny support rests on a handful of transactions and affects few customers. **Confidence** is the conditional probability of $B$ given $A$, which reads naturally as "of the baskets with $A$, this fraction also had $B$". **Lift** compares that conditional probability with the unconditional probability of $B$.

Lift is the measure that answers the question you care about. Confidence can be high for a reason that has nothing to do with $A$: if 90% of all baskets contain bread, then almost any $A$ gives a rule "$A \to$ bread" with confidence near 0.9. Dividing by the support of $B$ removes that effect. A lift of 1 means $A$ and $B$ occur together exactly as often as independence predicts, so knowing $A$ tells you nothing about $B$. A lift above 1 means they attract, and below 1 that they repel, as substitutes do. Lift is symmetric: $A \to B$ and $B \to A$ have the same lift and usually different confidences.

## The Apriori principle

Finding rules starts with finding the **frequent itemsets**, those with support at least a chosen `min_support`. Testing every itemset is impossible, since $d$ items have $2^d - 1$ non-empty subsets. The **Apriori principle** (Agrawal and Srikant, 1994) cuts the search with a fact about counting: a transaction that contains an itemset contains all of its subsets, so a subset is at least as frequent as the set. Turned around, if $\{a, b\}$ is infrequent, every itemset containing both $a$ and $b$ is infrequent too, and none of them needs to be counted.

The algorithm works level by level. Count single items and keep the frequent ones. Build candidate pairs only from frequent items, count them in one pass over the data, and keep the frequent pairs. Build candidate triples only where all three pairs inside the triple were frequent, and so on, stopping when a level produces nothing. Each level costs one pass over the transactions, and the pruning usually eliminates the great majority of candidates before any counting happens.

## Worked example

Five baskets: $\{$bread, milk$\}$; $\{$bread, diapers, beer, eggs$\}$; $\{$milk, diapers, beer, cola$\}$; $\{$bread, milk, diapers, beer$\}$; $\{$bread, milk, diapers, cola$\}$. Set `min_support` to 0.6, which is 3 baskets. Level 1: bread, milk and diapers appear 4 times and beer 3 times; cola (2) and eggs (1) are dropped. Level 2: the 4 surviving items form 6 candidate pairs. Counting gives bread-milk 3, bread-diapers 3, milk-diapers 3, diapers-beer 3, bread-beer 2 and milk-beer 2, so four pairs are frequent.

Level 3: a triple is a candidate only if all its pairs are frequent. $\{$bread, milk, diapers$\}$ qualifies and is counted: 2 baskets, not frequent. $\{$bread, diapers, beer$\}$ contains the infrequent pair bread-beer and is discarded without counting, and likewise $\{$milk, diapers, beer$\}$. The search ends with 8 frequent itemsets after counting 6 items, 6 pairs and 1 triple. Without pruning, 6 items have 15 pairs and 20 triples.

Now a rule from the pair $\{$diapers, beer$\}$, with support $3/5 = 0.6$. Diapers $\to$ beer has confidence $0.6/0.8 = 0.75$ and lift $0.75/0.6 = 1.25$. Beer $\to$ diapers has confidence $0.6/0.6 = 1.0$ and lift $1.0/0.8 = 1.25$. Compare milk $\to$ bread: confidence $0.6/0.8 = 0.75$, the same as the first rule, and lift $0.75/0.8 = 0.94$, slightly below independence. Equal confidence, opposite conclusions.

## From itemsets to rules

Rules are generated from the frequent itemsets without touching the data again, because every support that the formulas need has already been counted. For each frequent itemset $S$ and each non-empty proper subset $A$ of $S$, form the rule $A \to S \setminus A$, compute its confidence from the two stored supports, and keep it if the confidence reaches a threshold. Then sort the survivors by lift.

The demo simulates 2,000 grocery baskets over 10 items with planted structure: bread is in about 87% of baskets, coffee buyers add sugar 70% of the time, and some pairs are bought together. With `min_support` $= 0.05$ and a confidence threshold of 0.5 it finds 49 rules. The top rule by lift is coffee $\to$ sugar, with support 0.083, confidence 0.72 and lift 3.62, which recovers the planted dependency. The cautionary rule is butter $\to$ bread: confidence 0.95, among the highest in the output, and lift 1.08. Bread is in most baskets regardless, so the rule carries almost no information.

## What it costs and where it breaks

The pruning helps only as far as the support threshold allows. On the demo's data, lowering `min_support` from 0.2 to 0.1, 0.05 and 0.02 raises the number of frequent itemsets from 11 to 22, 42 and 109. On real catalogues with thousands of items, a low threshold produces millions of itemsets, and Apriori makes one full pass over the data per level while holding all candidates in memory. A high threshold avoids that and hides every rule about rare items, which are often the profitable ones.

The statistical problem is larger than the computational one. A rule is a co-occurrence, and nothing in the method distinguishes cause from coincidence or from a shared cause such as a promotion. Thousands of rules are evaluated on the same data, so some will show a high lift by chance, especially at low support: a lift of 4 computed from 6 baskets is noise. The usual first mistakes are ranking by confidence, reporting rules without the number of transactions behind them, and acting on a rule without testing it, for example by measuring whether placing the two products together changes sales.

## In production

Apriori is the algorithm to learn from and not the one to run at scale. Han, Pei and Yin (2000) introduced FP-growth, which compresses the transactions into a prefix tree in two passes over the data and mines frequent itemsets from the tree without generating candidates. Apache Spark's MLlib ships `FPGrowth`, a parallel version of that algorithm, with `minSupport` and `minConfidence` parameters and rule generation built in, and the Python library mlxtend provides both `apriori` and `fpgrowth` for data that fits in memory. As for the best-known result in the field, that supermarkets found beer and diapers selling together, the demo's own comment calls it an urban legend, and published accounts of its origin do not show a retailer acting on it. Use an FP-growth implementation, require a minimum absolute count as well as a minimum support, rank by lift, and treat the output as a list of hypotheses to test.

## Exercises

1. Run the demo and interpret the top three rules by lift.
2. Lower min_support - how quickly does the number of frequent itemsets grow?
3. Find a rule with high confidence but lift < 1 and explain why it's useless.
