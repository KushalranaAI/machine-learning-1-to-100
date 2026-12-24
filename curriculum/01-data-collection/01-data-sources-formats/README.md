---
title: Data Sources & File Formats
order: 1
summary: CSV, TSV, JSON, JSON Lines, Parquet, Excel and pickles - how each stores data, how to read and write them with pandas, and which to choose.
level: beginner
minutes: 30
why: The first step of any project is loading data correctly. Wrong delimiters, encodings, date parsing or dtypes silently corrupt everything downstream.
background: CSV dates back to 1970s mainframes and is still the most common exchange format. JSON (2001) became the language of web APIs. Columnar formats like Parquet (2013) were created for big-data analytics.
use_cases:
  - Loading Kaggle competition files (CSV)
  - Reading API responses (JSON) and logs (JSON Lines)
  - Storing large feature tables efficiently (Parquet)
  - Receiving business reports (Excel)
where_used:
  - 01-house-prices
  - 02-titanic-survival
  - 04-spam-detector
demo: demo.py
pros:
  - CSV is universal and human-readable
  - Parquet is compressed, typed and fast for column queries
cons:
  - CSV has no types - everything must be parsed and validated
  - Pickle is unsafe to load from untrusted sources and is Python-version specific
workflow: |
  flowchart LR
    A[File on disk / URL] --> B{Format?}
    B -->|CSV / TSV| C[pd.read_csv sep, dtype, parse_dates, encoding]
    B -->|JSON| D[pd.read_json / json_normalize]
    B -->|Parquet| E[pd.read_parquet]
    B -->|Excel| F[pd.read_excel sheet_name]
    C & D & E & F --> G[DataFrame]
    G --> H[Check: shape, dtypes, head, nulls]
---

A model can only be as right as the table it was trained on, and the first place a table goes wrong is the moment it is loaded. A zip code becomes the integer 501, a date stays a string, one "?" turns a numeric column into text, and nothing raises an error. The file format decides which of these can happen: text formats carry no types, so the reader guesses them, while typed formats store them. This lesson covers how each format stores data, how to load it without silent damage, and which to choose.

## The formats

A file format is a decision about three things: whether values carry a **schema** (column names and types stored with the data), whether the layout is by row or by column, and whether a person can read it without tools. CSV stores rows of delimited text with no schema, so the number `85061`, the zip code `"85061"` and the text `85061` are the same bytes and the reader has to infer which was meant. JSON keeps a little more: it distinguishes strings, numbers, booleans and null, and it can nest objects, but it has no date type and no integer width.

Parquet and SQL databases store an explicit type per column, so what you write is what you read back. The price is that you need a library to look inside. Use the table as a decision rule: accept whatever format the source gives you, load it once with every type stated, then store your working copy in Parquet. JSON Lines, one JSON object per line, is the exception worth knowing for logs and events, because a file can be appended to and read line by line without parsing the whole thing.

| Format | Structure | Types kept? | Size / speed | Typical source |
|--------|-----------|-------------|--------------|----------------|
| **CSV / TSV** | rows of delimited text | no (all text) | large, slow to parse | exports, Kaggle |
| **JSON** | nested objects/arrays | partially | largest | web APIs |
| **JSON Lines** | one JSON object per line | partially | streamable | logs, events |
| **Parquet** | columnar, compressed | yes | small, fast | data lakes, Spark |
| **Excel** | sheets, cells, formatting | partially | medium | business teams |
| **SQL database** | tables with schema | yes | indexed queries | applications (lesson 4) |
| **Pickle / joblib** | Python objects | yes | fast | saving models; never load untrusted ones |

## Reading CSV correctly

`pd.read_csv` with no arguments infers everything: the delimiter is assumed to be a comma, the encoding UTF-8, and each column's type is guessed from its values. Each guess is a place where the file can disagree with you without an error. The fix is to state what you know, so that a disagreement fails loudly or cannot occur:

```python
df = pd.read_csv(
    "sales.csv",
    sep=",",                       # ';' is common in Europe, '\t' for TSV
    encoding="utf-8",              # 'latin-1' for old Windows exports
    parse_dates=["order_date"],    # real datetime dtype, not strings
    dtype={"zip_code": "string"},  # keep leading zeros
    na_values=["", "NA", "?", "-"],# what counts as missing in this file
    thousands=",",
)
```

Each argument prevents a specific failure. Identifiers such as zip codes, phone numbers and account ids look numeric, so inference reads `00501` as the integer 501 and the leading zeros are gone for good; `dtype="string"` keeps them. A date column left as strings sorts alphabetically and cannot give you a month or a duration; `parse_dates` makes it a real datetime. A single placeholder such as `?` in a numeric column forces the whole column to `object` dtype, and arithmetic on it then fails or concatenates; listing the placeholder in `na_values` turns it into a missing value and the column stays numeric. European exports use `;` as the delimiter and a comma as the decimal mark, which needs `sep=";"` and `decimal=","`.

Inspect immediately after loading, before any other code runs: `df.shape` against the row count you expected, `df.dtypes` against the types you meant, `df.head()`, `df.isna().sum()` and `df.describe()`. For files larger than memory, `usecols=` loads only the columns you need and `chunksize=` returns an iterator of DataFrames. The demo sums revenue per category over a 200,000-row file in chunks of 50,000 rows, holding one chunk in memory at a time.

## Worked example: one table, four formats

The demo writes the same 200,000-row order table (an id, a 5-character zip code, a date, a category with 4 values and a price) in four formats and reads each back with default arguments. On one run the sizes were 7.26 MB for CSV, 22.06 MB for JSON and for JSON Lines, and 2.66 MB for Parquet. Per row that is 36, 110 and 13 bytes. JSON is three times the size of CSV because every record repeats all five key names; Parquet is the smallest because it stores each column together and compresses it.

Type fidelity is the more important result. CSV and both JSON variants came back with `zip_code` as `int64` and `order_date` as `object`, meaning strings. Any zip code that started with a zero is now a shorter number, and the information needed to restore it is not in the DataFrame. Parquet returned `zip_code` as strings and `order_date` as `datetime64[ns]`, with no arguments. Reading the CSV again with `dtype={"zip_code": "string"}` and `parse_dates=["order_date"]` repairs both, which is the point: with a text format, correctness depends on the reader's arguments, and with a typed format it does not.

## JSON and nested data

API responses are trees, not tables: a record contains an object, which contains a list. A DataFrame wants one scalar per cell. `pd.json_normalize` walks each record and turns nested keys into dotted column names, filling in missing values where a record lacks a key:

```python
records = [{"id": 1, "user": {"name": "Ana", "city": "Lima"}, "tags": ["a", "b"]}]
pd.json_normalize(records)   # columns: id, tags, user.name, user.city
```

Objects are flattened, but lists are not: `tags` stays a Python list inside one cell. To get one row per list element you pass `record_path=` or call `explode` afterwards, and you must then decide what a row means, because an order with three items becomes three rows and any sum over order-level columns now counts them three times. A JSON `null` arrives as `None` or `NaN`, and JSON has a single number type, so integer ids above $2^{53}$ lose precision in parsers that read numbers as 64-bit floats. Ask for such ids as strings.

## Parquet for anything big

Parquet is a **columnar** format: all values of one column are stored together, in blocks called row groups, with the schema and per-block statistics (minimum, maximum, null count) in a footer. Three consequences follow. Reading 3 columns out of 200 touches only those 3, via `pd.read_parquet(path, columns=[...])`. Similar values sit next to each other, so encoding works well: a category column with 4 distinct values is stored as a small dictionary plus short integer codes. And a query engine can skip whole row groups whose statistics exclude the filter.

The costs are real too. A Parquet file is not human-readable and cannot be appended to row by row; you write new files instead, which is why data lakes are directories of many Parquet files. Compression depends on the data: the demo's random values shrink 2.7 times against CSV, while repetitive real-world columns often shrink several times more. In the demo run, a full read of every column was not faster than CSV; the speed advantage appears when you select columns or filter rows, and the type advantage is always there.

## What engineers get wrong first

Encoding errors are the first surprise. A Latin-1 file read as UTF-8 usually raises `UnicodeDecodeError`, which is the good case. A UTF-8 file read as Latin-1 never fails, because every byte is a valid Latin-1 character, and `é` becomes the two characters `Ã©` in every text column. The same wrong guess turns the byte-order mark that Excel writes at the start of a UTF-8 file into three junk characters in front of the first column name, so `df["id"]` raises `KeyError`.

The second is trusting inference on a large file. pandas infers types chunk by chunk with the default `low_memory=True`, so a column that is numeric for the first million rows and contains one text value later ends up holding a mix of integers and strings, with only a `DtypeWarning`. Declaring `dtype=` removes the guess. The third is loading a pickle from somewhere else: unpickling can execute arbitrary code, and the Python documentation states that the module is not secure against maliciously constructed data. Pickle is for objects you wrote yourself on the same library versions.

## Reproducibility habits

A result you cannot regenerate from the original files is not a result, and data is the part of a project that changes without a commit. Keep raw files read-only and write every cleaned version to a new path, so that a bug in cleaning can be fixed by rerunning the code instead of by guessing what the data used to look like. Record where each file came from: the URL or query, the download date, the version and the licence.

Large data does not belong in git, which keeps every version of every file in its history, so each change to a large binary file grows every clone. Keep it outside the repository and track it by path and checksum, or use a tool built for it such as DVC or Git LFS. The lesson on public datasets (lesson 5) shows the checksum step in code.

## In production

Type inference by a tool has corrupted published science at scale. Ziemann, Eren and El-Osta ("Gene name errors are widespread in the scientific literature", Genome Biology, 2016) scanned the supplementary Excel files of genomics papers and found that about one fifth of the papers with gene lists contained names that Excel had converted to dates or numbers: the gene `SEPT2` became `2-Sep`, `MARCH1` became `1-Mar`. The conversion happens on open, and saving the file makes it permanent. In 2020 the HUGO Gene Nomenclature Committee renamed the affected genes (for example `MARCH1` to `MARCHF1`) so that spreadsheets would stop converting them. Treat every identifier column as a string, declare it in `dtype=`, never round-trip data through a spreadsheet, and store the cleaned table in a typed format.

## Exercises

1. Run the demo and compare file sizes and load times for CSV, Parquet and JSON. Then read only two columns from the Parquet file and time it again.
2. Make the demo's CSV use `;` as the delimiter and a comma decimal (`3,14`). Which `read_csv` arguments fix it, and what do you get without them?
3. Load a JSON Lines file of 1 million rows in chunks and count rows per category without loading it all.
