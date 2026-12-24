---
title: Web Scraping
order: 3
summary: Extract data from HTML pages with requests + BeautifulSoup - selectors, pagination, cleaning, politeness (robots.txt, delays) and the legal/ethical rules.
level: intermediate
minutes: 45
why: When there is no API or download, the data is often sitting on web pages - prices, reviews, listings, job posts. Scraping turns those pages into a dataset.
background: Web crawlers appeared in 1993 to index the early web. The robots.txt convention (1994) lets sites say what bots may access; it became an IETF standard (RFC 9309) in 2022.
use_cases:
  - Price monitoring and competitor analysis
  - Collecting reviews for sentiment analysis
  - Real-estate or job-listing datasets
  - Building text corpora for NLP
code:
  - curriculum/01-data-collection/03-web-scraping/demo.py
demo: demo.py
pros:
  - Works when no API exists
  - Any visible data can become a dataset
cons:
  - Fragile - breaks when the HTML changes
  - Legal and ethical limits (terms of service, copyright, personal data)
  - JavaScript-rendered pages need a real browser (Playwright/Selenium)
workflow: |
  flowchart LR
    A[Check robots.txt & terms] --> B[Inspect page HTML in DevTools]
    B --> C[Pick CSS selectors]
    C --> D[Fetch page politely: UA, delay]
    D --> E[Parse with BeautifulSoup]
    E --> F[Clean: prices, ratings, dates]
    F --> G{Next page link?}
    G -->|yes| D
    G -->|no| H[Save CSV + source URL + date]
---

Some data exists only as web pages written for people: prices in a catalogue, listings, reviews. **Web scraping** is fetching those pages and extracting the fields into a table. It is the most fragile way to collect data, because the page layout is not a contract: a redesign changes one class name and your scraper returns zero rows without an error. It also carries obligations that a file download does not, to the site's servers and to the law. Use it when there is no API and no dataset, and build it so that failures are visible.

## How a page is structured

HTML is a tree of **elements**. Each element has a tag name, optional attributes such as `class` and `href`, and children that are either text or more elements. A listing page is generated from a template, so every item on it has the same subtree with different values. Scraping depends on that repetition: find the one container that repeats, then the path from the container to each field.

```html
<article class="product">
  <h3><a href="book_3.html" title="Sharp Objects">Sharp Objects</a></h3>
  <p class="star-rating Four"></p>
  <p class="price">£47.82</p>
</article>
```

Open the browser's DevTools (F12) and use Inspect on one item to find the container, here `article.product`, and the fields inside it. Notice where each value lives. The price is text inside an element. The rating is not text at all: it is the second word of a `class` attribute, which a stylesheet turns into stars. The full title is in the `title` attribute, while the visible link text may be shortened with an ellipsis on a real site. Values kept in attributes are usually more stable than visible text, because they are written for programs, not for layout.

## BeautifulSoup and CSS selectors

`BeautifulSoup` parses an HTML string into a tree you can query. A **CSS selector** is a pattern that matches elements by tag, class, id and position, the same language stylesheets use. `select` returns a list of all matches and `select_one` returns the first match or `None`.

```python
soup = BeautifulSoup(html, "html.parser")
for card in soup.select("article.product"):          # every product container
    title = card.select_one("h3 a")["title"]          # attribute, not the (truncated) text
    price = float(card.select_one(".price").text.lstrip("£"))
    rating = card.select_one(".star-rating")["class"][1]   # "Four" → 4
```

The selectors you need most are `tag`, `.class`, `#id`, `parent > child` for a direct child, `a[href]` for an element that has an attribute, and combinations such as `li.next a`. Selecting inside `card` instead of inside `soup` is what keeps fields from different products aligned: three separate page-wide lists of titles, prices and ratings go out of step as soon as one product lacks a price. The second argument picks the parser. `html.parser` ships with Python; `lxml` is faster and `html5lib` repairs broken markup the way a browser does, at a cost in speed.

`select_one` returning `None` is the most common crash in a scraper: `None["title"]` raises `TypeError: 'NoneType' object is not subscriptable` on the first product that lacks the element. Decide per field whether absence means "skip this row", "store a missing value" or "stop, the layout changed", and write that decision down as code.

## Worked example: the bundled catalogue

The demo scrapes a three-page catalogue stored next to it in `site/`, so it runs offline. Each page holds 6 products, and `parse_page` returns the rows plus the URL of the next page. For the first card it reads the `title` attribute "A Light in the Attic", strips everything except digits and the dot from `£51.77` to get the float `51.77`, maps the class list `["star-rating", "Three"]` through a dictionary to the integer 3, and sets `in_stock` by checking whether the availability text contains "in stock".

Three pages give 18 rows, and removing duplicate URLs leaves 18. Of these, 14 are in stock. Grouping by rating shows 6 one-star books at a mean of £40.02 and 4 five-star books at £39.75, so in this small sample price does not rise with rating. Every row also gets the absolute URL of its detail page and a `scraped_at` timestamp, and the table is written to `outputs/books.csv`. Without those two columns you cannot check a suspicious value against its source or tell two scrapes apart.

## Pagination

A catalogue spans many pages, and the reliable way through them is the one a reader uses: follow the "next" link until there is none. The demo selects `li.next a`, reads its `href`, and passes it through `urljoin(base_url, href)`, because links in HTML are usually relative (`page-2.html`) and a request needs an absolute URL. On the last page the selector matches nothing, `parse_page` returns `None`, and the loop ends.

Following links is safer than generating URLs such as `page-{n}.html` from a counter, which keeps requesting pages after the last one or stops early when the numbering has a gap. It still needs a bound. The demo's loop is `while url and pages < args.max_pages`, so a "next" link that points back to an earlier page cannot crawl forever. Plan the total as well: the practice site books.toscrape.com lists 1,000 books at 20 per page, which is 50 listing requests, about a minute at one request per second. Visiting every detail page adds 1,000 requests and takes about 17 minutes at the same rate.

## Be a good citizen, and stay legal

A scraper is a guest on someone else's server. The site's `robots.txt` file states which paths automated clients should stay out of. The format is standardised as RFC 9309; `Crawl-delay`, the seconds to wait between requests, is a widely used extension that is not part of the standard. Python's `urllib.robotparser` reads both. The demo checks before the first fetch and confirms that `/admin/` on the bundled site is disallowed. Send a User-Agent that identifies your project, wait between requests, and cache pages on disk while you develop the parser, so that fixing a bug costs the site nothing.

`robots.txt` is a request, not a permission system, and obeying it does not settle the legal question. Three things do. The site's terms of service may forbid automated access, and they can be enforced as a contract. Personal data falls under laws such as GDPR and CCPA whether or not it is publicly visible. And scraped text and images remain under their owners' copyright, so collecting them for analysis is different from republishing them. The hiQ Labs v. LinkedIn litigation shows how these separate: the Ninth Circuit held that scraping publicly accessible profiles likely did not violate the US Computer Fraud and Abuse Act, and the same case later ended with a finding that hiQ had breached LinkedIn's user agreement. If the site offers an API, use it.

## Dynamic pages

`requests` downloads the HTML document and nothing else. It does not run JavaScript. Many sites send a nearly empty document and fill in the content from scripts after load, so `requests.get(url).text` does not contain what you see in the browser. Test this first: search the downloaded text for a value that is visible on the page.

When the value is missing, the content comes from a second request that the page's script makes, usually to a JSON endpoint. Open DevTools, go to the Network tab, filter by Fetch/XHR and reload. If you find that endpoint, call it directly; you get structured data and the task becomes the API lesson. If the content cannot be reached that way, drive a real browser with Playwright or Selenium. That renders anything a person can see, and it costs far more memory and time per page than an HTTP request, so it is the last option.

## Cleaning scraped values

Every scraped value is a string, and the conversion to a number is where silent errors enter. The demo's price rule, delete everything except digits and dots, handles `£51.77` and `£1,299.00`. Applied to a European format such as `1.299,00 €` it produces `1.29900`, which is a valid float one thousand times too small. A parser must match the site's locale, and a range check afterwards (no book costs less than £1) catches the cases it gets wrong.

The other conversions follow the same pattern: map words to numbers with an explicit dictionary so that an unknown word raises `KeyError` instead of becoming a wrong value, extract counts from text such as "In stock (19 available)" with a regular expression, collapse whitespace, and drop duplicate rows by URL. Keep the source URL and the scrape time on every row.

## What engineers get wrong first

The first mistake is treating zero rows as success. When the site changes its markup, `soup.select("article.product")` returns an empty list, the loop body never runs, and the script exits cleanly with an empty file. Assert that every page yields at least one row and that required fields are present, so that a layout change stops the run. The second is a selector tied to presentation, such as a long chain of nested `div` tags or an auto-generated class name; prefer short selectors on meaningful names and attributes.

The third is parsing while downloading with no saved copy of the HTML. Every fix to the parser then costs another full crawl, and the pages may have changed in between. Save the raw pages once, then parse from disk as often as you need.

## In production

Scrapy, a widely used Python crawling framework, builds these habits into configuration. Its `ROBOTSTXT_OBEY` setting makes the downloader fetch and respect `robots.txt`, and the project template created by `scrapy startproject` turns it on. `DOWNLOAD_DELAY` spaces out requests to the same site, and the AutoThrottle extension adjusts that delay from measured response latency, slowing down when the server does. The HTTP cache middleware stores responses on disk so that a parser can be re-run without touching the network. None of this is exotic: it is the delay, the robots check and the page cache from this lesson, made the default so that nobody has to remember them. When a scraper grows past one script, move it to a framework with these controls instead of adding threads to a loop.

## Exercises

1. Run the demo on the bundled site, then with `--live` against books.toscrape.com, a site built for scraping practice. Predict the number of rows for `--max-pages 5` before you run it.
2. Visit each book's detail page and add its description and UPC. How many extra requests is that, and how long will it take at the crawl delay?
3. Make the scraper resumable: skip URLs that are already in your CSV.
