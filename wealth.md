> built 2026-12-24 02:01 UTC from 6281cca (master) · wealth 0.1.6. Details: build_info.json

# index.html.md

# wealth

Visualizing financial relations and evolutions.

Stock picking is hard, and has a [terrible track record](https://www.cnbc.com/2020/09/18/stock-picking-has-a-terrible-track-record-and-its-getting-worse.html).

If you’re going to do it, two things would go a long way in mitigating the
mess of information amongst the mass of noise:

- building intuition based on multi-faceted facts
- being able to test ideas at the speed of thought

These are just tools to help out in that direction.

To install:	`pip install wealth`

![Stocks Swarm](https://github.com/thorwhalen/wealth/blob/master/misc/stock_swarm.gif?raw=true)


# api.html.md

# API reference

| [`wealth`](_autosummary/wealth.html.md#module-wealth)   | Visualizing financial relations and evolutions   |
|-------------------------------------------------------------------------|--------------------------------------------------|


# _autosummary/wealth.html.md

# wealth

Visualizing financial relations and evolutions

### Modules

| [`aligned_umap_analysis`](_autosummary/wealth.aligned_umap_analysis.html.md#module-wealth.aligned_umap_analysis)   | Aligned UMAP analysis                                   |
|--------------------------------------------------------------------------------------------------------------|---------------------------------------------------------|
| [`animation`](_autosummary/wealth.animation.html.md#module-wealth.animation)                           | Getting animations of multi-dimensional timeseries data |
| [`dacc`](_autosummary/wealth.dacc.html.md#module-wealth.dacc)                                     | Data access                                             |
| [`ishares_src`](_autosummary/wealth.ishares_src.html.md#module-wealth.ishares_src)                       | Getting data from ishares.com                           |
| [`util`](_autosummary/wealth.util.html.md#module-wealth.util)                                     | Utils                                                   |


# _autosummary/wealth.aligned_umap_analysis.html.md

# wealth.aligned_umap_analysis

Aligned UMAP analysis

Examples

```python
compute_and_save_embeddings_from_multiple_reducers(
    # specify tickers: 'all' or 'full_and_not_weird' (default),
    # or a number (of sampled tickers),
    # or explicit list or json filepath to the list
    tickers='all',
    # specify reducer specs
    reducers=[
        {
            "alignment_regularisation": 0.002,
            "alignment_window_size": 2,
            "n_neighbors": 5,
            "n_components": 2
        },
        {
            "alignment_regularisation": 0.002,
            "alignment_window_size": 2,
            "n_neighbors": 5,
            "n_components": 3
        },
    ],
)
```

From the command line:

```text
python aligned_umap_analysis --tickers all
```

### Functions

| `assert_all_data_dfs_have_same_columns`(data)                                                              |                                                                             |
|------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| `assert_relations`(data, relations)                                                                        |                                                                             |
| [`compute_and_save_embeddings_from_multiple_reducers`](_autosummary/wealth.aligned_umap_analysis.html.md#wealth.aligned_umap_analysis.compute_and_save_embeddings_from_multiple_reducers)([...]) | Compute one or several embeddings for the given data (and specific tickers) |
| `compute_embedding_stats`(embedding, named_funcs)                                                          |                                                                             |
| `data`([zip_file])                                                                                         |                                                                             |
| `default_reducer`()                                                                                        |                                                                             |
| `default_reducer_to_save_name`(reducer[, ext])                                                             |                                                                             |
| `embedding_clusterness`(embeddings[, n_clusters])                                                          |                                                                             |
| `embedding_stats`(\*funcs, \*\*named_funcs)                                                                |                                                                             |
| `embeddings`(reducer, values[, relations])                                                                 |                                                                             |
| `get_all_tickers`(data)                                                                                    |                                                                             |
| `get_dict_from_json`([filepath])                                                                           |                                                                             |
| `get_embeddings_data_store`([store])                                                                       |                                                                             |
| `get_reducer`([reducer])                                                                                   |                                                                             |
| `get_reducers`([reducers])                                                                                 |                                                                             |
| `get_saved_embedding_stats`([json_filepath])                                                               |                                                                             |
| `get_tickers`(data[, spec])                                                                                |                                                                             |
| `get_values_and_relations`(data[, normalizer])                                                             |                                                                             |
| `reducer_and_embedding_stats`([...])                                                                       |                                                                             |
| `reducer_jdict`(reducer)                                                                                   |                                                                             |
| `reducer_specs_gen`(\*\*kwargs)                                                                            |                                                                             |
| `relations`(data)                                                                                          |                                                                             |
| `relations_for_dfs`(from_df, to_df)                                                                        |                                                                             |
| `sample_data`(data[, tickers, ...])                                                                        |                                                                             |
| `sample_tickers`(data[, n_tickers, ...])                                                                   |                                                                             |
| `slice_data_with_tickers`(data, tickers)                                                                   |                                                                             |
| `ticker_counter`(data)                                                                                     |                                                                             |
| `tickers_present_everywhere`(data)                                                                         |                                                                             |
| `values`(data[, normalizer])                                                                               |                                                                             |
| `weird_tickers`(tickers)                                                                                   |                                                                             |

### wealth.aligned_umap_analysis.compute_and_save_embeddings_from_multiple_reducers(data=None, tickers=('AAP', 'AAPL', 'ABT', 'ACIW', 'ACN', 'ADBE', 'ADI', 'ADM', 'ADP', 'ADSK', 'ADUS', 'AEE', 'AEO', 'AHC', 'AIG', 'AIZ', 'ALL', 'AME', 'AMED', 'AMGN', 'AMP', 'AMT', 'AMZN', 'ANDE', 'ANTM', 'AON', 'APA', 'APD', 'APH', 'ARNC', 'AROC', 'ASGN', 'ATVI', 'AVB', 'AVP', 'AVT', 'AXP', 'AZO', 'BA', 'BAX', 'BBY', 'BC', 'BCOR', 'BDX', 'BG', 'BHI', 'BIIB', 'BMY', 'BRKA', 'BSX', 'BXC', 'BXP', 'C', 'CAG', 'CAH', 'CALX', 'CCI', 'CCL', 'CDZI', 'CE', 'CF', 'CFR', 'CFX', 'CHH', 'CHK', 'CHRW', 'CL', 'CLX', 'CMA', 'CME', 'CMI', 'CNP', 'COF', 'COG', 'CPB', 'CRI', 'CRM', 'CSCO', 'CSX', 'CTSH', 'CTXS', 'CVS', 'CVX', 'CW', 'D', 'DDS', 'DE', 'DEI', 'DFS', 'DHR', 'DISH', 'DIT', 'DLTR', 'DOV', 'DOW', 'DPZ', 'DTE', 'DVA', 'DVN', 'EBAY', 'EFX', 'EIX', 'EMN', 'EMR', 'EOG', 'EPD', 'EQT', 'ESV', 'ETR', 'EVR', 'EXC', 'EXPD', 'EXPO', 'F', 'FAST', 'FCFS', 'FCN', 'FFIN', 'FIS', 'FISV', 'FITB', 'FL', 'FLR', 'FMC', 'FSLR', 'FTK', 'GD', 'GE', 'GILD', 'GLW', 'GME', 'GNRC', 'GNW', 'GOOG', 'GPC', 'GPS', 'GRMN', 'GS', 'GWW', 'HAL', 'HAS', 'HBAN', 'HCP', 'HES', 'HIG', 'HOG', 'HOLX', 'HPQ', 'HROW', 'HST', 'HSY', 'HTLD', 'HUM', 'IBM', 'ICUI', 'IMO', 'INOD', 'INTC', 'INTU', 'IP', 'IR', 'IRDM', 'IRM', 'ISDR', 'ISRG', 'ITT', 'IVZ', 'JEC', 'JNJ', 'JNPR', 'JPM', 'JW-A', 'JWN', 'K', 'KBH', 'KBR', 'KDP', 'KEX', 'KEY', 'KMB', 'KO', 'KR', 'KSS', 'KSU', 'L', 'LAD', 'LB', 'LECO', 'LG', 'LH', 'LLY', 'LMNR', 'LMT', 'LNC', 'LOW', 'LUV', 'LVS', 'M', 'MA', 'MAR', 'MAS', 'MAT', 'MCD', 'MCO', 'MDCA', 'MDLZ', 'MDU', 'MET', 'MKC', 'MLM', 'MMC', 'MMM', 'MO', 'MRK', 'MRVL', 'MS', 'MSFT', 'MSI', 'MTB', 'MTG', 'MTN', 'MUR', 'NEE', 'NEU', 'NFLX', 'NKE', 'NOC', 'NOV', 'NRG', 'NS', 'NSP', 'NTRS', 'NUE', 'NVDA', 'NWPX', 'ODP', 'OI', 'OKE', 'OLN', 'OMC', 'OPRX', 'ORCL', 'ORLY', 'OTEL', 'OTEX', 'OXY', 'PAYX', 'PBCT', 'PCG', 'PCH', 'PEP', 'PFE', 'PFG', 'PG', 'PGR', 'PH', 'PM', 'PNC', 'PNM', 'PNR', 'POOL', 'PPG', 'PPL', 'PRI', 'PRU', 'PSA', 'PSEG', 'PTC', 'PTEN', 'PVH', 'PWR', 'PZZA', 'QCOM', 'QDEL', 'RAVN', 'RCL', 'RF', 'RGLD', 'RIG', 'ROG', 'ROIA', 'ROK', 'ROL', 'ROP', 'ROST', 'RSG', 'SBUX', 'SCHL', 'SCHN', 'SCHW', 'SCI', 'SHEN', 'SHW', 'SLAB', 'SLB', 'SLGN', 'SLM', 'SMG', 'SPG', 'SPXC', 'SSD', 'STRA', 'SWN', 'SYK', 'T', 'TAP', 'TEL', 'TER', 'TGNA', 'TGT', 'TJX', 'TKR', 'TR', 'TROW', 'TRV', 'TSCO', 'TTC', 'TTEK', 'TXN', 'TXT', 'UA', 'ULTA', 'UMBF', 'UNH', 'UNM', 'UPS', 'UTL', 'V', 'VAR', 'VLO', 'VMC', 'VNO', 'VRSN', 'VTR', 'VZ', 'WCC', 'WDC', 'WEC', 'WFC', 'WM', 'WMB', 'WMG', 'WMT', 'WRB', 'WSM', 'WSO', 'WST', 'WU', 'WY', 'X', 'XEC', 'XEL', 'XOM', 'XRAY', 'XRX', 'YELL', 'ZBRA', 'ZMH'), normalizer=None, reducers=None, reducer_to_save_name=<function default_reducer_to_save_name>, save_dirpath='.')

Compute one or several embeddings for the given data (and specific tickers)

* **Parameters:**
  * **data** (`Data` ([`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[`DataFrame`])) – list of dataframes with ticker indices.
    Note specifying it will result in getting this from data/csv_derived.zip
  * **tickers** (`TickerSpec` ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`int`](https://docs.python.org/3/builtins/functions.html#int), [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)])) – iterable of tickers,
    or string of json file to get these,
    or string specifying how to computer these from data
  * **normalizer** – sklearn transformer (has `.fit` & `.transform`) to preprocess
    values (example; std_normalizer (= StandardScaler()), or pca_normalizer
  * **reducers** – An AlignedUMAP instance or specification (ReducerSpec) to get one.
  * **reducer_to_save_name** – How to compute a save name/key from a reducer instance
  * **save_dirpath** – What directory to save the data into
* **Returns:**


# _autosummary/wealth.animation.html.md

# wealth.animation

Getting animations of multi-dimensional timeseries data

### Functions

| `get_colors_for_xys`(xys[, n_colors, colors, ...])                                            |                                                       |
|-----------------------------------------------------------------------------------------------|-------------------------------------------------------|
| `interpolated_xys`(xys, n_frames)                                                             |                                                       |
| [`remove_ticks`](_autosummary/wealth.animation.html.md#wealth.animation.remove_ticks)()                               | Remove x and y ticks and labels from current figure   |
| [`xys_to_swarm_animation`](_autosummary/wealth.animation.html.md#wealth.animation.xys_to_swarm_animation)(xys[, n_frames, ...]) | Make a swarm animation from a sequence of xy matrices |

### wealth.animation.remove_ticks()

Remove x and y ticks and labels from current figure

### wealth.animation.xys_to_swarm_animation(xys, n_frames=None, figsize=(9, 9), marker='.', marker_size=None, color=<function get_colors_for_xys>)

Make a swarm animation from a sequence of xy matrices


# _autosummary/wealth.dacc.html.md

# wealth.dacc

Data access

### Functions

| `get_data`(b)   |    |
|-----------------|----|

### Classes

| [`QuarterlyData`](_autosummary/wealth.dacc.html.md#wealth.dacc.QuarterlyData)([zip_file, prefix, open_kws])   | Reads dataframes of quarterly data   |
|------------------------------------------------------------------------------------------------|--------------------------------------|

### *class* wealth.dacc.QuarterlyData(zip_file=PosixPath('/home/runner/work/wealth/wealth/wealth/data/csv_derived.zip'), prefix='', open_kws=None)

Bases: `Store`

Reads dataframes of quarterly data

```pycon
>>> from wealth.dacc import QuarterlyData
>>> import pandas as pd
>>> data = QuarterlyData()
>>> len(data)
44
```

Keys are (year, quarter) pairs:

```pycon
>>> list(data)[:3]
[(2010, 'Q1'), (2010, 'Q2'), (2010, 'Q3')]
```

Values are pandas.DataFrames whose indices are tickers (or groups, or whatever,
but rows are the items under study) and whose columns represent their features.

```pycon
>>> d = data[2010, 'Q1']
>>> assert isinstance(d, pd.DataFrame)
>>> list(d.index)[:4]
['AAP', 'AAPL', 'ABT', 'ACIW']
>>> list(d.columns)[:4]
['EBITDA', 'Total Debt', 'Free Cash Flow', 'Gross Profit Margin']
```

#### update(`[E]`\*\*F) → None.  Update D from mapping/iterable E and F.

If E present and has a .keys() method, does:     for k in E.keys(): D[k] = E[k]
If E present and lacks .keys() method, does:     for (k, v) in E: D[k] = v
In either case, this is followed by: for k, v in F.items(): D[k] = v

#### update_keys_cache(keys)

Updates the \_keys_cache by deleting the attribute


# _autosummary/wealth.ishares_src.html.md

# wealth.ishares_src

Getting data from ishares.com

If the site asks for a session, put your browser’s `Cookie` header in the `WEALTH_ISHARES_COOKIE`
environment variable; it is read at each request. Without it, no cookie is sent.

### Functions

| `curl_headers_string_to_dict`([headers_string])                                 |                                                                                           |
|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| `curl_headers_string_to_jdict`([headers_string])                                |                                                                                           |
| `data_getter`([key, data_getter, json_store])                                   |                                                                                           |
| `day_of_int_integer`([date])                                                    |                                                                                           |
| [`dflt_headers`](_autosummary/wealth.ishares_src.html.md#wealth.ishares_src.dflt_headers)()                 | `DFLT_HEADERS`, plus the `Cookie` header the environment gives (`COOKIE_ENVVAR`), if any. |
| `dflt_not_found_callback`(x)                                                    |                                                                                           |
| `double_plot`(ticker[, df, y1, y2, figsize, style])                             |                                                                                           |
| `first_valid_from_date`([start_date, ...])                                      |                                                                                           |
| `get_date`([date])                                                              |                                                                                           |
| `get_df_for_sp500_compositions`()                                               |                                                                                           |
| `get_some_sp500_composition_data`()                                             |                                                                                           |
| `is_valid_response`(response)                                                   |                                                                                           |
| `is_yyyymmdd_integer`([date])                                                   |                                                                                           |
| `kv_to_data_dict`(kv)                                                           |                                                                                           |
| `prep_sp500_composition_raw_data`(...)                                          |                                                                                           |
| `response_for_date`([date, headers])                                            |                                                                                           |
| `response_to_data`(response)                                                    |                                                                                           |
| [`sorted_union_of_datas`](_autosummary/wealth.ishares_src.html.md#wealth.ishares_src.sorted_union_of_datas)(\*dicts) | Returns the union of the dicts, sorted (reversed) by keys                                 |
| `stackedplot`(df[, value_col, date_col, ...])                                   |                                                                                           |

### wealth.ishares_src.dflt_headers()

`DFLT_HEADERS`, plus the `Cookie` header the environment gives (`COOKIE_ENVVAR`), if any.

### wealth.ishares_src.sorted_union_of_datas(\*dicts)

Returns the union of the dicts, sorted (reversed) by keys


# _autosummary/wealth.util.html.md

# wealth.util

Utils

### Functions

| `hms_message`([msg])                                                                          |                                                                                                                                                                                                        |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`print_progress`](_autosummary/wealth.util.html.md#wealth.util.print_progress)(msg[, refresh, display_time]) | input: message, and possibly args (to be placed in the message string, sprintf-style output: Displays the time (HH:MM:SS), and the message use: To be able to track processes (and the time they take) |

### wealth.util.print_progress(msg, refresh=None, display_time=True)

input: message, and possibly args (to be placed in the message string, sprintf-style
output: Displays the time (HH:MM:SS), and the message
use: To be able to track processes (and the time they take)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-24 02:01 UTC** from commit 6281cca on branch master, for **wealth 0.1.6** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.6) is behind the latest release on PyPI (0.1.7): `pip install wealth` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 6281ccaa2d7a5be059961a66aff4f445b4c0a84d |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/wealth     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/wealth                                                             |
| Run          | 51487275633                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 6281ccaa2d7a5be059961a66aff4f445b4c0a84d (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #006b2f                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.7, newer than the documented version (0.1.6).

## Reproduce

```bash
git clone https://github.com/thorwhalen/wealth && cd wealth
git checkout 6281ccaa2d7a5be059961a66aff4f445b4c0a84d
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


