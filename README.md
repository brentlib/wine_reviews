# Mapping the Style Landscape of California Cabernet Sauvignon

## 1. The Problem with California Cab

Search any wine retailer for "California Cabernet Sauvignon" and you'll get hundreds of results. Filter by score (say, 90 points and above) and you still have hundreds. The problem isn't finding a good bottle. It's finding a bottle you like. A 92-point California Cab could be big and oaky or it could be restrained and elegant. The score tells you almost nothing about style, and region only narrows it so far.

Wine reviews and tasting notes contain the missing style information, but it's locked inside free text. A critic who writes "jammy blackberry, mocha, and pillowy tannins" is describing a fundamentally different wine than one with "dried sage, graphite, and firm, chewy tannins," even if both scored 91 points from the same appellation. Read one review and the distinction is obvious; read five hundred and it's impossible to hold in your head. Unstructured text doesn't lend itself to comparison, sorting, or pattern-finding across a large set of wines. The goal of this project is to extract those tasting descriptors into structured features, cluster the wines, and map the style landscape that price, region, and score can't show you.

One design constraint shaped the entire pipeline. Wine Enthusiast assigns critics to regional beats, so multi-reviewer analysis risks learning who wrote the review rather than what's in the wine. To eliminate that confound, this study restricts to a single critic: Virginie Boone, who covers California. Within-reviewer variation is entirely about the wine.

---

## 2. Data & Feature Extraction

### Dataset

- **Source:** Wine Enthusiast reviews, published 2017-2020
- **Reviewer:** Virginie Boone (single-reviewer design to eliminate voice confounds)
- **Varietal:** Cabernet Sauvignon, California
- **Quality gate:** 85+ points, $25-$100
- **n = 1,220** reviews after filtering

### Feature Schema

14 tasting features were extracted from each review (2 ordinal, 12 boolean), grounded in the WSET Systematic Approach to Tasting framework:


| Feature              | Type                             | What it captures                                     |
| -------------------- | -------------------------------- | ---------------------------------------------------- |
| `fruit_ripeness`     | ordinal (low / moderate / high)  | Overall ripeness from tart/restrained to jammy/baked |
| `tannin_grip`        | ordinal (soft / moderate / firm) | Tannin texture from silky/velvety to grippy/chewy    |
| `red_fruit`          | boolean                          | Cherry, cranberry, raspberry, red currant            |
| `black_fruit`        | boolean                          | Blackberry, cassis, black cherry, dark plum          |
| `dried_baked_fruit`  | boolean                          | Fig, raisin, jam, compote, candied fruit             |
| `herbal`             | boolean                          | Sage, thyme, rosemary, garrigue, dried herb          |
| `earthy`             | boolean                          | Mushroom, forest floor, graphite, mineral, dust      |
| `savory_meaty`       | boolean                          | Leather, tobacco, game, olive, umami                 |
| `floral`             | boolean                          | Violet, lavender, rose, perfumed                     |
| `oak_heavy`          | boolean                          | Dominant oak, heavy vanilla/toast/coconut/char       |
| `baking_spice`       | boolean                          | Clove, cinnamon, nutmeg, anise, licorice             |
| `acidity_notable`    | boolean                          | Bright, tart, crisp, vibrant, racy                   |
| `body_full`          | boolean                          | Full-bodied, dense, massive, concentrated            |
| `elegance_restraint` | boolean                          | Elegant, refined, restrained, understated, finesse   |


### Extraction Method

Features were extracted via GPT-5-mini with structured JSON output, using the schema above as both the output format and the grounding document. The model receives only the review text (no metadata) and maps the critic's language to each field using the trigger words and thresholds defined in the schema.

### Feature Distributions


| Feature                    | Num. Wines | Prevalence |
| -------------------------- | ---------- | ---------- |
| `black_fruit`              | 785        | 64%        |
| `body_full`                | 755        | 62%        |
| `tannin_grip: firm`        | 614        | 50%        |
| `fruit_ripeness: high`     | 556        | 46%        |
| `fruit_ripeness: moderate` | 554        | 45%        |
| `savory_meaty`             | 513        | 42%        |
| `red_fruit`                | 508        | 42%        |
| `herbal`                   | 431        | 35%        |
| `earthy`                   | 416        | 34%        |
| `oak_heavy`                | 380        | 31%        |
| `baking_spice`             | 358        | 29%        |
| `tannin_grip: soft`        | 355        | 29%        |
| `acidity_notable`          | 292        | 24%        |
| `tannin_grip: moderate`    | 251        | 21%        |
| `elegance_restraint`       | 188        | 15%        |
| `dried_baked_fruit`        | 142        | 12%        |
| `fruit_ripeness: low`      | 110        | 9%         |
| `floral`                   | 90         | 7%         |


The dataset skews ripe: high and moderate ripeness are nearly tied at 46% and 45%, with only 9% low. Half the wines have firm tannins. The most common descriptors (`black_fruit`, `body_full`) reflect the California mainstream, while the rarest (`floral` at 7%, `dried_baked_fruit` at 12%) mark the stylistic extremes.

---

## 3. Finding the Right Number of Styles

### Pipeline

One-hot encode the two ordinal features (creating 6 dummy columns), keep the 12 booleans as 0/1, standardize all 18 columns, and run K-Means for k = 2 through 10.

### Diagnostics

![K-Means Diagnostics: Elbow and Silhouette](data/kmeans_diagnostics.png)


| k     | Inertia    | Silhouette | Inertia drop |
| ----- | ---------- | ---------- | ------------ |
| 2     | 19,281     | 0.123      |              |
| 3     | 17,595     | **0.151**  | 8.7%         |
| 4     | 16,558     | 0.137      | 5.9%         |
| 5     | 15,418     | 0.131      | 6.9%         |
| **6** | **14,498** | **0.138**  | 6.0%         |
| 7     | 13,867     | 0.141      | 4.4%         |
| 8     | 13,171     | 0.144      | 5.0%         |
| 9     | 12,902     | 0.133      | 2.0%         |
| 10    | 12,461     | 0.144      | 3.4%         |


The elbow plot shows steady inertia decline with no dramatic break. The silhouette score is more informative: it peaks at **k=3** (0.151), drops through k=5 (0.131), then recovers in the k=6-8 range (0.138-0.144). The k=3 solution captures the coarsest structure, roughly "ripe and oaky," "moderate and balanced," and "lean and structured."

I chose **k=6**. It recovers most of the silhouette loss from k=5, and each cluster maps to a style that's distinct and recognizable. At k=7-8, clusters start to fragment into near-duplicates (two savory/herbal clusters with overlapping profiles), adding complexity without adding information.

### Silhouette Detail

![Silhouette Plot, k=6](data/silhouette_detail.png)

The per-cluster silhouette plot confirms that all six clusters are coherent. Nearly all samples have positive silhouette coefficients. The mean of 0.138 is modest in absolute terms, but this is expected. Wine style is a continuum, not a set of discrete bins. A silhouette score of 0.5+ would mean wines fall into sharply separated buckets, which would be a surprising (and suspicious) result for sensory data from a single varietal. The clusters are best understood as *regions of the style space* with soft borders, which is how wine styles actually work.

---

## 4. Six Styles of California Cab

![UMAP Projection: 6 Style Clusters](data/umap_clusters.png)

The UMAP projection shows clear spatial separation between clusters, with some overlap at borders consistent with the silhouette analysis. Here are all six styles:


| Style                      | n   | Profile                                                                                                     |
| -------------------------- | --- | ----------------------------------------------------------------------------------------------------------- |
| **Baked Plum & Cocoa**     | 139 | Ultra-ripe, baked plum and blackberry jam, dark chocolate, mixed tannins, low acidity                       |
| **Leather & Cigar**        | 225 | High-ripeness black fruit, firm chewy tannins, full body, leather/tobacco/smoky oak                         |
| **Velvet Cherry Mocha**    | 283 | Cherry-cassis fruit, soft tannins, mocha-vanilla oak, moderate body, less herbal/earthy                     |
| **Cassis & Clove**         | 203 | Black currant and cherry, baking spice, moderate tannins, bright acidity, restrained oak                    |
| **Blackberry & Sage**      | 260 | Moderate-ripeness blackberry, sage/cedar/tobacco, firm tannins, savory and ageworthy                        |
| **Tomato Leaf & Cedar**    | 110 | Low ripeness, herbal/savory/meaty, tart acidity, very little black fruit, firm tannins                      |


### The Walk-Through

---

#### Baked Plum & Cocoa (n=139)

The archetype of ultra-ripe, hedonistic California Cab. Every wine in this cluster carries baked and dried fruit character (fig, raisin, plum compote), layered with dark chocolate and toasty oak. Tannins are mixed, acidity is low, and the overall impression is broad, warm richness. These are wines that prize density and decadence over freshness.


| Metric              | Value                            | vs. Overall    |
| ------------------- | -------------------------------- | -------------- |
| Median price        | $75                              | +$10           |
| Mean points         | 89.7                             | -0.2           |
| Ripeness            | 100% high                        | (overall 46%)  |
| Tannin              | 39% soft, 21% moderate, 40% firm | (mixed)        |
| Dried Baked Fruit   | 100%                             | +88 pp         |
| Acidity Notable     | 13%                              | -11 pp         |
| Earthy              | 23%                              | -11 pp         |
| Black Fruit         | 75%                              | +10 pp         |


> *"A 100% varietal wine, this is an impressive effort, mingling together rich and forward flavors of blackberry cobbler and chocolate around a softly layered yet richly woven core of concentration and power. Decadent, it finishes with a welcoming smoky hint."*
> Stewart 2014 (Napa Valley) / 94 pts, $70

> *"Thick and rich in baked plum and toffee flavors, this is a robust, well-made wine that is integrated, supple and pleasantly direct in focus and flavor."*
> D.R. Stephens 2015 Estate (Napa Valley) / 91 pts, $85

> *"Smooth, ripe, robust and round, this wine circles the bases in full-bodied flavor and build, showing intense black jammy fruit and dark chocolate notes."*
> Ballentine 2014 Pocai Vineyard Estate Grown (Calistoga) / 88 pts, $85

---

#### Leather & Cigar (n=225)

Dense, powerful, and uncompromising: high ripeness meets firm tannins and the fullest body in the set (90%). Black fruit, smoky oak, leather, and tobacco build a brooding wine that's all about weight and power. What separates these from Baked Plum & Cocoa is tannic firmness and a savory edge rather than jamminess.


| Metric               | Value      | vs. Overall   |
| -------------------- | ---------- | ------------- |
| Median price         | $75        | +$10          |
| Mean points          | 89.8       | -0.1          |
| Ripeness             | 100% high  | (overall 46%) |
| Tannin               | 100% firm  | (overall 50%) |
| Full Body            | 90%        | +28 pp        |
| Red Fruit            | 28%        | -13 pp        |
| Acidity Notable      | 13%        | -11 pp        |
| Elegant Restraint    | 5%         | -10 pp        |
| Heavy Oak            | 41%        | +10 pp        |


> *"This is a barrel selection from several sites, the majority of the grapes from Atlas Peak and other high-elevation vineyards. It's a bold, brawny wine that was aged in 100% new French oak, 13% of it double-barreled, for 28 months. While herbal and earthy, it also shows rich blackberry, currant, dark chocolate and tobacco."*
> Black Stallion 2016 Barrel Reserve (Napa Valley) / 94 pts, $98

> *"This is a juicy, earthy wine from a tremendous site, that's firm and thick in tannic structure. Cedar, tobacco and dill complement the bolder swathes of black fruit that's powerfully concentrated and grippy in coconut oak."*
> Conclusion 2014 Stagecoach Vineyard Limited Production (Napa Valley) / 90 pts, $64

> *"Herbal and thick in tannin, this wine possesses a wealth of full-bodied ripeness and oak, with a savory earthy backbone of tree bark, sage and tobacco. The fruit is elusive, more dark and brooding than expressive, with plenty of heat on offer."*
> Whitehall Lane 2015 Mancino Lanciatore (Napa Valley) / 88 pts, $65

---

#### Velvet Cherry Mocha (n=283)

The largest cluster and the approachable center of the California Cab spectrum. Soft tannins are the defining feature (100% soft), paired with cherry and cassis fruit, smooth mocha-vanilla oak, and less herb or earth than most. These are polished, medium-bodied wines that trade ageworthy tannin for immediate drinkability.


| Metric              | Value                  | vs. Overall   |
| ------------------- | ---------------------- | ------------- |
| Median price        | $60                    | -$5           |
| Mean points         | 90.0                   | +0.1          |
| Ripeness            | 60% moderate, 40% high | (mixed)       |
| Tannin              | 100% soft              | (overall 29%) |
| Red Fruit           | 51%                    | +9 pp         |
| Full Body           | 47%                    | -15 pp        |
| Herbal              | 23%                    | -12 pp        |
| Heavy Oak           | 21%                    | -10 pp        |


> *"With 10% Merlot, this is a soft, approachable and nuanced red wine, with elegant layers of red fruit, pencil shavings and cedar. It finishes in a richer note of coffee and oak."*
> Textbook 2016 (Napa Valley) / 88 pts, $29

> *"This is Old World in style, subdued and elegantly layered in dark cherry and plum. Structured and soft in its youth, it contains 5% Petit Verdot and finishes in a nuanced reminder of toasted oak and vanilla."*
> Luna 2016 Winemaker's Reserve (Napa Valley) / 91 pts, $65

> *"This is an approachable, rounded and likable appellation wine, robustly built and shy in fruit, with soft, smooth layers of clove, red cherry and plum."*
> Sojourn 2015 (Oakville) / 90 pts, $69

---

#### Cassis & Clove (n=203)

The balance cluster. Moderate tannins (100%), bright acidity, and the highest baking spice prevalence in the set create a profile that's full-bodied but lifted. Black currant and cherry with cinnamon, clove, and pepper. These wines also show the most restraint in oak (22%) and notable floral character (13%, nearly twice the overall average).


| Metric               | Value                  | vs. Overall   |
| -------------------- | ---------------------- | ------------- |
| Median price         | $65                    | =             |
| Mean points          | 90.3                   | +0.4          |
| Ripeness             | 61% moderate, 39% high | (mixed)       |
| Tannin               | 100% moderate          | (overall 21%) |
| Baking Spice         | 39%                    | +10 pp        |
| Acidity Notable      | 34%                    | +10 pp        |
| Black Fruit          | 74%                    | +10 pp        |
| Heavy Oak            | 22%                    | -10 pp        |
| Floral               | 13%                    | +6 pp         |


> *"Beautifully floral, this wine sings with red cherry and cassis notes and bright acidity. Beneath its facade of freshness and perfume lies a weighty foundation of toasted oak, forest floor, clove and dark chocolate flavors. Balanced and full-bodied, it shows the dustiness of the appellation in a measured, elegant way."*
> Elyse 2013 Morisoli Vineyard (Rutherford) / 94 pts, $80

> *"Perfumed lavender opens the way to a softly layered, structured wine that's medium bodied and restrained in tone. Cassis and red cherry are matched by bright, lingering acidity that provides a welcome succulence throughout."*
> Smoking Gun 2014 (Napa Valley) / 91 pts, $50

> *"This wine benefits from additions of 19% Malbec, 5% Petit Verdot and 1% Merlot, the floral nuances of these varieties providing layered fruitiness and subtle texture. Cinnamon, vanilla and raspberry flavors take on a tart, herbal personality as the medium-bodied wine opens in the glass."*
> Von Strasser 2013 (Diamond Mountain District) / 87 pts, $50

---

#### Blackberry & Sage (n=260)

The structured, savory style. Moderate ripeness with firm tannins creates a frame built on cedar, sage, tobacco, and earth rather than fruit sweetness. Where Leather & Cigar gets its character from ripe power, this cluster leans on savory complexity at a lower intensity. These are the Cabs that reward patience.


| Metric               | Value         | vs. Overall   |
| -------------------- | ------------- | ------------- |
| Median price         | $65           | =             |
| Mean points          | 89.9          | =             |
| Ripeness             | 100% moderate | (overall 45%) |
| Tannin               | 100% firm     | (overall 50%) |
| Herbal               | 43%           | +7 pp         |
| Heavy Oak            | 39%           | +8 pp         |
| Earthy               | 39%           | +5 pp         |
| Savory / Meaty       | 46%           | +4 pp         |


> *"A 100% varietal wine, this is brawny in tannin and big in oak, yet completely beguiling in an underlying delicacy of refined power. Chalky texture that traffics in tobacco and leather overlays elusive fruit and persistent earthiness, a mix of blueberry and blackberry bramble and mountain sage."*
> Hall 2014 Eighteen Seventy-Three (Napa Valley) / 95 pts, $80

> *"Herbal, dusty and oaky on the nose, this wine is sourced from such impressive vineyard sites as Bosche Vineyard and Wood Ranch, and employs small amounts of Merlot, Petit Verdot and Cabernet Franc. Black currant, dark cherry and clove flavors dominate in this classic, medium-bodied wine with firm tannin and bright acidity."*
> Freemark Abbey 2013 (Rutherford) / 91 pts, $70

> *"Classic and restrained, with herbal components and a firm tannic backbone, this is a finely made wine at a respectable price that's easy to enjoy and share. Savory currant, leather and oak define it best."*
> Robert Mondavi 2014 (Napa Valley) / 88 pts, $28

---

#### Tomato Leaf & Cedar (n=110)

Sits at the European end of the California Cab spectrum. Low ripeness (every wine in this cluster is in the "low" ripeness tier), very little black fruit (14% vs. 64% overall), and the highest herbal, savory, and acidity marks in the set. Tasted blind, many of these could pass for Left Bank Bordeaux.


| Metric            | Value                            | vs. Overall  |
| ----------------- | -------------------------------- | ------------ |
| Median price      | $65                              | =            |
| Mean points       | 89.0                             | -0.9         |
| Ripeness          | 100% low                         | (overall 9%) |
| Tannin            | 66% firm, 17% moderate, 16% soft | (skews firm) |
| Herbal            | 56%                              | +21 pp       |
| Acidity Notable   | 47%                              | +23 pp       |
| Savory / Meaty    | 58%                              | +16 pp       |
| Black Fruit       | 14%                              | -51 pp       |
| Full Body         | 45%                              | -17 pp       |


> *"Herbal in tobacco leaf and cedar, this is a medium-bodied, restrained and elegant wine, structured in robust tannin and mouthfeel with plenty of underlying acidity to keep it fresh and food-friendly."*
> Textbook 2013 Mise en Place (Oakville) / 90 pts, $65

> *"This is an herbaceous and thickly dense wine from the famous site, a study in mountain forest, sage and savory tobacco. The fruit is red and tart, integrating well within the wine's balance of power and grace."*
> Tin Barn 2016 Pickberry Vineyard (Sonoma Valley) / 88 pts, $38

> *"This 100% varietal wine is decidedly savory and herbal, a full-bodied expression of tomato leaf and tobacco, bursting with mushroom and forest floor notes. Leather and black pepper flavors enter the fray midway through, carried forward by firm tannins and fresh, lingering acidity."*
> Lobo 2014 Wulff Vineyards (Napa Valley) / 90 pts, $64

---

## 5. Methodology Notes

### Single-Reviewer Design

Restricting to Virginie Boone's reviews eliminates reviewer-voice confounds. The tradeoff is a smaller dataset (1,220 vs. the full Wine Enthusiast corpus) and results that reflect one critic's vocabulary and palate. But within-reviewer variation is entirely about the wine, not about who's writing.

### Structured Features vs. Embeddings

Extracting 14 domain-grounded features (rather than using text embeddings) makes the clusters directly interpretable. You can look at a feature profile and understand why a wine landed in a given cluster. Embeddings would capture richer signal (sentence rhythm, co-occurrence patterns, vocabulary nuance) but would also recapture the voice confounds that motivated this design. The structured approach trades expressiveness for transparency.

### K-Means Limitations

K-Means isn't a perfect fit here. It works best when clusters are round and similarly spread out, and wine styles probably aren't. Alternatives like HDBSCAN can discover clusters without specifying how many to look for, but they tend to be conservative: many wines end up unassigned or with probabilistic membership rather than a clean label. For this project, every wine belonging to exactly one nameable cluster matters more than statistical elegance. The silhouette analysis and UMAP visualization confirm the clusters are reasonable despite K-Means' assumptions.

### LLM-Generated Cluster Names

Cluster names were generated by GPT-5.4, given each cluster's feature profile and up to 100 prototypical reviews (those closest to the centroid in feature space). The names are evocative shorthand, not formal taxonomy. They're designed to communicate the style quickly for a general audience.

### Generalizability

This pipeline generalizes to any varietal, region, or reviewer with enough reviews to cluster. The extraction schema would need to be adapted (a Pinot Noir schema would swap `oak_heavy` for something about whole-cluster fermentation; a Riesling schema would foreground sweetness levels), but the architecture (LLM extraction, structured features, K-Means, naming) is varietal-agnostic.

---

## 6. Pipeline

Six scripts, run in sequence. Each is standalone and writes its outputs to `data/`.


| Step | Script               | Input                                                                                    | Output                                                                                      |
| ---- | -------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| 0    | `0_preprocessing.py` | `data/winemag-data-2017-2020.csv`                                                        | `data/wine_data.parquet`                                                                    |
| 1    | `1_extract.py`       | `data/wine_data.parquet` + `config/extraction_schema.json`                               | `data/wine_features.parquet`                                                                |
| 2    | `2_cluster.py`       | `data/wine_data.parquet` + `data/wine_features.parquet`                                  | `data/cluster_results.parquet`, `data/kmeans_diagnostics.png`, `data/silhouette_detail.png` |
| 3    | `3_name_clusters.py` | `data/cluster_results.parquet` + `data/wine_features.parquet` + `data/wine_data.parquet`  | `data/cluster_names.json`                                                                   |
| 4    | `4_visualize.py`     | `data/cluster_results.parquet` + `data/cluster_names.json`                                | `data/umap_clusters.png`                                                                    |
| 5    | `5_report_data.py`   | `data/wine_data.parquet` + `data/wine_features.parquet` + `data/cluster_results.parquet` + `data/cluster_names.json` | `data/report_data.json`                                                                     |
