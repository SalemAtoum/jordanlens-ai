# Dataset and Methods

## Processed dataset

The dashboard's core review dataset contains **995 records** and **6 destinations**. All rows in the supplied `source` column are marked `Tripadvisor`.

| Destination | Review records |
|---|---:|
| Jerash | 248 |
| Wadi Rum | 151 |
| Aqaba | 151 |
| Dead Sea | 150 |
| Petra | 149 |
| Amman | 146 |

## Sentiment labels

The supplied labels are fully determined by the `rating` field:

| Rating | Label | Records |
|---:|---|---:|
| 1 | Negative | 42 |
| 2 | Negative | 39 |
| 3 | Neutral | 76 |
| 4 | Positive | 178 |
| 5 | Positive | 660 |

The overall distribution is:

| Label | Records | Share |
|---|---:|---:|
| Positive | 838 | 84.2% |
| Negative | 81 | 8.1% |
| Neutral | 76 | 7.6% |

Because labels are rating-derived, model results measure agreement with the rating-to-sentiment mapping, not necessarily agreement with independent human sentiment annotations.

## DistilBERT experiment

The notebook uses `distilbert-base-uncased` with three labels: negative, neutral, and positive. It creates a stratified 80/20 train/test split and upsamples only the training split to equalise the class counts. The notebook specifies three training epochs and a learning rate of 2e-5.

No fine-tuned model weights are included in this repository. The web app consumes the saved test predictions CSV; it does not execute the model.

## Aspect-Based Sentiment Analysis approach

The ABSA notebook:

1. Splits each review into sentences with NLTK.
2. Detects aspects using a manually maintained keyword dictionary.
3. Scores each detected sentence using VADER compound sentiment.
4. Assigns positive at compound >= 0.05, negative at compound <= -0.05, and neutral otherwise.

The eight aspects are Transportation, Prices, Hospitality, Cleanliness, Safety, Food, Crowds, and Attractions. The provided ABSA output contains 2,054 aspect-sentence rows.

| Aspect | Matches |
|---|---:|
| Attractions | 1173 |
| Hospitality | 363 |
| Food | 146 |
| Transportation | 144 |
| Prices | 98 |
| Crowds | 58 |
| Safety | 39 |
| Cleanliness | 33 |

This is a rule-based baseline, not a learned aspect extractor. A sentence may match more than one aspect; the number of aspect-sentence rows is therefore not the number of unique reviews.

## Data provenance and excluded files

- The processed dataset records `Tripadvisor` as its source, but the supplied archive does not document source URLs, collection dates, or redistribution permissions. Confirm usage rights before making review text public.
- The separate `tripadvisor_hotel_reviews.csv` file contains a general hotel-review corpus and is not referenced by the included Jordan-specific training notebook or Flask API; it has been excluded from this focused package.
- `jordan_manual_reviews.xlsx` contains a separate set of 74 manual records and overlaps with 21 exact review texts in the 995-row processed dataset. It is not part of the included training/API flow and has been excluded to avoid duplicate and provenance ambiguity.
- The old `Untitled3.ipynb` references a missing `final_research_dataset_v2 (1).csv`, so it is excluded from the reproducible main workflow.

Keep the repository private until the rights and provenance of the review text have been checked.
