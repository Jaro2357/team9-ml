# Renting a flat in Warsaw: what drives the price per m²?

Final project for Introduction to Python and Machine Learning (Kozminski University), team 9.

## Question

Which feature has the biggest impact on the rent price per m² of a flat in Warsaw?

We compare the district, size (m²), number of rooms, floor, building year, building type, walking time to the metro and the extras listed in the offer (balcony, parking, elevator and so on).

## Hypothesis

Written on 10.12.2026, before collecting any data.

- The district has the biggest impact on the price per m². Central districts (Śródmieście, Mokotów, Wola) will be the most expensive per m², and outer districts like Białołęka the cheapest.
- Flats within a 10 minute walk of the metro cost more per m² than flats further away, even inside the same district.
- Bigger flats cost more in total but less per m².
- Flats in newer buildings cost more per m² than flats in older ones.
- The floor and extras like a balcony or an elevator have only a small effect.

## Data plan

**Source.** Rental offers copied by hand from otodom.pl, olx.pl and gratka.pl. We don't use a scraper. If the same flat is posted on more than one site, we keep it once. *Update 14.12: in the end all offers come from otodom.pl. It had more than enough offers in every district, and one site means one format for every row.*

**Districts.** 9 districts, 3 per person, at least 20 offers per district (about 180 in total). If the results are unclear, we collect up to 30 per district. *Update 14.12: we collected 30 per district (270 offers) and removed one office listing that didn't match our criteria, so the raw file `data/warszawa_wynajem_2026-12-09.csv` has 269 offers.*

| Person | Districts |
|---|---|
| Wiktor | Śródmieście, Ursynów, Białołęka |
| Janek | Mokotów, Bemowo, Wilanów |
| Jarek | Wola, Praga-Południe, Ochota |

**How we pick offers.**
- Newest offers first; we skip promoted offers
- Whole flats only, furnished and ready to move in ("stan do zamieszkania")
- We skip rooms, short-term lets, and offers without m² or without czynsz

**Price.** Total monthly cost = rent + czynsz + utilities (media) when the offer gives an amount. Price per m² = total monthly cost / m².

**Metro within 10 minutes.** We check it in this order:
1. The walking time written in the offer
2. The nearest stop shown on otodom
3. Google Maps walking time from the address
4. If there is no exact address, the centre of the approximate location circle on the map

**Columns.** We record everything otodom shows: rent, czynsz, utilities, m², rooms, floor (as "3/5" when the total floors are given), building year ("unknown" if missing), building type, furnished, balcony, parking, elevator, district, metro within 10 minutes, source site, link to the offer and date collected.

**When.** Data collection runs from 10.12 to 12.12.2026.

## Who does what

- **Wiktor:** data collection rules, the shared data sheet, cleaning (`load_data()` in `tools.py`), this README, the website (`app.py`) and deployment
- **Janek:** exploring the data: descriptive statistics, charts, ANOVA and t-test
- **Jarek:** the repository, the models (linear regression, a second model, the baseline), "Try it yourself" and the Keras network (`keras_part.ipynb`)
- **Everyone:** collects at least 60 offers (20 from each of their 3 districts)
