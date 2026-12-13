"""tools.py - reading and cleaning our data (part C).

load_data() is used by app.py and keras_part.ipynb, so every part of the project
works on the same clean table.
"""
import pandas as pd

RAW_FILE = "data/warszawa_wynajem_2026-12-09.csv"     # the raw file, exactly as we collected it
YES_NO_COLUMNS = ["balcony", "parking", "elevator", "metro_within_10_min"]


def load_raw():
    """Read the raw CSV without changing anything."""
    # Polish Excel saves CSV files with ";" between the columns, not ","
    return pd.read_csv(RAW_FILE, sep=";")


def load_data():
    """Read the raw data, clean it and return one clean table."""
    data = load_raw()

    # 1. Missing values: we skipped offers without czynsz while collecting,
    #    but we still remove any row with an empty cell, just in case
    data = data.dropna()

    # 2. Types: "yes"/"no" -> 1/0, because the models only understand numbers
    for column in YES_NO_COLUMNS:
        data[column] = (data[column] == "yes").astype(int)
    data = data.rename(columns={"metro_within_10_min": "metro"})

    # 3. Elevator by law: on otodom "brak informacji" (no information) was written down as "no".
    #    Polish building law requires an elevator in taller blocks of flats, so there we know it's "yes".
    #    building_floors on otodom doesn't count the ground floor, so 4 floors = 5 storeys.
    #    - built 2000 or later (rules from 1997 and 2002): ground floor + 4 or more floors -> elevator
    #    - older blocks (PRL rules): more than 5 storeys, so ground floor + 5 or more floors -> elevator.
    #      Old kamienice were built before these rules, so we don't touch them
    new_rules = (data["building_year"] >= 2000) & (data["building_floors"] >= 4)
    old_rules = (data["building_year"] < 2000) & (data["building_floors"] >= 5) & (data["building_type"] != "kamienica")
    data.loc[new_rules | old_rules, "elevator"] = 1

    # 4. Duplicates: the same flat posted twice by different agencies.
    #    Same district, size, rooms, floor and rent = the same flat, so we keep only the first one.
    #    In our raw file this removes 3 rows (lines 108, 146 and 177 repeat lines 95, 129 and 157)
    data = data.drop_duplicates(subset=["district", "m2", "rooms", "floor", "rent"], keep="first")

    # 5. Wrong values: the czynsz can't be as high as the rent itself.
    #    Line 118 has czynsz = rent = 3700 zł, a typo made by the landlord, so we remove that row
    data = data[data["czynsz"] < data["rent"]]

    # 6. Columns with the same value in every row tell us nothing, so we drop them:
    #    we only collected furnished flats, and all our offers came from otodom
    data = data.drop(columns=["furnished", "source_site"])

    # 7. New columns
    data["total_cost"] = data["rent"] + data["czynsz"] + data["utilities"]   # what the tenant really pays per month
    data["price_m2"] = data["total_cost"] / data["m2"]                       # our target: total cost per m²
    data["building_age"] = 2026 - data["building_year"]                      # age is easier to read than the year

    # 8. Outliers: we don't delete them (a luxury flat is still a real offer),
    #    we only mark them with the 1.5 x IQR rule, so the charts and the model can show them or leave them out
    q1 = data["price_m2"].quantile(0.25)
    q3 = data["price_m2"].quantile(0.75)
    iqr = q3 - q1
    too_cheap = data["price_m2"] < q1 - 1.5 * iqr
    too_expensive = data["price_m2"] > q3 + 1.5 * iqr
    data["outlier"] = (too_cheap | too_expensive).astype(int)

    return data.reset_index(drop=True)     # number the rows 0, 1, 2... again after removing some
