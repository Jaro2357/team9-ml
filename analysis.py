"""analysis.py - exploring the data and the statistical tests (Janek).

Every function takes the clean table from load_data() (tools.py).
app.py calls these functions in section 3 "What the data shows".
"""
import matplotlib.pyplot as plt
from scipy import stats


def describe_stats(data):
    """Mean, std, median (50%)... of the main columns."""
    return data[["price_m2", "total_cost", "m2"]].describe().round(1)


def stats_by_district(data):
    """Price per m² in each district. We also show the median,
    because one luxury flat can change the mean a lot."""
    table = data.groupby("district")["price_m2"].agg(["count", "mean", "median", "std"])
    return table.sort_values("median").round(1)


def chart_cost_vs_m2(data):
    """Chart 1: size of the flat vs the total monthly cost (rent + czynsz + utilities)."""
    fig, ax = plt.subplots()
    ax.scatter(data["m2"], data["total_cost"], alpha=0.5)
    ax.set_xlabel("Size (m²)")
    ax.set_ylabel("Total monthly cost (PLN)")
    ax.set_title("Total monthly cost vs size")
    return fig


def chart_price_by_district(data):
    """Chart 2: price per m² in each district, from the cheapest to the most expensive."""
    order = data.groupby("district")["price_m2"].median().sort_values().index
    fig, ax = plt.subplots()
    ax.boxplot([data[data["district"] == d]["price_m2"] for d in order])
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_xlabel("District")
    ax.set_ylabel("Price per m² (PLN)")
    ax.set_title("Price per m² by district")
    fig.tight_layout()
    return fig


def chart_one_district(data, district):
    """Chart 3 (changes with the selectbox in app.py): size vs price per m² in one district."""
    one = data[data["district"] == district]
    fig, ax = plt.subplots()
    ax.scatter(one["m2"], one["price_m2"], alpha=0.7)
    ax.set_xlabel("Size (m²)")
    ax.set_ylabel("Price per m² (PLN)")
    ax.set_title(f"{district}: price per m² vs size")
    return fig


def anova_districts(data):
    """ANOVA - is the price per m² different in different districts?"""
    groups = [data[data["district"] == d]["price_m2"] for d in data["district"].unique()]
    result = stats.f_oneway(*groups)
    if result.pvalue < 0.05:
        sentence = "The price per m² is different in different districts, so the district matters."
    else:
        sentence = "We cannot say that the price per m² is different in different districts."
    return {"H0": "The mean price per m² is the same in every district.",
            "p": result.pvalue,
            "sentence": sentence}


def ttest_metro(data):
    """t-test - metro within 10 min vs no metro.
    We only use districts where at least one flat in our data is near the metro.
    In the other districts there is no metro at all, so comparing them would
    partly measure the difference between districts, not the metro."""
    metro_districts = data[data["metro"] == 1]["district"].unique()
    data = data[data["district"].isin(metro_districts)]

    metro = data[data["metro"] == 1]["price_m2"]
    no_metro = data[data["metro"] == 0]["price_m2"]
    result = stats.ttest_ind(metro, no_metro)
    if result.pvalue < 0.05:
        sentence = (f"In districts with a metro, flats near it cost more per m² "
                    f"({metro.mean():.0f} vs {no_metro.mean():.0f} PLN).")
    else:
        sentence = (f"In districts with a metro, we cannot say that flats near it cost more per m² "
                    f"({metro.mean():.0f} vs {no_metro.mean():.0f} PLN).")
    return {"H0": "In districts with a metro, the mean price per m² is the same with and without the metro within 10 min.",
            "p": result.pvalue,
            "sentence": sentence}
