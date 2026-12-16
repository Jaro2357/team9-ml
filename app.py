"""app.py - our website (Wiktor).

The six sections are the six parts of our 10-minute presentation, from top to bottom.
Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import streamlit as st

from tools import load_data, load_raw
from analysis import (describe_stats, stats_by_district, chart_cost_vs_m2,
                      chart_price_by_district, chart_one_district,
                      anova_districts, ttest_metro)
from models import (fit_models, score_table, feature_impact, linear_coefficients,
                    predict_price_m2, predict_cost, most_m2_for_budget)

st.set_page_config(page_title="Renting a flat in Warsaw", page_icon="🏠")


@st.cache_data                     # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                 # train the models ONCE (they don't change between clicks)
def get_models():
    return fit_models(get_data())


data = get_data()
bundle = get_models()              # Jarek's models: baseline, linear regression, random forest

st.title("Renting a flat in Warsaw: what drives the price per m²?")
st.caption("Final project · Introduction to Python and ML · Team 9: Wiktor, Janek, Jarek")

# ---------------------------------------------------------------- 1. the question (Wiktor, 1 min)
st.header("1. Our question")
st.markdown("""
**Question:** which feature has the biggest impact on the rent price per m² of a flat in Warsaw?
We compare the district, size, number of rooms, floor, building age, building type, the metro and extras like a balcony or parking.

**What we expected** (our hypothesis, written in the README on 11.12, before we collected any data):
- the district matters most: central districts are the most expensive per m², Białołęka the cheapest
- flats within a 10 minute walk of the metro cost more per m²
- bigger flats cost more in total but less per m²
- newer buildings cost more per m², while the floor and extras matter only a little
""")

# ---------------------------------------------------------------- 2. the data (Wiktor, 2 min)
st.header("2. Our data")
raw = load_raw()
st.markdown(f"""
We copied **{len(raw)} rental offers** by hand from otodom.pl on 9.12.2026: 30 per district in 9 districts,
only whole furnished flats, newest offers first, no promoted offers. After cleaning, **{len(data)} offers** are left.

What we had to clean (all of it is in `load_data()` in tools.py):
- **duplicates:** 3 flats were posted twice by different agencies (same district, size, rooms, floor and rent)
- **a wrong value:** one landlord typed the czynsz as 3 700 zł, the same as the rent
- **missing information:** otodom shows "brak informacji" for many elevators, and we wrote it down as "no".
  Polish building law requires an elevator in taller blocks, so for 17 buildings we changed it to "yes"
- **not a flat:** one offer was an office, so we removed it before uploading the data
- **new columns:** total monthly cost = rent + czynsz + utilities, price per m² = total cost / m²
""")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (Janek, 2 min)
st.header("3. What the data shows")
st.dataframe(describe_stats(data))            # mean, std, median (50%)...
st.markdown("Price per m² in each district (sorted by the median, because a few luxury flats pull the mean up):")
st.dataframe(stats_by_district(data))

st.pyplot(chart_cost_vs_m2(data))
st.pyplot(chart_price_by_district(data))

district = st.selectbox("Choose a district", sorted(data["district"].unique()))   # the chart that changes with a widget
st.pyplot(chart_one_district(data, district))

for test_name, result in [("ANOVA (districts)", anova_districts(data)),
                          ("t-test (metro within 10 min)", ttest_metro(data))]:
    st.markdown(f"""
**{test_name}.** H₀: {result["H0"]} p-value = **{result["p"]:.3g}**.
{result["sentence"]}
""")

# ---------------------------------------------------------------- 4. our model (Jarek, 2 min)
st.header("4. Our model")
st.markdown("""
We predict the **price per m²**. The models never see the rent, czynsz or total cost, because those columns *are* the answer.
All models use the same split: 80% of the offers for training, 20% hidden until we measure the error.
The metric is **MAE**: on average, how many PLN per m² the prediction misses by. We also show it as a monthly bill in PLN.
""")
st.dataframe(score_table(bundle))
st.markdown(f"""
The baseline always guesses the average price per m², so a model is only useful if it beats it.
Our best model is the **{bundle["best_name"]}**.
""")

st.subheader("Which feature matters most?")
st.markdown("How much of the forest's prediction comes from each feature (the shares add up to 1):")
st.dataframe(feature_impact(bundle))
with st.expander("Linear regression: PLN per m² added by each feature"):
    st.markdown(f"District rows are compared with **{bundle['reference_district']}**, the district that has no column of its own.")
    st.dataframe(linear_coefficients(bundle))

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")          # made by keras_part.ipynb on Jarek's computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    col1, col2, col3 = st.columns(3)
    col1.metric("Keras network: MAE per m²", keras_results["keras_test_mae_per_m2"])
    col2.metric("Random forest: MAE per m²", keras_results["forest_test_mae_per_m2"])
    col3.metric("Linear regression: MAE per m²", keras_results["linear_test_mae_per_m2"])
    st.image("results/keras_learning_curve.png")
    st.markdown(keras_results["summary"])
else:
    st.warning("No Keras results yet: run keras_part.ipynb.")

# ---------------------------------------------------------------- 5. try it yourself (Jarek, 1.5 min)
st.header("5. Try it yourself")
st.markdown("Choose a district and a size. Everything else stays at a typical flat from our data, so only your two choices change the price.")
my_district = st.selectbox("District", bundle["districts"], key="try_district")
my_m2 = st.slider("Size (m²)", 15, 140, 50)
col1, col2 = st.columns(2)
col1.metric("Expected price per m²", f"{predict_price_m2(bundle, my_district, my_m2):.0f} PLN")
col2.metric("Expected monthly cost", f"{predict_cost(bundle, my_district, my_m2):,.0f} PLN".replace(",", " "))

budget = st.number_input("My monthly budget (PLN)", min_value=1000, max_value=20000, value=3500, step=100)
st.markdown(f"Where do I get the most m² for {budget:.0f} PLN a month?")
st.dataframe(most_m2_for_budget(bundle, budget=budget))

# ---------------------------------------------------------------- 6. is our result real? (Janek, 1.5 min)
st.header("6. Is our result real?")
st.markdown("""
- **Limitations of our data:** we only know what the landlord wrote on otodom. The metro is the best example:
  not everyone mentions in the offer that the flat is close to a metro station, so our metro column misses some flats.
  The offers can also simply be wrong: one landlord typed the czynsz as high as the rent, and one building is listed
  as built in 1768. On top of that, we could only collect about 30 offers per district, which is too few to make
  general statements about the whole of Warsaw.
- **Limitations of our model:** about 200 offers is very little for training. The random forest and the Keras network
  fit the training offers better than the hidden ones, so they memorise a little.
- **What surprised us:** how many offers there were, even though December is not the main season for looking for a flat.
- **What the AI got wrong (and how we noticed):** an AI check of our data said one flat (line 48) was probably not
  furnished, because the offer didn't list "meble". We checked the offer ourselves and the flat is furnished.
- **With more time we would:** collect more offers and add olx as well (it has its own limitations, for example
  less structured offers), so that our results say more about the whole city.
""")
