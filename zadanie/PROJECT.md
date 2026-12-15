# Final project: Introduction to Python and Machine Learning

Work in teams of 3. Your topic is drawn at random. You present your own website in the final class.

In this course you have used Python, pandas, charts, statistical tests, machine learning and neural networks, and you have built pages for the class website. In the final project you put all of it together, on your own website: your own GitHub repository and your own Streamlit app.

**Presentation:** 10 minutes per team, then 5 minutes of questions from me. All three of you present, and each of you must be able to explain every line of the code.

## 1. The rules in short

| | |
|---|---|
| **Team** | 3 students. You choose your team yourselves on Blackboard (Groups → Final project teams) by **8.12, 23:59**. Students without a team after the deadline are put into the free places at random. The whole team has the same grade for the project; the questions part is graded for each of you separately. |
| **Topic** | Drawn at random from the 15 topics below, in class. You cannot swap topics. |
| **Where** | A public GitHub repository owned by one member, with the other two added as collaborators. Your app runs on Streamlit Community Cloud (free). |
| **AI tools** | Allowed (Copilot, ChatGPT, Claude...). You must understand and explain every line. "The AI wrote it" is not an answer in the questions part. |
| **Hand in** | On Blackboard (one submission per team): the link to your repository + the link to your website, by **20.12, 23:59**. |

All topics are equal. Every topic needs the same 9 parts (section 2), and in every topic getting the data takes about one afternoon of team work (~3 hours): copying data by hand, taking photos, running an experiment together, or downloading and cleaning a messy file. No topic needs measuring over days or weeks.

**Why this is not a "one-prompt" project.** Most topics need data that you collect yourselves or a real file that needs cleaning. A chatbot cannot do that for you. You will also make decisions (which test? which model? which threshold?) and in the questions part I will ask why.

## 2. What every project must have (all topics)

Your topic description (section 6) tells you what to study. Every project must also have these 9 parts:

| Part | Name | Minimum |
|------|------|---------|
| **A** | A question and your guess | In **README.md**: your question and what you expect to find (your hypothesis), written **before** you analyse the data. GitHub saves the date of every change, so I can see when you wrote it. Also: who did what. |
| **B** | Data | At least the number of rows given in your topic. Saved as a `.csv` in the folder `data/` of your repository. The README says where the data comes from and how you collected it. |
| **C** | Cleaning | A function `load_data()` in a separate file **`tools.py`** that reads the raw data and cleans it (missing values, types, wrong values, new columns). Comment what each step does. |
| **D** | Exploring | At least 3 charts with titles and axis labels, plus descriptive statistics (mean, median, standard deviation...). One chart must change with a widget (slider, selectbox...). |
| **E** | A statistical test | At least one test from the course (t-test, chi-square, ANOVA, correlation, regression). Write H₀, the p-value and what it means for your question in one plain sentence. |
| **F** | A model | At least one ML model (linear/logistic regression, SVM, a neural network...), a train/test split, a baseline (`DummyClassifier` / `DummyRegressor`) and a metric that you can explain. |
| **G** | Try it yourself | A widget where the visitor enters their own values and gets a prediction from your model. |
| **H** | Is our result real? | Limitations of your data and your model, one thing that surprised you, and one thing the AI got wrong (and how you noticed). |
| **I** | A Keras network | In the notebook **`keras_part.ipynb`** (classes 11–13): a Keras network (the type is given in your topic), trained on the **same** train/test split as your model from part F. A learning curve: training loss as dots, validation loss as a line, on one chart. The test score of the network compared with your best scikit-learn model — which is better, and why? The notebook saves the chart and the scores to the folder `results/`, and your website shows them (the website does not train or load the network). Save the network as `results/keras_model.keras`. |

### Part I in more detail

TensorFlow is too big for the free Streamlit server, so the Keras network lives **in your notebook, not on the website**. Install it on your computer once: `pip install tensorflow`. If it does not install or does not start (on some Windows computers: "An Application Control policy has blocked this file" or a long path error), use Google Colab — TensorFlow is already there; the first cell of the template explains how.

Start from the template `keras_part.ipynb`: it already saves `results/keras_learning_curve.png` and `results/keras_results.json`, and `app_template.py` already shows them. **Do not** put `tensorflow` in `requirements.txt`. In the questions part I may ask you to open the notebook and change the network (more neurons, more epochs, Dropout...) — so make sure it runs from top to bottom.

**Privacy:** your website is public. Use first names only. Never publish faces in photos or anything else that identifies another person.

## 3. Your own website: step by step

You did this already in class, but on the class repository. Now the repository is yours: no forks, no pull requests.

1. **GitHub:** one member creates a new public repository (e.g. `alk-final-rent-warsaw`), ticks *Add a README file*. Settings → Collaborators → Add people → the other two members. They accept the invitation (by e-mail). Now all three of you can change the files.

2. **Files** (on your computer, in one folder) — start from the template files on Blackboard (`app_template.py`, `tools.py`, `keras_part.ipynb`, `requirements.txt`):

   | File | Role |
   |------|------|
   | `app.py` | your website (start from `app_template.py`) |
   | `tools.py` | `load_data()` and your other functions |
   | `keras_part.ipynb` | part I: your Keras network (runs on your computer only) |
   | `requirements.txt` | one package per line: streamlit, pandas, numpy, scikit-learn, scipy, matplotlib, pillow (**NOT** tensorflow) |
   | `README.md` | question, hypothesis, data source, who did what |
   | `data/` | your `.csv` (and photos, if your topic has them — small, max 64×64 pixels) |
   | `results/` | made by `keras_part.ipynb`: `keras_learning_curve.png`, `keras_results.json`, `keras_model.keras` |

3. **Test locally:** `streamlit run app.py` in the terminal. Fix every error here, not on the server.

4. **Upload:** in GitHub Add file → Upload files (easiest), or GitHub Desktop / the Source Control tab in VS Code (better: you learn how programmers really work). Upload often: every upload is a "commit", and your commit history is part of your grade.

5. **Deploy:** go to [share.streamlit.io](https://share.streamlit.io) → Sign in with GitHub → Create app → choose your repository, branch `main`, file `app.py` → Advanced settings: Python 3.12 → Deploy. You can choose the address, e.g. `rent-warsaw.streamlit.app`.

6. **Check:** open the address in a private browser window (not logged in). If it works there, it works for everybody.

7. **Before the presentation:** free apps fall asleep after a few days without visitors. Open your website **10 minutes before the class** and click "Yes, get this app back up" if needed. Plan B: have the repository on a laptop and run it locally.

**Typical problems:**

- `ModuleNotFoundError` on the server → the package is missing in `requirements.txt` (note: the package `sklearn` is called `scikit-learn` there).
- `FileNotFoundError` → the file is not on GitHub, or the path/letter size is different (`Data/` ≠ `data/` on the server).
- The app is slow → put the training in a function with `@st.cache_resource`, as in classes 9+10.

## 4. Timeline

| When | What | Check |
|------|------|-------|
| **8.12, 23:59** | teams of 3 on Blackboard | Blackboard groups |
| **[DRAW DATE — in class]** | topics drawn at random | |
| **draw + 3 days** | repository created, all members have access, `README.md` with your question, hypothesis and data plan | I can see it on GitHub |
| **draw + 1 week** | data collected and on GitHub | `data/` is on GitHub |
| **draw + 2 weeks** | cleaning, charts, test, model and Keras notebook working locally | `results/` is on GitHub |
| **20.12, 23:59** | website online, links on Blackboard | the link works in a private window |
| **Final class: 22.12** | 10 min presentation + 5 min questions | |

Every member must upload to GitHub: I expect at least **3 commits from each member**, spread over the project, not all on the last night.

## 5. The presentation (10 minutes, all three speak)

Present from your website, top to bottom. No slides needed — the website is the presentation. Split it so that each member speaks about 3 minutes.

| Minutes | Section on your page | What you say |
|---------|----------------------|--------------|
| 0:00–1:00 | 1. Our question | the question, why it is interesting, your hypothesis (what you expected) |
| 1:00–3:00 | 2. Our data | where it comes from, how you collected it, how many rows, what you had to clean (show 1–2 problems you found) |
| 3:00–5:00 | 3. What the data shows | the charts and the statistical test: H₀, p-value, the answer in one plain sentence |
| 5:00–7:00 | 4. Our model | which model and why, the baseline, the metric, what it means in practice; your Keras network: its learning curve and whether it beat the scikit-learn model |
| 7:00–8:30 | 5. Try it yourself | a live demo: change a value and explain why the prediction changed |
| 8:30–10:00 | 6. Is our result real? | limitations, the surprise, what the AI got wrong, what you would do with more time |

### The questions (5 minutes)

I will open your code on GitHub and ask each of you. Typical questions:

- "Show me where you split the data. Why this `test_size`? What would change if you used 0.5?"
- "What does this line do?" (any line in `tools.py` or `app.py`)
- "Change this value live (e.g. remove the scaling, change the threshold). What happens and why?"
- "What is your baseline? Why is it important?" / "What does your p-value mean for your question?"
- "Open `keras_part.ipynb`: what does this layer do? Why this loss / this activation in the last layer? Is your network overfitting — how can you see it on your learning curve?"
- "Explain the part a teammate wrote." (yes, I will ask you about your teammates' parts)

## 6. The 15 topics

Each topic gives you a question, the data, the steps, the minimum and the type of Keras network for part I. Everything else is your decision — and your decisions are what I will ask about.

### The Keras networks in short

The last layer and the loss decide what the network does:

| Your task | Last layer | Loss | Metric |
|-----------|------------|------|--------|
| regression (predict a number) | `Dense(1)` (no activation) | `"mse"` | `"mae"` |
| binary classification (yes / no) | `Dense(1, activation="sigmoid")` | `"binary_crossentropy"` | `"accuracy"` |
| classification into 3+ classes | `Dense(number_of_classes, activation="softmax")` | `"sparse_categorical_crossentropy"` | `"accuracy"` |
| images (CNN) | Conv2D + MaxPooling2D → Flatten → Dense ... → softmax as above | `"sparse_categorical_crossentropy"` | `"accuracy"` |

---

### Topic 7: Renting a flat in Warsaw — how much for what?

**Question:** what makes the rent of a flat in Warsaw higher: size, district, rooms, floor, distance to the metro?

**Data (you collect it, by hand):** offers from a property website (e.g. otodom.pl, olx.pl). Columns: rent, extra costs (czynsz), m², rooms, district, floor, year of the building, furnished, metro within 10 min walk... Minimum **100 offers**, at least **4 districts**.

**Steps:**

1. **Clean:** the total monthly cost = rent + extra costs (some offers include it, some do not — decide and explain); price per m².
2. **Charts:** rent vs m², price per m² by district, a chart filtered by a selectbox (district).
3. **Tests:** ANOVA — is the price per m² different in different districts? t-test: metro vs no metro.
4. **Models:** linear regression with dummy variables for the district (`pd.get_dummies`, as in class), and one more model. Baseline. MAE in PLN.
5. **Try it yourself:** the visitor chooses a district and m² → the expected rent, and "where do I get the most m² for 3 500 PLN?".

**Keras (part I):** a dense network for regression (the total monthly cost). MAE in PLN, compared with your linear regression.

**Watch out:** one luxury flat can change the mean a lot — the median, outliers.

## 7. Grading (100 points)

| Part | Points |
|------|--------|
| The website works and is public; repository: README, `tools.py`, data, commits from all members | 10 |
| Data: collection / downloading, cleaning, explained (parts B, C) | 20 |
| Exploring and the statistical test, correctly interpreted (parts D, E) | 15 |
| The scikit-learn model: baseline, metric, explained, "Try it yourself" works (parts F, G) | 15 |
| The Keras network: right last layer and loss, learning curve, compared with part F, shown on the website (part I) | 10 |
| The presentation: clear, on time, all members, "Is our result real?" (parts A, H) | 10 |
| The questions — for each student separately: do you understand your code and your decisions? | 20 |

Good luck! 😊