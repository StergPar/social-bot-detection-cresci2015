# Social Bot Detection on Twitter/X using Machine Learning

Profile-based metadata and content-based NLP pipelines for detecting automated accounts on the **Cresci-2015** dataset, with FastAPI inference services.

* **Author:** Stergios Paraschos
* **Supervisor:** Dr. Stavros Vologiannidis, Professor
* **Thesis (Greek):** *Ανίχνευση Bots σε Κοινωνικά Δίκτυα μέσω Μηχανικής Μάθησης*
* **Full Thesis PDF:** [`docs/thesis.pdf`](docs/thesis.pdf)

## Pipelines

* **Profile-based (`src/feature_based/`):** Engineers 35 metadata, age, and ratio features on a balanced set of 3,900 accounts (1,950 humans from E13/TFP, 1,950 bots from FSF/INT/TWT) and evaluates Random Forest and XGBoost with Stratified 5-Fold CV.
* **Content-based (`src/content_based/`):** Combines word (1–2 grams) and character (3–5 grams) TF-IDF features with tweet counters on 60,000 tweets (4,594 users) using Stratified Group 5-Fold CV, then aggregates tweet probabilities per user.

## Results Summary

| Pipeline / Level | Best Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Profile-based (5-fold CV) | XGBoost | 0.9895 | 0.9933 | 0.9856 | 0.9894 | 0.999071 |
| Content-based (tweet-level) | Logistic Regression + TF-IDF | 0.9042 | 0.8917 | 0.9202 | 0.9057 | 0.9675 |
| Content-based (user-level) | Logistic Regression + TF-IDF | 0.9789 | 0.9736 | 0.9930 | 0.9832 | 0.9977 |

## Dataset and Limitations

Download `cresci-2015.csv.zip` from the Bot Repository and place it in Google Drive at `/content/drive/MyDrive/cresci2015/` before running the Colab scripts. Metrics reflect within-dataset evaluation on 2012–2013 data (predominantly Italian tweets) without cross-dataset testing, follower graph topology, or joint score fusion.