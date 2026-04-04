# Customer Segmentation Using Clustering

This project groups mall customers into behavioral segments using **K-Means clustering**. The notebook focuses on two business-friendly features:

- `Annual Income (k$)`
- `Spending Score (1-100)`

The goal is to discover natural customer groups that can help with marketing, targeting, and customer understanding.

## Project File

- `Customer_segmentation_using_clustering.ipynb`: complete analysis workflow from data loading to cluster visualization

## What The Notebook Does

The notebook follows a simple machine learning workflow:

1. Import the required Python libraries.
2. Load the customer dataset.
3. Select the features used for clustering.
4. Standardize the feature values.
5. Use the **Elbow Method** to estimate a good number of clusters.
6. Train a **K-Means** model with `k = 5`.
7. Evaluate cluster quality using the **Silhouette Score**.
8. Visualize customer segments in the original feature space.
9. Apply **PCA** and plot the clustered data again in transformed 2D space.

## Libraries Used

The notebook imports:

- `pandas` for loading and handling tabular data
- `numpy` for numerical operations
- `matplotlib` for plotting
- `seaborn` for cleaner visualizations
- `StandardScaler` from `sklearn.preprocessing` for feature scaling
- `KMeans` from `sklearn.cluster` for clustering
- `PCA` from `sklearn.decomposition` for dimensionality reduction
- `silhouette_score` from `sklearn.metrics` for evaluation

## Step-By-Step Explanation

### 1. Importing Libraries

The first cell imports all tools needed for:

- data processing
- clustering
- evaluation
- visualization

This sets up the full analysis pipeline before any data is loaded.

### 2. Loading the Dataset

The dataset is loaded with:

```python
df = pd.read_csv("/content/Mall_Customers.csv")
```

The notebook expects a file named `Mall_Customers.csv`. In the current version, the path points to a Google Colab-style location (`/content/...`), which means if you run this locally you should change it to something like:

```python
df = pd.read_csv("Mall_Customers.csv")
```

The displayed dataset preview shows:

- 200 rows
- 5 columns

The columns are:

- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

### 3. Selecting Features For Clustering

The notebook uses:

```python
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
```

This means the clustering is based only on income and spending behavior.

Why these two features?

- income helps represent purchasing capacity
- spending score helps represent purchasing behavior
- together they often produce interpretable business segments

Other columns like `Gender` and `Age` are not used in the model here.

### 4. Feature Scaling

The notebook standardizes the selected features:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

This is an important step because K-Means relies on distance calculations. If one feature has a larger scale than another, it can dominate the clustering process.

Standardization makes each feature contribute more fairly by centering values around 0 and scaling variance to 1.

### 5. Finding The Number Of Clusters With The Elbow Method

The notebook calculates `WCSS` for cluster counts from 1 to 10:

```python
wcss = []
for k in range(1,11):
          kmeans = KMeans(n_clusters=k, random_state=42)
          kmeans.fit(X_scaled)
          wcss.append(kmeans.inertia_)
```

`WCSS` stands for **Within-Cluster Sum of Squares**. It measures how compact the clusters are. Lower values are better, but WCSS usually decreases as `k` increases, so we look for an "elbow" point where improvement starts slowing down.

Then the notebook plots:

```python
plt.plot(range(1,11), wcss)
```

This gives the **Elbow Method** chart, which is used to visually choose a suitable number of clusters.

### 6. Training The Final K-Means Model

After inspecting the elbow curve, the notebook chooses:

```python
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters
```

This does three things:

- creates a K-Means model with 5 clusters
- assigns each customer to a cluster
- stores the cluster label back in the dataframe

Using `random_state=42` improves reproducibility so the same clustering result is easier to get again.

### 7. Evaluating The Clusters

The notebook uses Silhouette Score:

```python
score = silhouette_score(X_scaled, clusters)
print("Silhouette Score:", score)
```

Observed result:

```text
Silhouette Score: 0.5546571631111091
```

Interpretation:

- a higher score generally means better-defined clusters
- values closer to `1` indicate stronger separation
- values near `0` suggest overlapping clusters

A score around `0.55` suggests the segmentation is reasonably meaningful for this feature setup.

### 8. Visualizing Customer Segments

The notebook creates a scatter plot using the original business features:

```python
sns.scatterplot(
    x=df['Annual Income (k$)'],
    y=df['Spending Score (1-100)'],
    hue=df['Cluster'],
    palette='Set1'
)
```

This is the most business-readable chart in the project because it shows:

- customer income on one axis
- customer spending score on the other
- cluster membership by color

This helps identify groups such as:

- high-income, high-spending customers
- high-income, low-spending customers
- low-income, high-spending customers
- low-income, low-spending customers
- moderate customers in the middle

The exact segment meaning depends on the plotted distribution.

### 9. PCA For Additional Cluster Visualization

The notebook also applies PCA:

```python
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

Then it plots:

```python
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters)
```

Because the model already uses only two features, PCA is not strictly necessary here for dimensionality reduction. Still, it provides an alternate transformed view of the clustered data and can help show separation in a different coordinate system.

## Workflow Summary

In simple terms, the project workflow is:

`Load data -> choose useful customer features -> scale features -> estimate k -> train K-Means -> evaluate clusters -> visualize results`

That makes this notebook a clean beginner-friendly clustering pipeline.

## Business Meaning

Customer segmentation is useful because businesses rarely want to treat every customer the same way. With clustering, we can create groups such as:

- premium customers
- budget-conscious customers
- impulsive spenders
- low-engagement customers
- average shoppers

These segments can support:

- targeted promotions
- personalized offers
- retention campaigns
- product recommendations
- better customer understanding

## Strengths Of This Project

- simple and easy to follow
- uses a standard unsupervised learning workflow
- includes both cluster selection and evaluation
- produces visual output that is easy to interpret
- good starting point for a portfolio machine learning project

## Limitations

There are a few important limitations in the current notebook:

- only two features are used for clustering
- the dataset file is not included in this repository right now
- the notebook does not compare multiple clustering algorithms
- cluster interpretation is visual and manual rather than summarized numerically
- there is no separate analysis of cluster centers or per-cluster statistics

## How To Run

### Option 1: Jupyter Notebook

1. Install Python and Jupyter.
2. Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn notebook
```

3. Place `Mall_Customers.csv` in the project folder.
4. Update the dataset path in the notebook if needed.
5. Open and run `Customer_segmentation_using_clustering.ipynb`.

### Option 2: Google Colab

1. Upload the notebook to Colab.
2. Upload `Mall_Customers.csv`.
3. Keep or adjust the `/content/Mall_Customers.csv` path.
4. Run the cells in order.

## Recommended Improvements

If you want to grow this project further, good next steps would be:

- add the dataset or provide a download/source link
- include cluster center analysis
- describe each cluster with average income, age, and spending score
- test other values of `k` more systematically
- compare K-Means with DBSCAN or hierarchical clustering
- build the notebook into a Python script or small app
- add comments and markdown cells inside the notebook itself

## Final Takeaway

This project is a practical demonstration of how unsupervised learning can be used to segment customers based on spending behavior. The notebook is short, readable, and effective for learning the core idea of clustering:

- prepare the data properly
- choose the number of clusters carefully
- train the model
- validate the result
- turn the clusters into business insight

If you keep improving this project with stronger interpretation and cleaner packaging, it can become a very solid portfolio piece.
