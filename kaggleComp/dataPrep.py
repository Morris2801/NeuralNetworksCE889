'''
Title: dataPrep.py
Function: data exploration and cleaning for Rossman Kaggle challenge 
Contains: Script used to load data, prepares tables and arrays
'''

import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

WINDOW = 28 #28 days into the past 
HORIZON = 48 #48 days into the future, challenge definition
MIN_OBSERVED = 0.5 #threshold that considers how "full" of info a date range should be to be considered as useful (Not empty)
#Categorical columns
CAT_COLS = ["Store", "DayOfWeek", "Month", "Year", "StoreType",
            "Assortment", "StateHoliday", "PromoInterval"]
#Continuous number columns
CONT_COLS = ["Promo", "SchoolHoliday", "CompetitionDistance",
             "CompetitionOpenMonths", "Promo2Active", "IsMonthStart", "IsMonthEnd"]

#Loading
def load_data(path): 
    store = pd.read_csv(f"{path}\\store.csv")
    for col in ["StoreType", "Assortment", "PromoInterval"]:
        store[col] = store[col].str.strip() #for some reason, there's a value with "Oct    " with many spaces which broke things
    train = pd.read_csv(f"{path}\\train.csv", 
                        parse_dates=["Date"],
                        dtype={
                            "StateHoliday":str,
                        }
                    )
    test = pd.read_csv(f"{path}\\test.csv", 
                        parse_dates=["Date"],
                        dtype={"StateHoliday":str,
                        }
                    )
    return store, train, test


# CTRL+K, CTRL+C for superComment
# storeDataset = pd.read_csv(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data\store.csv")
# trainDataset = pd.read_csv(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data\train.csv", 
#                             parse_dates=["Date"],
#                             dtype = {
#                                 "StateHoliday": str, 
#                                 "SchoolHoliday": str
#                             })
# testDataset = pd.read_csv(r"C:\Users\mauri\Coding\Python programs\Essex\Neural Networks CE889\kaggleComp\data\test.csv", 
#                             parse_dates=["Date"],
#                             dtype = {
#                                 "StateHoliday": str, 
#                                 "SchoolHoliday": str
#                             })

def explore(store, train, test): 
    print(store.describe().T)
    print(train.describe().T)
    print(test.describe().T)

    print(f"\n\n== Unique stores (store.csv): {store['Store'].nunique()}")
    print(f"== Unique stores (train / test): {train['Store'].nunique()} / {test['Store'].nunique()}")

    minTrainDate = train["Date"].min()
    maxTrainDate = train["Date"].max()
    minTestDate = test["Date"].min()
    maxTestDate = test["Date"].max()
    print(f"==Train date range:{minTrainDate} to {maxTrainDate}")
    print(f"==Test date range:{minTestDate} to {maxTestDate}")

    for name, df in [("Store", store), ("Train", train), ("Test", test)]:
        nulls = df.isna().sum()
        print(f"\n== {name} nulls:\n{nulls[nulls > 0]}")

    daysPerStore = train.groupby("Store")["Date"].count()
    print(f"\n== Days per store: {daysPerStore.value_counts().to_dict()}")
    plt.hist(daysPerStore, bins=20)
    plt.xlabel("Store")
    plt.ylabel("Days per Store")
    plt.title("Number of Stores")
    plt.show()

    print(f"== Open with zero sales: {((train['Open'] == 1) & (train['Sales'] == 0)).sum()} rows")
    print(f"== StateHoliday values: {sorted(train['StateHoliday'].unique())}")
    
#Prep
month_to_num = {
    "Jan": 1, 
    "Feb": 2, 
    "Mar":3, 
    "Apr":4, 
    "May": 5, 
    "Jun":6, 
    "Jul": 7, 
    "Aug": 8, 
    "Sept": 9, "Sep": 9, 
    "Oct": 10, 
    "Nov": 11, 
    "Dec": 12
}
state_holiday_map = {
    "0": 0, 
    "a": 1, 
    "b": 2, 
    "c": 3
}
comp_cap = 36 # 3 yrs TO BE ESTABLISHED?? IDK, COULD BE BETWEEN 12 - 48 TBH <- location / $$ / ...
comp_distMAX = 100000 #Another subjective param.

def prepareFeatures(df, store): 
    df = df.merge(store, on="Store", how = "left")
    #General empties
    df["Open"] = df["Open"].fillna(1).astype(int)
    df["StateHoliday"] = df["StateHoliday"].map(state_holiday_map) #could have used one-hot encoding but i think it would have created unnecessary mostlyblank cols. 
    df["PromoInterval"] = df["PromoInterval"].fillna("None")
    #Calendar preparation for usage
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int) #https://stackoverflow.com/questions/61636684/pandas-extract-week-of-year-and-year-from-date
    df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)
    #Competition workarounds for usage (a bit subjective in parameters tbh)
    df["CompetitionDistance"] = np.log1p(df["CompetitionDistance"].fillna(comp_distMAX)) #used logarithm to reduce effect of distance differences when negligible
    months_open = ((df["Year"] - df["CompetitionOpenSinceYear"]) * 12 + (df["Month"] - df["CompetitionOpenSinceMonth"]))
    df["CompetitionOpenMonths"] = (months_open.fillna(comp_cap).clip(lower=0, upper=comp_cap))
    #Promo2
    has_promo2 = df["Promo2"] == 1
    promo2_since = pd.Series(pd.NaT, index = df.index, dtype="datetime64[ns]") #nanoseconds
    promo2_since[has_promo2] = pd.to_datetime( #Only the ones with promo2 True will get the range calc
        df.loc[has_promo2, "Promo2SinceYear"].astype(int).astype(str) + "-" + df.loc[has_promo2, "Promo2SinceWeek"].astype(int).astype(str) + "-1",
        format="%G-%V-%u", # I did have to look this one up, it means ISO Year Y, Week W in Y.W, Day D in Y.W.D
    )

    promo_months = df["PromoInterval"].map(
        lambda s: set() if s == "None" else {month_to_num[m] for m in s.split(",")}
    )
    in_promo_month = [m in months for m, months in zip(df["Month"], promo_months)]
    df["Promo2Active"] = (has_promo2 & (df["Date"] >= promo2_since) &
                          pd.Series(in_promo_month, index=df.index)).astype(int)
    df = df.drop(columns=["CompetitionOpenSinceYear", "CompetitionOpenSinceMonth", "Promo2SinceYear", "Promo2SinceWeek"])
    #^No longer used, processed ones will move forwards
       
    return df # basically daily data for each store, first major merge between sets

def build_timelines(train, stats_cutoff): 
    dates = pd.date_range(train["Date"].min(), train["Date"].max())
    n_stores = train["StoreID"].nunique()
    timelines = np.zeros((n_stores, len(dates), 6), dtype=np.float32)
    #initiates an empty matrix of tables (1 for each store) with their daily sales (len(dates)rows) and 6 columns, so an n_stores x len(dates) x 6 3dmatrix
    #!!!!!!!!!! only 6 because im using sales, customers, open(1/0), promo(1/0), schoolhol(1/0), observed(1/0)
    store_to_row = {}

    subset = train[train["Date"] <= stats_cutoff]
    subset["Sales"] = np.log1p(subset["Sales"])
    subset["Customers"] = np.log1p(subset["Customers"])
    avgSales = subset["Sales"].mean()
    stdSales = subset["Sales"].std()
    avgCust = subset["Customers"].mean()
    stdCust = subset["Customers"].std()

    row = 0
    for store_id, one_store in train.groupby("StoreID"): #O(n^2) at least
        store_to_row[store_id] = row
        one_store = one_store.set_index("Date").reindex(dates) #reset counter for baseline
        observed = one_store["Sales"].notna() #real data or filled in during prep (real 0 or fake)
        #i used logs because with just a minmax SC(), small values would be squished by stores with high sales during holidays
        #  and the log1p is because for dates with 0 sales, log(0) would crash but log(1+x) no
        #standarizing sales
        log_sales = np.log1p(one_store["Sales"])
        log_sales = (log_sales - avgSales) / stdSales
        log_sales = log_sales.fillna(0)
        timelines[row,:,0] = log_sales.values
        #standarizing customers
        log_customers = np.log1p(one_store["Customers"])
        log_customers = (log_customers - avgCust) / stdCust
        log_customers = log_customers.fillna(0)
        timelines[row,:,1] = log_customers.values
        #open,promo,schoolholiday
        timelines[row,:,2] = one_store["Open"].fillna(0).values
        timelines[row,:,3] = one_store["Promo"].fillna(0).values
        timelines[row,:,4] = one_store["SchoolHoliday"].fillna(0).values
        #observed
        timelines[row,:,5] = observed.astype(float).fillna(0)
        row +=1 #moves on to next day (or next store)
    return timelines, store_to_row, dates[0] #this is one of the few functs that returns a numpyarray, not a DF

def get_window(timelines, row, anchor_id, window=28): #basically just works as an get from an index
    start = anchor_id - window + 1 #index start at 0
    if start < 0: 
        return None
    return timelines[row, start:anchor_id + 1]


def encode_catsValues(train, test): 
    train["StoreID"] = train["Store"] #base everything on StoreID
    test["StoreID"] = test["Store"]
    cat_sizes = {}
    for col in CAT_COLS: 
        values = sorted(pd.concat([train[col], test[col]]).unique()) #gets uniques across both subsets to make things comparable "apples with apples"
        mapping = {v: i for i, v in enumerate(values)} #assigns numerical mapping to unique values found
        train[col] = train[col].map(mapping) #replaces categorical value with new index
        test[col] = test[col].map(mapping) #same
        cat_sizes[col] = len(values)
    return train, test, cat_sizes #cat_sizes is dictionary with size of each category: Store:1115, dayOfWeek:7, ... 
    #didn't use one-hot encoding because for each new value/str, a new column would be created with mostly 0s and my PC would've exploded but that's a "neater" implemttion

# !!!! MOst important function, arguably (to me at least, condenses everything)
def build_arrays(rows, timelines, store_to_row, start_date, cutoff, training, seed=0): 
    rnge = np.random.default_rng(seed) ##error, didn't let me use name "range"??? time waste = 10 minutes, deleted "a"
    n = len(rows)
    #preparation of arrays to merge, just empty for now
    x_seq = np.zeros((n, WINDOW, 6), dtype=np.float32)  #sequential inputs (date range)
    x_cat = np.zeros((n,len(CAT_COLS)), dtype=np.int32) #categorical inputs (Store, daofweek, month, year, storetype, assortment, stateholiday, promointerval)
    x_cont = np.zeros((n,len(CONT_COLS) +1), dtype=np.float32) #continuous nums, promo, schoolhol, compdist, compMOnths, promo2active, monthstart, monthend, gap
    y = np.zeros(n,dtype=np.float32) #

    store_rows = rows["StoreID"].map(store_to_row).to_numpy()
    target_id = (rows["Date"] - start_date).dt.days.to_numpy()
    cutoff_id = (cutoff - start_date).days
    cats = rows[CAT_COLS].to_numpy()
    conts = rows[CONT_COLS].to_numpy()
    sales = rows["Sales"].to_numpy() if "Sales" in rows.columns else np.zeros(n)

    keep = 0
    for i in range(n): 
        if training: 
            gap = rnge.integers(1, HORIZON+1) 
        else: 
            gap = target_id[i] - cutoff_id #counts back from last known day of training data (cutoff)
        anchor_id = target_id[i] - gap  #random gap to force the model to predict ahead
        #         (say from day 50 to 65 nod ata, so model would have to predict 15 days as gap)
        window = get_window(timelines, store_rows[i], anchor_id)
        if window is None: 
            continue #ejemplo, inicio de dataset
        if training and window[:,5].mean() < MIN_OBSERVED: 
            continue # Mayormente días vacíos
        x_seq[keep] = window #will be Xs
        x_cat[keep] = cats[i] #will be Xc
        x_cont[keep, :-1] = conts[i] #will be Xn
        x_cont[keep, -1] = gap / HORIZON #Eescala
        y[keep] = np.log1p(sales[i])
        keep+=1 #como si fuera index i 
    return x_seq[:keep], x_cat[:keep], x_cont[:keep], y[:keep] #Generates 1 training sample row


def plot_promo_by_weekday(train):
    open_days = train[(train["Open"] == 1) & (train["Sales"] > 0)]
    # rows = day of week, columns = Promo 0 / 1, values = average sales
    table = open_days.groupby(["DayOfWeek", "Promo"])["Sales"].mean().unstack()
    table.plot(kind="bar", figsize=(8, 5))
    plt.xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=0)
    plt.ylabel("Average sales")
    plt.title("Average sales by day of week, with and without promo")
    plt.legend(["No promo", "Promo"])
    plt.savefig("promo_by_weekday.png", dpi=200)
    plt.show()


def plot_promo_uplift(train):
    open_days = train[(train["Open"] == 1) & (train["Sales"] > 0)]
    per_store = open_days.groupby(["Store", "Promo"])["Sales"].mean().unstack()
    uplift = (per_store[1] / per_store[0] - 1) * 100    # % more sales on promo days
    plt.hist(uplift, bins=40)
    plt.xlabel("Sales increase on promo days (%)")
    plt.ylabel("Number of stores")
    plt.title("Promo uplift per store")
    plt.savefig("promo_uplift.png", dpi=200)
    plt.show()


def plot_school_holiday_by_month(train):
    open_days = train[(train["Open"] == 1) & (train["Sales"] > 0)].copy()
    open_days["Month"] = open_days["Date"].dt.month
    table = open_days.groupby(["Month", "SchoolHoliday"])["Sales"].mean().unstack()
    table.plot(marker="o", figsize=(9, 5))
    print(open_days.groupby("Month")["SchoolHoliday"].mean())   # share of school holiday days per month
    plt.xticks(range(1, 13))
    plt.ylabel("Average sales")
    plt.title("Average sales by month, school holiday vs normal day")
    plt.legend(["Normal day", "School holiday"])
    plt.savefig("school_holiday_by_month.png", dpi=200)
    plt.show()
    