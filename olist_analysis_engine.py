import pandas as pd

# Task 2

# 2b
# consolidating relevant columns
def load_and_merge_data():
    orders = pd.read_csv("olist/olist_orders_dataset.csv")
    order_items = pd.read_csv("olist/olist_order_items_dataset.csv")
    products = pd.read_csv("olist/olist_products_dataset.csv")
    translations = pd.read_csv("olist/product_category_name_translation.csv")
    customers = pd.read_csv("olist/olist_customers_dataset.csv")
    sellers = pd.read_csv("olist/olist_sellers_dataset.csv")

    # This dataset has multiple tables and the required columns are scattered across multiple tables
    # The required tables are joined together into a single master to start working on it

    master_table = pd.merge(order_items, orders, on="order_id", how="left")
    master_table = pd.merge(master_table, products, on="product_id", how="left")
    master_table = pd.merge(master_table, translations, on="product_category_name", how="left")
    master_table = pd.merge(master_table, customers, on="customer_id", how="left")
    master_table = pd.merge(master_table, sellers, on="seller_id", how="left")

    cols_to_drop = [
        "shipping_limit_date",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "customer_zip_code_prefix",
        "seller_zip_code_prefix"
    ]
    master_table = master_table.drop(columns=cols_to_drop)

    # Verification
    print("Initial shape:", master_table.shape)
    return master_table


# 2b
def assess_data_quality(df):

    # 1. Data types
    print("\n=== 1. DATA TYPES ===")
    print(df.dtypes)

    # 2. Missing values
    print("\n=== 2. MISSING VALUES ===")
    miss = df.isna().sum()
    miss = miss[miss > 0]
    print(pd.DataFrame({"missing": miss, "percent": (miss / len(df) * 100).round(2)}))

    print("\nMissing delivery date by order status:")
    print(df[df["order_delivered_customer_date"].isna()]["order_status"].value_counts())

    print("\nCategory name present but English name missing:")
    gap = df[df["product_category_name"].notna() & df["product_category_name_english"].isna()]
    print(len(gap), "rows;", gap["product_category_name"].unique())

    # 3. Duplicates
    print("\n=== 3. DUPLICATES ===")
    print("Exact duplicate rows:", df.duplicated().sum())
    print("Duplicate (order_id, order_item_id):", df.duplicated(subset=["order_id", "order_item_id"]).sum())

    # 4. Order status
    print("\n=== 4. ORDER STATUS ===")
    print(df["order_status"].value_counts())

    # 5. Invalid or inconsistent values
    print("\n=== 5. INVALID VALUES ===")
    print("Price <= 0:", (df["price"] <= 0).sum())
    print("Freight < 0:", (df["freight_value"] < 0).sum())
    print("Lowest price:", df["price"].min(), "| Highest price:", df["price"].max())
    print("Lowest freight:", df["freight_value"].min(), "| Highest freight:", df["freight_value"].max())
    print("Package dimensions or weight = 0:",
          (df[["product_weight_g", "product_length_cm",
               "product_height_cm", "product_width_cm"]] == 0).any(axis=1).sum())
    TIME_COLS = ["order_purchase_timestamp", "order_approved_at",
                 "order_delivered_carrier_date", "order_delivered_customer_date",
                 "order_estimated_delivery_date"]
    t = {c: pd.to_datetime(df[c], errors="coerce") for c in TIME_COLS}
    print("Approved before purchase:", (t["order_approved_at"] < t["order_purchase_timestamp"]).sum())
    print("Carrier pickup before purchase:", (t["order_delivered_carrier_date"] < t["order_purchase_timestamp"]).sum())
    print("Delivered before purchase:", (t["order_delivered_customer_date"] < t["order_purchase_timestamp"]).sum())
    print("Delivered before carrier pickup:", (t["order_delivered_customer_date"] < t["order_delivered_carrier_date"]).sum())
    bad_order = (t["order_delivered_carrier_date"] < t["order_purchase_timestamp"]) | \
                (t["order_delivered_customer_date"] < t["order_delivered_carrier_date"])
    print("Records with at least one impossible timestamp order:", bad_order.sum())

    # 6. Text consistency
    print("\n=== 6. TEXT CONSISTENCY ===")
    for col in ["customer_city", "seller_city"]:
        as_recorded = df[col].nunique()
        tidied = (df[col].str.strip().str.lower()
                  .str.normalize("NFKD").str.replace(r"[^\x00-\x7F]", "", regex=True))
        print(col, "- as recorded:", as_recorded, "| after tidying:", tidied.nunique())
    print("Customer states:", df["customer_state"].nunique(),
          "| Seller states:", df["seller_state"].nunique())

    cities = pd.DataFrame({"recorded": df["seller_city"].dropna().unique()})
    cities["tidied"] = (cities["recorded"].str.strip().str.lower()
                        .str.normalize("NFKD").str.replace(r"[^\x00-\x7F]", "", regex=True))
    print(cities[cities.duplicated("tidied", keep=False)].sort_values("tidied"))



TIME_COLS = ["order_purchase_timestamp", "order_approved_at",
             "order_delivered_carrier_date", "order_delivered_customer_date",
             "order_estimated_delivery_date"]


def convert_timestamps(df):
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    df = df.copy()

    print("Data types before:")
    print(df[TIME_COLS].dtypes)
    missing_before = df[TIME_COLS].isna().sum()

    for col in TIME_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Verification
    print("\nData types after:")
    print(df[TIME_COLS].dtypes)
    missing_after = df[TIME_COLS].isna().sum()
    print("\nValues that failed to convert:", int((missing_after - missing_before).sum()))
    print("\nSample after conversion:")
    print(df[TIME_COLS].head(3))
    return df


BAD_STATUS = ["canceled", "unavailable"]

def filter_order_status(df):
    rows_before = len(df)
    print("Order status before:")
    print(df["order_status"].value_counts())

    # True for the records that never became real sales
    to_remove = df["order_status"].isin(BAD_STATUS)
    removed = int(to_remove.sum())
    df = df[~to_remove].copy()

    # Verification
    print("\nOrder status after:")
    print(df["order_status"].value_counts())
    print("\nRows before:", rows_before, "| Removed:", removed, "| Rows after:", len(df))
    print("Rows reconcile (before - removed = after):", rows_before - removed == len(df))
    print("No canceled/unavailable orders remain:", not df["order_status"].isin(BAD_STATUS).any())
    return df

def summarise_cleaning(before, after):
    table = pd.DataFrame({"Metric": [
        "Total records",
        "Canceled / unavailable records",
        "Timestamp columns stored as text",
        "Missing timestamp values",
    ]})

    for label, df in [("Before", before), ("After", after)]:
        table[label] = [
            len(df),
            int(df["order_status"].isin(BAD_STATUS).sum()),
            sum(not pd.api.types.is_datetime64_any_dtype(df[c]) for c in TIME_COLS),
            int(df[TIME_COLS].isna().sum().sum()),
        ]

    table["Change"] = table["After"] - table["Before"]
    print("\n",table.to_string(index=False))
    return table



#
# import heapq
#
# # Categories treated as higher urgency for dispatch
# URGENT_CATEGORIES = {"toys", "electronics"}
#
#
# def build_and_test_dispatch_queue(df):
#     print("\n=== Task 4(a): Priority Dispatch Queue (heapq) ===")
#
#     # 1. Keep only non-delivered orders (canceled/unavailable already removed in Task 2)
#     pending = df[df["order_status"] != "delivered"].copy()
#
#     # Deduplicate by order_id so each order enters the queue once
#     pending = pending.drop_duplicates(subset=["order_id"])
#     print(f"Total non-delivered orders queued: {len(pending)}")
#
#     # Count how many fall into Priority 1 vs Priority 2
#     p1_count = pending["product_category_name_english"].isin(URGENT_CATEGORIES).sum()
#     print(f"Priority 1 (toys / electronics): {p1_count} | Priority 2 (standard): {len(pending) - p1_count}")
#
#     # 2. Build the min-heap: (priority, purchase_timestamp, order_id, category, status)
#     dispatch_heap = []
#     for row in pending.itertuples(index=False):
#         category = row.product_category_name_english
#         priority = 1 if category in URGENT_CATEGORIES else 2
#         item = (
#             priority,
#             row.order_purchase_timestamp,
#             row.order_id,
#             category,
#             row.order_status
#         )
#         heapq.heappush(dispatch_heap, item)
#
#     # 3. Peek at the highest-priority order without removing it — O(1)
#     top = dispatch_heap[0]
#     print(f"\nPeek next order -> Priority: {top[0]} | Time: {top[1]} | "
#           f"ID: {top[2]} | Category: {top[3]} | Status: {top[4]}")
#
#     # 4. Dispatch (pop) the top 10 highest-priority orders — O(log n) each
#     print("\nDispatched top 10 orders:")
#     for i in range(1, 11):
#         priority, ts, order_id, category, status = heapq.heappop(dispatch_heap)
#         print(f"  {i}. [Priority {priority}] {ts} | {order_id} | {category} |{status}")
#
#     print(f"\nOrders remaining in queue: {len(dispatch_heap)}")
#     return dispatch_heap
#
#
#
# def build_hash_index(df):
#     print(f"\n Task 4(b): hash-based product/customer index with duplicate detection (set,dict)")
#     # 1. Duplicate check with set — O(1) avg
#     keys = list(zip(df["order_id"], df["order_item_id"]))
#     unique_keys = set(keys)
#     duplicates_found = len(keys) - len(unique_keys)
#
#     print(f"Rows: {len(keys)} | Unique keys: {len(unique_keys)} | Duplicates: {duplicates_found}")
#
#     # 2. Hash index (dict) for O(1) avg order_id lookup
#     order_index = {}
#     for row in df.itertuples(index=False):
#         order_index.setdefault((row.order_id, row.order_item_id),(row.order_status, row.product_category_name_english, row.price))
#
#     sample_id = next(iter(order_index))
#     print(f"Lookup '{sample_id}': {order_index[sample_id]}")
#
#     return unique_keys, order_index
#
# import bisect
#
# def build_and_query_sorted_index(df, min_price=50.0, max_price=100.0, target_price=75.0):
#     # 1. Build list of (price, order_id, category) tuples sorted by price — O(n log n)
#     item_records = zip(df["price"], df["order_id"], df["product_category_name_english"])
#     sorted_items_by_price = sorted(item_records, key=lambda item: item[0])
#
#     # Parallel list of prices only, required by bisect for binary search
#     sorted_prices = [item[0] for item in sorted_items_by_price]
#
#     # 2. Range query using binary search — O(log n) to find bounds
#     lower_bound_index = bisect.bisect_left(sorted_prices, min_price)
#     upper_bound_index = bisect.bisect_right(sorted_prices, max_price)
#     items_in_price_range = sorted_items_by_price[lower_bound_index:upper_bound_index]
#
#     # 3. Nearest-value query using binary search — O(log n)
#     insertion_index = bisect.bisect_left(sorted_prices, target_price)
#
#     if insertion_index == 0:
#         nearest_item = sorted_items_by_price[0]
#     elif insertion_index == len(sorted_items_by_price):
#         nearest_item = sorted_items_by_price[-1]
#     else:
#         lower_neighbor = sorted_items_by_price[insertion_index - 1]
#         upper_neighbor = sorted_items_by_price[insertion_index]
#
#         distance_to_lower = abs(lower_neighbor[0] - target_price)
#         distance_to_upper = abs(upper_neighbor[0] - target_price)
#
#         if distance_to_lower <= distance_to_upper:
#             nearest_item = lower_neighbor
#         else:
#             nearest_item = upper_neighbor
#
#     print("\n=== Task 4(c): Sorted Index (bisect) ===")
#     print(f"Total indexed items: {len(sorted_items_by_price)}")
#     print(f"Items priced between {min_price} and {max_price}: {len(items_in_price_range)}")
#     print(
#         f"Nearest item to {target_price}: "
#         f"Price: {nearest_item[0]:.2f} | ID: {nearest_item[1]} | Category: {nearest_item[2]}"
#     )
#     return sorted_items_by_price, sorted_prices
#
#
# from collections import OrderedDict
# def run_lru_cache_demo(df, max_capacity=3):
#     cache = OrderedDict()
#     hits = 0
#     misses = 0
#
#     requested_categories = ["watches_gifts", "toys","electronics",
#         "watches_gifts",   # Hit
#         "bed_bath_table",  # Miss (evicts 'toys')
#         "electronics",     # Hit
#     ]
#
#     print("\n=== Task 4(f): LRU Cache (OrderedDict) ===")
#     for category in requested_categories:
#         if category in cache:
#             # Hit: mark as most recently used — O(1)
#             cache.move_to_end(category)
#             hits += 1
#             print(f"[HIT]  {category}: {cache[category]}")
#         else:
#             # Miss: compute report and store in cache
#             rows = df[df["product_category_name_english"] == category]
#             report = (len(rows), round(float(rows["price"].sum()), 2))
#             cache[category] = report
#             misses += 1
#
#             # Evict least recently used (first item) if over capacity — O(1)
#             if len(cache) > max_capacity:
#                 evicted, _ = cache.popitem(last=False)
#                 print(f"[MISS] {category}: {report} (evicted '{evicted}')")
#             else:
#                 print(f"[MISS] {category}: {report}")
#
#     print(f"Hits: {hits} | Misses: {misses}")
#     print(f"Final Cache (LRU -> MRU): {list(cache.keys())}")
#     return cache

# Task 4 v2

import heapq


class PriorityDispatchQueue:

    def __init__(self, df):

        self.df = df
        self.dispatch_heap = []
        self.urgent_categories = {"toys", "electronics"}

    def build_and_test_dispatch_queue(self):

        print("\n=== Task 4(a): Priority Dispatch Queue (heapq) ===")

        # Include all undelivered orders for simulation
        pending = self.df[
            self.df["order_status"] != "delivered"
        ].copy()

        # Each order enters the queue only once
        pending = pending.drop_duplicates(subset=["order_id"])

        print(f"Total non-delivered orders queued: {len(pending)}")

        # Count orders by priority
        p1_count = pending[
            "product_category_name_english"
        ].isin(self.urgent_categories).sum()

        print(
            f"Priority 1 (toys / electronics): {p1_count} | "
            f"Priority 2 (standard): {len(pending) - p1_count}"
        )

        # Build min-heap
        self.dispatch_heap = []

        for row in pending.itertuples(index=False):

            category = row.product_category_name_english

            priority = (
                1 if category in self.urgent_categories else 2
            )

            item = (
                priority,
                row.order_purchase_timestamp,
                row.order_id,
                category,
                row.order_status
            )

            heapq.heappush(self.dispatch_heap, item)

        # Peek at highest-priority order
        if self.dispatch_heap:

            top = self.dispatch_heap[0]

            print(
                f"\nPeek next order -> Priority: {top[0]} | "
                f"Time: {top[1]} | ID: {top[2]} | "
                f"Category: {top[3]} | Status: {top[4]}"
            )

        # Dispatch the top 10 orders
        print("\nDispatched top 10 orders:")

        for i in range(1, min(10, len(self.dispatch_heap)) + 1):

            priority, ts, order_id, category, status = (
                heapq.heappop(self.dispatch_heap)
            )

            print(
                f"  {i}. [Priority {priority}] {ts} | "
                f"{order_id} | {category} | {status}"
            )

        print(
            f"\nOrders remaining in queue: {len(self.dispatch_heap)}"
        )

        return self.dispatch_heap


class HashIndex:

    def __init__(self, df):
        self.df = df
        self.unique_keys = set()
        self.order_index = {}
        self.product_index = {}
        self.customer_index = {}

    def build_hash_index(self):

        print("\n=== Task 4(b): Hash Index ===")

        duplicates = 0

        self.unique_keys.clear()
        self.order_index.clear()
        self.product_index.clear()
        self.customer_index.clear()

        for row in self.df.itertuples(index=False):

            key = (row.order_id, row.order_item_id)

            # Duplicate detection using set
            if key in self.unique_keys:
                duplicates += 1
                continue

            self.unique_keys.add(key)

            # Order-item index
            self.order_index[key] = (
                row.order_status,
                row.product_category_name_english,
                row.price
            )

            # Product index
            if pd.notna(row.product_id):
                self.product_index.setdefault(
                    row.product_id, []
                ).append(key)

            # Customer index
            if pd.notna(row.customer_unique_id):
                self.customer_index.setdefault(
                    row.customer_unique_id, []
                ).append(key)

        print("Rows:", len(self.df))
        print("Unique keys:", len(self.unique_keys))
        print("Duplicates:", duplicates)
        print("Indexed products:", len(self.product_index))
        print("Indexed customers:", len(self.customer_index))

        # Test order-item lookup
        sample_order = next(iter(self.order_index))

        print("\nOrder-item lookup:")
        print(sample_order, self.order_index[sample_order])

        # Test product lookup
        sample_product = next(iter(self.product_index))

        print("\nProduct lookup:")
        print("Product ID:", sample_product)
        print("Matching items:",
              len(self.product_index[sample_product]))

        # Test customer lookup
        sample_customer = next(iter(self.customer_index))

        print("\nCustomer lookup:")
        print("Customer ID:", sample_customer)
        print("Matching items:",
              len(self.customer_index[sample_customer]))

        return self.unique_keys, self.order_index

import bisect


class SortedPriceIndex:

    def __init__(self, df):
        self.df = df
        self.sorted_items_by_price = []
        self.sorted_prices = []

    def build_and_query_sorted_index(
        self, min_price=50.0,
        max_price=100.0, target_price=75.0
    ):

        # Build sorted index
        item_records = zip(
            self.df["price"],
            self.df["order_id"],
            self.df["product_category_name_english"]
        )

        self.sorted_items_by_price = sorted(
            item_records, key=lambda item: item[0]
        )

        self.sorted_prices = [
            item[0] for item in self.sorted_items_by_price
        ]

        # Range query using binary search
        lower_bound_index = bisect.bisect_left(
            self.sorted_prices, min_price
        )

        upper_bound_index = bisect.bisect_right(
            self.sorted_prices, max_price
        )

        items_in_price_range = self.sorted_items_by_price[
            lower_bound_index:upper_bound_index
        ]

        # Nearest-value query
        insertion_index = bisect.bisect_left(
            self.sorted_prices, target_price
        )

        if insertion_index == 0:

            nearest_item = self.sorted_items_by_price[0]

        elif insertion_index == len(self.sorted_prices):

            nearest_item = self.sorted_items_by_price[-1]

        else:

            lower_neighbor = self.sorted_items_by_price[
                insertion_index - 1
            ]

            upper_neighbor = self.sorted_items_by_price[
                insertion_index
            ]

            distance_to_lower = abs(
                lower_neighbor[0] - target_price
            )

            distance_to_upper = abs(
                upper_neighbor[0] - target_price
            )

            if distance_to_lower <= distance_to_upper:
                nearest_item = lower_neighbor
            else:
                nearest_item = upper_neighbor

        print("\n=== Task 4(c): Sorted Index (bisect) ===")

        print("Total indexed items:",
              len(self.sorted_items_by_price))

        print(
            f"Items priced between {min_price} and "
            f"{max_price}: {len(items_in_price_range)}"
        )

        print(
            f"Nearest item to {target_price}: "
            f"Price: {nearest_item[0]:.2f} | "
            f"ID: {nearest_item[1]} | "
            f"Category: {nearest_item[2]}"
        )

        return self.sorted_items_by_price, self.sorted_prices

from collections import OrderedDict


class LRUCache:

    def __init__(self, df, max_capacity=3):

        self.df = df
        self.max_capacity = max_capacity
        self.cache = OrderedDict()
        self.hits = 0
        self.misses = 0

    def run_lru_cache_demo(self):

        self.cache.clear()
        self.hits = 0
        self.misses = 0

        requested_categories = [
            "watches_gifts",
            "toys",
            "electronics",
            "watches_gifts",
            "bed_bath_table",
            "electronics"
        ]

        print("\n=== Task 4(f): LRU Cache (OrderedDict) ===")

        for category in requested_categories:

            if category in self.cache:

                # Cache hit
                self.cache.move_to_end(category)
                self.hits += 1

                print(
                    f"[HIT] {category}: {self.cache[category]}"
                )

            else:

                # Cache miss
                rows = self.df[
                    self.df["product_category_name_english"]
                    == category
                ]

                report = (
                    len(rows),
                    round(float(rows["price"].sum()), 2)
                )

                self.cache[category] = report
                self.misses += 1

                # Evict least recently used entry
                if len(self.cache) > self.max_capacity:

                    evicted, _ = self.cache.popitem(last=False)

                    print(
                        f"[MISS] {category}: {report} "
                        f"(evicted '{evicted}')"
                    )

                else:

                    print(f"[MISS] {category}: {report}")

        print(f"Hits: {self.hits} | Misses: {self.misses}")

        print("Final Cache (LRU -> MRU):",
              list(self.cache.keys()))

        return self.cache


# task 5
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

# Q 1
def top_10_products(df):

    # Consider only completed sales
    delivered = df[df["order_status"] == "delivered"]

    # Count units sold for each product using a hash table
    product_counts = Counter(delivered["product_id"].dropna())

    # Extract the 10 best-selling products using a heap
    top_products = heapq.nlargest(
        10, product_counts.items(),
        key=lambda item: item[1]
    )

    product_ids = [item[0] for item in top_products]
    quantities = [item[1] for item in top_products]

    # Shorten product IDs for chart readability
    labels = [product_id[:12] + "..." for product_id in product_ids]

    plt.figure(figsize=(10, 6))
    plt.barh(labels, quantities, color="steelblue")
    plt.gca().invert_yaxis()

    plt.xlabel("Number of Units Sold")
    plt.ylabel("Product ID")
    plt.title("Top 10 Best-Selling Products")

    for i, value in enumerate(quantities):
        plt.text(value, i, str(value), va="center")

    plt.tight_layout()
    plt.savefig("5.1_top_products.png", dpi=300)
    plt.show()

    print("Best-selling product:", product_ids[0])
    print("Units sold:", quantities[0])

def revenue_by_state(df):

    # Include only completed sales
    delivered = df[df["order_status"] == "delivered"]

    # Dictionary for revenue aggregation
    revenue = defaultdict(float)

    for row in delivered.itertuples(index=False):
        revenue[row.customer_state] += row.price

    # Arrange states by revenue
    sorted_revenue = sorted(
        revenue.items(),
        key=lambda item: item[1],
        reverse=True
    )

    states = [item[0] for item in sorted_revenue]
    sales = [item[1] for item in sorted_revenue]

    plt.figure(figsize=(10, 9))
    plt.barh(states, sales, color="seagreen")
    plt.gca().invert_yaxis()

    plt.xlabel("Sales Revenue (BRL)")
    plt.ylabel("Customer State")
    plt.title("Sales Revenue by Customer State")
    plt.ticklabel_format(style="plain", axis="x")

    plt.tight_layout()
    plt.savefig("5.2_revenue_by_state.png", dpi=300)
    plt.show()

    print("Highest revenue state:", states[0])
    print(f"Revenue: BRL {sales[0]:,.2f}")
    print(f"Total revenue: BRL {sum(sales):,.2f}")
    print(f"Revenue contribution: {sales[0] / sum(sales) * 100:.2f}%")

# 5.3
def peak_ordering_hours(df):

    # Count each order only once, even if it contains multiple items
    orders = df.drop_duplicates(subset=["order_id"])

    # Extract purchase hour
    hours = orders["order_purchase_timestamp"].dt.hour.dropna()

    # Count orders per hour
    hour_counts = Counter(hours)

    hour_labels = list(range(24))
    quantities = [hour_counts[h] for h in hour_labels]

    peak_hour = max(hour_labels, key=lambda h: hour_counts[h])

    # Highlight the peak ordering hour
    colors = [
        "orange" if h == peak_hour else "steelblue"
        for h in hour_labels
    ]

    plt.figure(figsize=(12, 5))
    plt.bar(hour_labels, quantities, color=colors)

    plt.xlabel("Hour of the Day")
    plt.ylabel("Number of Orders")
    plt.title("Number of Orders by Purchase Hour")
    plt.xticks(range(24))
    plt.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig("5.3_peak_hours.png", dpi=300)
    plt.show()

    print(f"Peak ordering hour: {peak_hour:02d}:00")
    print("Orders during peak hour:", hour_counts[peak_hour])

#5.4
def late_delivery_analysis(df):

    # Include delivered orders only
    delivered = df[df["order_status"] == "delivered"].copy()

    # Count each order once
    delivered = delivered.drop_duplicates(subset=["order_id"])

    # Remove records without the required timestamps
    valid = delivered.dropna(subset=[
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ])

    # Exclude impossible delivery timestamps
    valid = valid[
        valid["order_delivered_customer_date"] >=
        valid["order_purchase_timestamp"]
    ]

    # Calculate delay in calendar days
    delay = (
        valid["order_delivered_customer_date"].dt.normalize() -
        valid["order_estimated_delivery_date"].dt.normalize()
    ).dt.days

    on_time = (delay <= 0).sum()
    slightly_late = ((delay > 0) & (delay <= 3)).sum()
    very_late = (delay > 3).sum()

    labels = ["On Time / Early", "1–3 Days Late", "Over 3 Days Late"]
    counts = [on_time, slightly_late, very_late]

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        labels, counts,
        color=["seagreen", "orange", "indianred"]
    )

    plt.bar_label(bars)
    plt.xlabel("Delivery Performance")
    plt.ylabel("Number of Orders")
    plt.title("Delivery Performance Against Estimated Date")

    plt.tight_layout()
    plt.savefig("5.4_late_deliveries.png", dpi=300)
    plt.show()

    print("Valid delivered orders:", len(valid))
    print("Excluded orders:", len(delivered) - len(valid))
    print("Orders more than 3 days late:", very_late)
    print(f"Percentage: {very_late / len(valid) * 100:.2f}%")

#5.5
def price_range_analysis(sorted_items, sorted_prices):

    min_price = 50.0
    max_price = 100.0

    # Find price range boundaries using binary search
    lower = bisect.bisect_left(sorted_prices, min_price)
    upper = bisect.bisect_right(sorted_prices, max_price)

    # Extract matching items without re-sorting
    matching_items = sorted_items[lower:upper]

    # Count items by product category
    category_counts = Counter(
        item[2] if pd.notna(item[2]) else "unknown"
        for item in matching_items
    )

    # Retrieve the top 10 categories
    top_categories = heapq.nlargest(
        10,
        category_counts.items(),
        key=lambda item: item[1]
    )

    categories = [
        item[0].replace("_", " ").title()
        for item in top_categories
    ]

    counts = [item[1] for item in top_categories]

    plt.figure(figsize=(10, 6))
    plt.barh(categories, counts, color="steelblue")
    plt.gca().invert_yaxis()

    plt.xlabel("Number of Ordered Items")
    plt.ylabel("Product Category")
    plt.title("Top 10 Categories Within BRL 50–100")

    for i, value in enumerate(counts):
        plt.text(value, i, str(value), va="center")

    plt.tight_layout()
    plt.savefig("5.5_price_range.png", dpi=300)
    plt.show()

    print("Matching items:", len(matching_items))
    print(f"Percentage of all indexed items: "
          f"{len(matching_items) / len(sorted_items) * 100:.2f}%")
    print("Most popular category:", categories[0])
    print("Number of matching items:", counts[0])


#task 6
import pandas as pd
import matplotlib.pyplot as plt
import timeit
import bisect
from statistics import median


# Task 6: Performance Evaluation

# Measure median execution time in microseconds
def measure_time(operation):

    times = timeit.repeat(operation, repeat=5, number=50)

    return median(times) / 50 * 1000000


# Function to generate performance comparison graphs
def performance_graph(results, method1, method2, title, filename):

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["Data Size"], results[method1],
        marker="o", color="steelblue",
        linewidth=2, label=method1
    )

    plt.plot(
        results["Data Size"], results[method2],
        marker="s", color="darkorange",
        linewidth=2, label=method2
    )

    plt.xscale("log")
    plt.yscale("log")

    plt.xticks(
        results["Data Size"],
        [f"{n:,}" for n in results["Data Size"]]
    )

    plt.xlabel("Dataset Size (Number of Records)")
    plt.ylabel("Execution Time (µs)")
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()


# Task 6.1: List vs Set Membership
def compare_list_set(df):

    sizes = [1000, 5000, 10000, 50000, 100000]
    results = []

    for n in sizes:

        sample = df.head(n)

        # Create a list and set containing composite keys
        keys_list = list(zip(
            sample["order_id"],
            sample["order_item_id"]
        ))

        keys_set = set(keys_list)

        # Search for the last key (worst case for list)
        target = keys_list[-1]

        # Measure execution times
        list_time = measure_time(
            lambda: target in keys_list
        )

        set_time = measure_time(
            lambda: target in keys_set
        )

        # Record results
        results.append([
            len(sample),
            round(list_time, 3),
            round(set_time, 3),
            round(list_time / set_time, 2)
        ])

    # Create results table
    results = pd.DataFrame(results, columns=[
        "Data Size",
        "List (µs)",
        "Set (µs)",
        "Speedup (x)"
    ])

    print("\n=== Task 6.1: List vs Set Membership ===")
    print(results.to_string(index=False))

    # Generate graph
    performance_graph(
        results,
        "List (µs)",
        "Set (µs)",
        "List vs Set Membership Performance",
        "6.1_list_vs_set.png"
    )


# Task 6.2: Linear vs Binary Range Search
def compare_linear_binary(df):

    sizes = [1000, 5000, 10000, 50000, 100000]
    results = []

    for n in sizes:

        sample = df.head(n)

        # Build sorted price index
        items = sorted(zip(
            sample["price"],
            sample["order_id"],
            sample["product_category_name_english"]
        ), key=lambda item: item[0])

        prices = [item[0] for item in items]

        # Method 1: Linear range search
        def linear_search():

            return [
                item for item in items
                if 50 <= item[0] <= 100
            ]

        # Method 2: Binary range search
        def binary_search():

            lower = bisect.bisect_left(prices, 50)
            upper = bisect.bisect_right(prices, 100)

            return items[lower:upper]

        # Verify both methods return identical results
        assert linear_search() == binary_search()

        # Measure execution times
        linear_time = measure_time(linear_search)
        binary_time = measure_time(binary_search)

        # Record results
        results.append([
            len(sample),
            len(binary_search()),
            round(linear_time, 3),
            round(binary_time, 3),
            round(linear_time / binary_time, 2)
        ])

    # Create results table
    results = pd.DataFrame(results, columns=[
        "Data Size",
        "Matching Items",
        "Linear (µs)",
        "Binary (µs)",
        "Speedup (x)"
    ])

    print("\n=== Task 6.2: Linear vs Binary Range Search ===")
    print(results.to_string(index=False))

    # Generate graph
    performance_graph(
        results,
        "Linear (µs)",
        "Binary (µs)",
        "Linear vs Binary Range Search Performance",
        "6.2_linear_vs_binary.png"
    )



if __name__ == "__main__":

    master_table = load_and_merge_data()
    # assess_data_quality(master_table)
    raw_table = master_table.copy() #create an orginal copy for assessment
    master_table = convert_timestamps(master_table)
    master_table = filter_order_status(master_table)
    # summarise_cleaning(raw_table, master_table) #2

    # Task 4(a)
    dispatch = PriorityDispatchQueue(master_table)
    dispatch.build_and_test_dispatch_queue()

    # Task 4(b)
    hash_index = HashIndex(master_table)
    hash_index.build_hash_index()

    # Task 4(c)
    price_index = SortedPriceIndex(master_table)

    sorted_items, sorted_prices = (
        price_index.build_and_query_sorted_index()
    )

    # Task 4(f)
    lru = LRUCache(master_table, max_capacity=3)
    lru.run_lru_cache_demo()









    # build_and_test_dispatch_queue(master_table) #4a

    # build_hash_index(master_table) #4b

    # build_and_query_sorted_index(master_table) #4c

    # run_lru_cache_demo(master_table, max_capacity=3) #4f

# Task 5: Data Extraction, Filtering and Analysis
#
#     top_10_products(master_table)
#
#     revenue_by_state(master_table)
#
#     peak_ordering_hours(master_table)
#
#     late_delivery_analysis(master_table)
#
#     sorted_items, sorted_prices = build_and_query_sorted_index(master_table)
#
#     price_range_analysis(sorted_items, sorted_prices)

    # Task 6: Performance Evaluation
    # compare_list_set(master_table)
    # compare_linear_binary(master_table)

    # pd.set_option('display.max_colwidth', None)  # Show the entire text inside every cell
    # pd.set_option('display.max_rows', None)
    # print(master_table["product_category_name_english"].value_counts())
    # master_table.to_csv("olist_cleaned.csv", index=False)



















