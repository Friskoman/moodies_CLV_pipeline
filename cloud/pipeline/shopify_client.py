import json
import time

import pandas as pd
import requests

# ── GraphQL query constants ────────────────────────────────────────────────────

BULK_QUERY_CUSTOMERS = """
{
customers {
    edges {
        node {
            id
            firstName
            lastName
            email
            phone
            createdAt
            updatedAt
            defaultAddress {
            city
            country
            countryCode
            zip
            }
            emailMarketingConsent { marketingState }
            smsMarketingConsent   { marketingState }
            numberOfOrders
            amountSpent { amount currencyCode }
            tags
            verifiedEmail
      }
    }
  }
}
"""

BULK_QUERY_ORDERS = """
{
    orders {
        edges {
            node {
                id
                name
                email
                createdAt
                cancelledAt
                cancelReason
                customer { id }
                totalPriceSet         { shopMoney { amount currencyCode } }
                totalDiscountsSet     { shopMoney { amount currencyCode } }
                totalShippingPriceSet { shopMoney { amount currencyCode } }
                totalTaxSet           { shopMoney { amount currencyCode } }
                totalRefundedSet      { shopMoney { amount currencyCode } }
                displayFinancialStatus
                displayFulfillmentStatus
                returnStatus
                sourceName
                discountCodes
                shippingAddress { country countryCode }
      }
    }
  }
}
"""

BULK_QUERY_LINE_ITEMS = """
{
    orders {
        edges {
            node {
                id
                lineItems {
                edges {
                    node {
                    id
                    quantity
                    sku
                    discountedUnitPriceSet { shopMoney { amount currencyCode } }
                    totalDiscountSet       { shopMoney { amount currencyCode } }
                    product { id title productType tags }
                    variant { id title price }
                        }
                    }
                }
            }
        }
    }
}
"""

BULK_STATUS_QUERY = """
query {
  currentBulkOperation {
    id status errorCode createdAt completedAt
    objectCount fileSize url partialDataUrl
    }
}
"""

BULK_CANCEL_MUTATION = """
mutation BulkOperationCancel($id: ID!) {
  bulkOperationCancel(id: $id) {
    bulkOperation { id status }
    userErrors { field message }
  }
}
"""

BULK_NODE_QUERY = """
query BulkOperationNode($id: ID!) {
  node(id: $id) {
    ... on BulkOperation {
      id status errorCode url
    }
  }
}
"""

JOURNEY_AND_FULFILLMENT_QUERY = """
query JourneyAndFulfillment($first: Int!, $after: String) {
  customers(first: $first, after: $after) {
    edges {
      cursor
      node {
        id
        orders(first: 10, sortKey: CREATED_AT, reverse: true) {
          edges {
            node {
              id
              referrerUrl
              landingPageUrl
              customerJourneySummary {
                firstVisit {
                  occurredAt source sourceType
                  utmParameters { campaign medium source }
                }
                lastVisit {
                  occurredAt source sourceType
                  utmParameters { campaign medium source }
                }
                momentsCount { count }
                customerOrderIndex
              }
              fulfillments(first: 5) {
                createdAt
                trackingInfo(first: 3) { number url }
              }
              transactions(first: 5) { gateway }
            }
          }
        }
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""


class ShopifyClient:
    """
    Wraps all Shopify Admin GraphQL API interactions:
      - Bulk operations (customers, orders, line items)
      - Paginated journey + fulfillment fetch
      - DataFrame enrichment merge
    """

    def __init__(self, shop_domain: str, access_token: str, api_version: str = "2025-01"):
        self.shop_domain  = shop_domain.strip()
        self.access_token = access_token.strip().strip('"')  # guard against quoted/shell-wrapped values
        self.graphql_url  = f"https://{self.shop_domain}/admin/api/{api_version}/graphql.json"

    # ── HTTP helpers ──────────────────────────────────────────────────────────

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "X-Shopify-Access-Token": self.access_token,
        }

    def _post(self, payload: dict, timeout: int = 60) -> dict:
        resp = requests.post(self.graphql_url, json=payload, headers=self._headers(), timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    def _post_with_retry(self, payload: dict, timeout: int = 60, max_retries: int = 5) -> dict:
        last_exc = None
        for attempt in range(max_retries):
            try:
                return self._post(payload, timeout=timeout)
            except requests.exceptions.HTTPError as exc:
                # Retry on transient server errors (502, 503, 504); raise immediately on 4xx
                if exc.response is not None and exc.response.status_code < 500:
                    raise
                last_exc = exc
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
            wait = 2 ** attempt
            print(f"  [Shopify] transient error on attempt {attempt + 1}/{max_retries}, retrying in {wait}s…")
            time.sleep(wait)
        raise Exception(f"Request failed after {max_retries} attempts: {last_exc}")

    # ── Field extraction helpers ──────────────────────────────────────────────

    @staticmethod
    def _extract_money(obj, key: str = "shopMoney"):
        if obj and key in obj:
            return float(obj[key].get("amount", 0))
        return None

    @staticmethod
    def _extract_utm(visit, field: str):
        if visit and visit.get("utmParameters"):
            return visit["utmParameters"].get(field)
        return None

    # ── Bulk operation control ────────────────────────────────────────────────

    def _bulk_start(self, query: str) -> str:
        """Start a new bulk operation, auto-cancelling any currently running one."""
        result  = self._post({"query": BULK_STATUS_QUERY})
        current = result["data"]["currentBulkOperation"]

        if current and current["status"] in ("RUNNING", "CREATED"):
            self._post({"query": BULK_CANCEL_MUTATION, "variables": {"id": current["id"]}})
            for _ in range(30):
                time.sleep(3)
                chk    = self._post({"query": BULK_STATUS_QUERY})
                chk_op = chk["data"]["currentBulkOperation"]
                if not chk_op or chk_op["status"] not in ("RUNNING", "CREATED", "CANCELING"):
                    break
            else:
                raise Exception("Timed out waiting for bulk operation to cancel")

        mutation = f"""
        mutation {{
          bulkOperationRunQuery(query: \"\"\"{query}\"\"\") {{
            bulkOperation {{ id status }}
            userErrors {{ field message }}
          }}
        }}
        """
        result = self._post({"query": mutation})
        if "errors" in result:
            raise Exception(f"GraphQL errors: {result['errors']}")
        user_errors = result["data"]["bulkOperationRunQuery"]["userErrors"]
        if user_errors:
            raise Exception(f"Bulk operation errors: {user_errors}")
        op = result["data"]["bulkOperationRunQuery"]["bulkOperation"]
        return op["id"]

    def _bulk_poll(self, op_id: str, poll_interval: int = 5) -> str:
        """Poll a specific bulk operation by ID until it completes. Returns the result file URL."""
        time.sleep(2)  # brief pause to let Shopify register the new operation
        while True:
            result = self._post({"query": BULK_NODE_QUERY, "variables": {"id": op_id}})
            op     = result["data"]["node"]
            if op is None:
                time.sleep(poll_interval)
                continue
            status = op["status"]

            if status == "COMPLETED":
                return op["url"]
            elif status in ("FAILED", "CANCELED"):
                raise Exception(f"Bulk operation failed: {status} — {op.get('errorCode')}")

            time.sleep(poll_interval)

    # ── Row parsers ───────────────────────────────────────────────────────────

    def _parse_customer_row(self, obj: dict) -> dict:
        addr    = obj.get("defaultAddress") or {}
        email_c = obj.get("emailMarketingConsent") or {}
        sms_c   = obj.get("smsMarketingConsent") or {}
        return {
            "customer_id"           : obj.get("id"),
            "first_name"            : obj.get("firstName"),
            "last_name"             : obj.get("lastName"),
            "email"                 : obj.get("email"),
            "phone"                 : obj.get("phone"),
            "created_at"            : obj.get("createdAt"),
            "updated_at"            : obj.get("updatedAt"),
            "city"                  : addr.get("city"),
            "country"               : addr.get("country"),
            "country_code"          : addr.get("countryCode"),
            "zip"                   : addr.get("zip"),
            "email_marketing_state" : email_c.get("marketingState"),
            "sms_marketing_state"   : sms_c.get("marketingState"),
            "number_of_orders"      : obj.get("numberOfOrders"),
            "total_spent"           : float(obj["amountSpent"]["amount"]) if obj.get("amountSpent") else None,
            "currency"              : obj["amountSpent"]["currencyCode"] if obj.get("amountSpent") else None,
            "tags"                  : ", ".join(obj.get("tags", [])),
            "verified_email"        : obj.get("verifiedEmail"),
        }

    def _parse_order_row(self, obj: dict) -> dict:
        return {
            "customer_id"           : (obj.get("customer") or {}).get("id"),
            "order_id"              : obj.get("id"),
            "order_name"            : obj.get("name"),
            "guest_email"           : obj.get("email"),
            "order_created_at"      : obj.get("createdAt"),
            "order_cancelled_at"    : obj.get("cancelledAt"),
            "cancel_reason"         : obj.get("cancelReason"),
            "total_price"           : self._extract_money(obj.get("totalPriceSet")),
            "total_discounts"       : self._extract_money(obj.get("totalDiscountsSet")),
            "total_shipping"        : self._extract_money(obj.get("totalShippingPriceSet")),
            "total_tax"             : self._extract_money(obj.get("totalTaxSet")),
            "total_refunded"        : self._extract_money(obj.get("totalRefundedSet")),
            "financial_status"      : obj.get("displayFinancialStatus"),
            "fulfillment_status"    : obj.get("displayFulfillmentStatus"),
            "return_status"         : obj.get("returnStatus"),
            "source_name"           : obj.get("sourceName"),
            "discount_codes"        : ", ".join(obj.get("discountCodes", [])),
            "shipping_country"      : (obj.get("shippingAddress") or {}).get("country"),
            "shipping_country_code" : (obj.get("shippingAddress") or {}).get("countryCode"),
        }

    def _parse_line_item_row(self, obj: dict, parent_id: str) -> dict:
        product = obj.get("product") or {}
        variant = obj.get("variant") or {}
        return {
            "order_id"              : parent_id,
            "line_item_id"          : obj.get("id"),
            "product_id"            : product.get("id"),
            "product_title"         : product.get("title"),
            "product_type"          : product.get("productType"),
            "product_tags"          : ", ".join(product.get("tags", [])),
            "variant_id"            : variant.get("id"),
            "variant_title"         : variant.get("title"),
            "variant_price"         : variant.get("price"),
            "sku"                   : obj.get("sku"),
            "quantity"              : obj.get("quantity"),
            "discounted_unit_price" : self._extract_money(obj.get("discountedUnitPriceSet")),
            "total_discount"        : self._extract_money(obj.get("totalDiscountSet")),
        }

    # ── JSONL streamers ───────────────────────────────────────────────────────

    def _stream_customers(self, url: str) -> pd.DataFrame:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        rows = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if "Customer/" in obj.get("id", ""):
                rows.append(self._parse_customer_row(obj))
        df = pd.DataFrame(rows)
        df["number_of_orders"] = pd.to_numeric(df["number_of_orders"], errors="coerce")
        for col in ["created_at", "updated_at"]:
            df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def _stream_orders(self, url: str) -> pd.DataFrame:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        rows = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj = json.loads(raw_line)
            if "Order/" in obj.get("id", "") and obj.get("__parentId") is None:
                rows.append(self._parse_order_row(obj))
        df = pd.DataFrame(rows)
        for col in ["order_created_at", "order_cancelled_at"]:
            df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def _stream_line_items(self, url: str) -> pd.DataFrame:
        resp = requests.get(url, stream=True, timeout=300)
        resp.raise_for_status()
        order_ids = set()
        rows      = []
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            obj       = json.loads(raw_line)
            gid       = obj.get("id", "")
            parent_id = obj.get("__parentId")
            if "Order/" in gid and parent_id is None:
                order_ids.add(gid)
            elif "LineItem/" in gid and parent_id in order_ids:
                rows.append(self._parse_line_item_row(obj, parent_id))
        return pd.DataFrame(rows)

    # ── Public API ────────────────────────────────────────────────────────────

    def bulk_run(self, poll_interval: int = 5) -> tuple:
        """Run three sequential bulk operations: customers → orders → line items."""
        op_id = self._bulk_start(BULK_QUERY_CUSTOMERS)
        df_customers = self._stream_customers(self._bulk_poll(op_id, poll_interval))

        op_id = self._bulk_start(BULK_QUERY_ORDERS)
        df_orders = self._stream_orders(self._bulk_poll(op_id, poll_interval))

        op_id = self._bulk_start(BULK_QUERY_LINE_ITEMS)
        df_line_items = self._stream_line_items(self._bulk_poll(op_id, poll_interval))

        return df_customers, df_orders, df_line_items

    def bulk_resume(self, step: str = "line_items", poll_interval: int = 5) -> pd.DataFrame:
        """Resume an already-running bulk operation from another session."""
        url = self._bulk_poll(poll_interval)
        if step == "customers":
            return self._stream_customers(url)
        if step == "orders":
            return self._stream_orders(url)
        return self._stream_line_items(url)

    def fetch_journey_and_fulfillment(self, page_size: int = 200, max_customers: int = None) -> tuple:
        """
        Fetch UTM journey + fulfillment data in one paginated pass.
        Returns: (utm_df, fulfillment_df) — both keyed on order_id.
        """
        utm_rows         = []
        fulfillment_rows = []
        after            = None
        total            = 0

        while True:
            if max_customers and total >= max_customers:
                break
            effective = min(page_size, max_customers - total) if max_customers else page_size
            variables = {"first": effective, "after": after}
            result    = self._post_with_retry(
                {"query": JOURNEY_AND_FULFILLMENT_QUERY, "variables": variables}
            )

            if "errors" in result:
                raise Exception(f"GraphQL errors: {result['errors']}")

            connection = result["data"]["customers"]
            for edge in connection["edges"]:
                total += 1
                for order_edge in edge["node"].get("orders", {}).get("edges", []):
                    order    = order_edge["node"]
                    order_id = order["id"]
                    journey  = order.get("customerJourneySummary") or {}
                    fv       = journey.get("firstVisit") or {}
                    lv       = journey.get("lastVisit") or {}
                    fulfills = order.get("fulfillments", [])
                    txns     = order.get("transactions", [])

                    utm_rows.append({
                        "order_id"               : order_id,
                        "referrer_url"            : order.get("referrerUrl"),
                        "landing_page_url"        : order.get("landingPageUrl"),
                        "journey_moments_count"   : (journey.get("momentsCount") or {}).get("count"),
                        "customer_order_index"    : journey.get("customerOrderIndex"),
                        "first_visit_at"          : fv.get("occurredAt"),
                        "first_visit_source"      : fv.get("source"),
                        "first_visit_source_type" : fv.get("sourceType"),
                        "first_utm_campaign"      : self._extract_utm(fv, "campaign"),
                        "first_utm_medium"        : self._extract_utm(fv, "medium"),
                        "first_utm_source"        : self._extract_utm(fv, "source"),
                        "last_visit_at"           : lv.get("occurredAt"),
                        "last_visit_source"       : lv.get("source"),
                        "last_visit_source_type"  : lv.get("sourceType"),
                        "last_utm_campaign"       : self._extract_utm(lv, "campaign"),
                        "last_utm_medium"         : self._extract_utm(lv, "medium"),
                        "last_utm_source"         : self._extract_utm(lv, "source"),
                    })

                    fulfillment_rows.append({
                        "order_id"               : order_id,
                        "fulfillment_created_at" : fulfills[0].get("createdAt") if fulfills else None,
                        "tracking_numbers"       : ", ".join([
                            t.get("number", "") for f in fulfills
                            for t in f.get("trackingInfo", [])
                        ]),
                        "transaction_gateways"   : ", ".join([t.get("gateway", "") for t in txns]),
                    })

            if not connection["pageInfo"]["hasNextPage"]:
                break
            after = connection["pageInfo"]["endCursor"]

        utm_df         = pd.DataFrame(utm_rows)
        fulfillment_df = pd.DataFrame(fulfillment_rows)
        return utm_df, fulfillment_df

    def merge_enrichment(
        self,
        df_orders: pd.DataFrame,
        utm_df: pd.DataFrame = None,
        fulfillment_df: pd.DataFrame = None,
    ) -> pd.DataFrame:
        """Merge UTM and/or fulfillment DataFrames into df_orders on order_id."""
        df = df_orders.copy()
        if utm_df is not None and not utm_df.empty:
            df = df.merge(utm_df, on="order_id", how="left")
        if fulfillment_df is not None and not fulfillment_df.empty:
            df = df.merge(fulfillment_df, on="order_id", how="left")
        return df
