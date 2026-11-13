from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType


@udf(StringType())
def udf_0(l_extendedprice, l_discount, l_quantity, l_returnflag, l_tax):
    if l_extendedprice < 0.0 or l_discount < 0.0 or l_discount > 1.0 or l_tax < 0.0:
        profit_report = "Invalid input data"
        return profit_report
    
    price_after_discount = l_extendedprice * (1.0 - l_discount)
    
    if l_quantity > 50.0:
        bulk_discount = 0.05
        price_after_discount = price_after_discount * (1.0 - bulk_discount)
    else:
        bulk_discount = 0.0
    
    price_with_tax = price_after_discount * (1.0 + l_tax)
    
    profit_margin = 0.2
    profit = price_with_tax * profit_margin

    profit_report = (
        "Original Price: $" + str(l_extendedprice) +
        " Discount Applied: " + str(l_discount * 100.0) + "%" +
        " Bulk Discount Applied: " + str(bulk_discount * 100.0) + "%" +
        " Price After Discounts: $" + str(price_after_discount) +
        " Tax Rate: " + str(l_tax * 100.0) + "%" +
        " Price After Tax: $" + str(price_with_tax) +
        " Profit: $" + str(profit) +
        " (Profit Margin: " + str(profit_margin * 100.0) + "%)"
    )
    
    # Handle return flag
    if l_returnflag == 'R':
        return_penalty = price_with_tax * 0.1
        profit_report += (
            " Return Penalty: $" + str(return_penalty) +
            " Profit after Penalty: $" + str(profit - return_penalty)
        )

    # Indicate bulk order if quantity exceeds 50
    if l_quantity > 50.0:
        profit_report += " Bulk Order Detected: Extra Discounts Applied."
    
    return profit_report


# BEGIN QUERY
query = """
SELECT udf_0(l_extendedprice, l_discount, l_quantity, l_returnflag, l_tax) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_extendedprice, l_discount, l_quantity, l_shipcost, l_returnflag, l_tax)"))
