from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
from pyspark.sql.functions import udf
from pyspark.sql.types import StringType
from datetime import datetime

@udf(StringType())
def udf_0(l_shipmode, l_shipdate, l_receiptdate, l_commitdate, l_returnflag):
    if not l_shipmode or not l_shipdate or not l_receiptdate or not l_commitdate:
        return "Missing necessary data"

    days_between_ship_and_receipt = (l_receiptdate - l_shipdate).days
    days_to_commit = (l_commitdate - l_shipdate).days

    if days_between_ship_and_receipt <= days_to_commit:
        performance = "On-time"  
    else: 
        performance = "Delayed"
    
    if l_returnflag == 'R':
        return_status = "Returned"
    else:
        return_status = "Not Returned"

    shipping_class = ''
    if 'AIR' in l_shipmode.upper():
        shipping_class = 'Air Shipment'
    elif 'RAIL' in l_shipmode.upper():
        shipping_class = 'Rail Shipment'
    else:
        shipping_class = 'Other Shipment'

    final_report = (
        f"Shipping Mode: {shipping_class}\n"
        f"Days Between Ship and Receipt: {days_between_ship_and_receipt}\n"
        f"Days to Commit: {days_to_commit}\n"
        f"Performance: {performance}\n"
        f"Return Status: {return_status}"
    )

    if l_returnflag == 'R':
        return_penalty = days_between_ship_and_receipt * 0.1
        final_report += f"\nReturn Penalty (in days): {return_penalty:.2f}"

    if days_between_ship_and_receipt > 30:
        final_report += "\nWarning: Excessive delay in shipment."

    return final_report
# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(l_shipmode, l_shipdate, l_receiptdate, l_commitdate, l_returnflag) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode, l_shipdate, l_receiptdate, l_commitdate, l_returnflag)"))
