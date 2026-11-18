from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipdate, l_receiptdate):
    
    days_between = (l_receiptdate - l_shipdate).days
    
    if days_between < 0:
        return 'Error in dates'
    
    if days_between <= 5:
        classification = 'Quick Shipment'
    elif days_between <= 10:
        classification = 'Normal Shipment'
    else:
        classification = 'Slow Shipment'
    
    result_summary = "Days Between: " + str(days_between) + ", Classification: " + classification
    
    return result_summary


# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_shipdate, l_receiptdate) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipdate, l_receiptdate)"))