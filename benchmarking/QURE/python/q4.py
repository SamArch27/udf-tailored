from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType
from pyspark.sql.types import IntegerType

# BEGIN UDF 0
@udf(IntegerType())
def udf_0(key):
    shipmode_list = [
        "AIR",
        "MAIL",
        "RAIL",
        "SHIP",
        "TRUCK",
        "REG AIR",
    ]
    if key in shipmode_list:
        return shipmode_list.index(key)
    else:
        return -1
# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(lineitem.l_shipmode) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)

def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode)"))