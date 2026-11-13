
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
def udf_0(l_shipmode):
    key_list = l_shipmode.split(" ")
    if key_list[0] == "REG":
        return "regular"
    if key_list[0] in ["AIR", "MAIL"]:
        return "fast"
    return "slow"
# END UDF 0


# BEGIN QUERY
query = """
SELECT  udf_0(l_shipmode) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode)"))