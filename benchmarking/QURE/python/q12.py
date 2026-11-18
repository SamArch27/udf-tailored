from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(key):
    key_list = key.split(" ")
    code = ["A", "I"]
    filtered_list = []
    for c in key_list:
	    if c in code:
		    filtered_list.append(c)
    return "".join(filtered_list)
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