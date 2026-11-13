from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipmode, l_returnflag):
    
    shipmode_upper = l_shipmode.strip().upper()
    
    if l_returnflag == 'R':
        return_status = 'Returned'
    else:
        return_status = 'Not Returned'
    
    result_summary = "Mode: " + shipmode_upper + ", Return Status: " + return_status
    
    return result_summary


# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_shipmode, l_returnflag) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode, l_returnflag)"))