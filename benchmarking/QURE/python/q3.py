
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipinstruct):
    
    instruction_lower = l_shipinstruct.lower().strip()
    
    f_express = 'express' in instruction_lower
    f_standard = 'standard' in instruction_lower

    if f_express:
        shipping_speed = 'Express Delivery'
    else:
       if f_standard:
            shipping_speed = 'Standard Delivery'
       else:
            shipping_speed = 'Unknown Delivery'
    
    keyword_count = instruction_lower.count('deliver')
    
    result1 = "Shipping Speed: " + shipping_speed + ", Keyword deliver Count: " + str(keyword_count)
    
    return result1

# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_shipinstruct) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipinstruct)"))