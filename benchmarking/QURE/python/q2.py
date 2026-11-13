import pandas as pd
import numpy as np
import math  
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType
from pyspark.sql.types import DoubleType



# BEGIN UDF 0

def udf_0(o_totalprice, l_extendedprice):
  
    decay_rate1 = 0.02
    decay_rate2 = 0.5
    factor1 = 0.5
    factor2 = 0.5
    external_factor = 1.5

    term1 = o_totalprice *  exp(-decay_rate1) * factor1
    term2 = l_extendedprice *  exp(-decay_rate2) * factor2

    total_decay = term1 + term2
    decay_adjustment = sqrt(term1**2.0 + term2**2.0)

    adjusted_value = total_decay * decay_adjustment

    if adjusted_value > 0.0:
        result_value = round(adjusted_value, 4) 
    else:
       result_value = 0.0
    return result_value

# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(o_totalprice, l_extendedprice)
FROM  
    orders 
JOIN 
    lineitem ON orders.o_orderkey = lineitem.l_orderkey
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(lo_totalprice, l_extendedprice)"))