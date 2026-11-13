import pandas as pd
import numpy as np
import math  
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType
from pyspark.sql.types import DoubleType
from pyspark.sql.functions import lit

# BEGIN UDF 0

def udf_0(o_totalprice, l_quantity):
    
    growth_rate = 0.03
    carrying_capacity = 100
    time = 5 
    decay_rate = 0.02
    external_factor = 1.5

    logistic_growth = (carrying_capacity * l_quantity) / (
        l_quantity + (carrying_capacity - l_quantity) * math.exp(-growth_rate * time)
    )

    decay_factor = math.exp(-decay_rate * time)
    total_growth = logistic_growth * decay_factor

    external_adjustment = external_factor * o_totalprice * 0.05

    adjusted_growth = total_growth + external_adjustment - (total_growth ** 2.0) * 0.01

    return round(adjusted_growth, 4)

# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(o_totalprice, l_quantity)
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
    return spark.sql(query).agg(count("udf_0(o_totalprice, l_quantity)"))